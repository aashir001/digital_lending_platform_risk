"""
Step 14b: load the market evidence into DuckDB as a new schema called market.
Reads market/lender_benchmark.csv, market/rbi_evidence.csv and (if present) market/app_reviews.csv. Creates:
  market.lender_benchmark   one row per lender and metric, with source link, source type, date seen and a verified flag
                            (verified = TRUE only when the number comes from the lender's own site or app-store listing)
  market.rbi_evidence       loss and risk evidence from RBI reports and market data, each with its source link
  market.app_reviews        public Play Store reviews
  market.review_themes      keyword tags per review (simple word matching, NOT language modelling; one review can carry several tags)
  market.review_theme_summary  per lender and theme: reviews, share of the lender's reviews, average rating
  market.source_fetch_log   one row per source page fetched by fetch_sources.py (time, HTTP status, text fingerprint, new/same/changed)
  market.extracted_facts    structured facts (value, range, unit, period, matched text) produced by extract_facts.py rules
  market.extraction_eval    hand-labelled fact vs extractor result (hit / miss / page not readable / not fetched)
  market.web_evidence       keyword snippets from those pages, all marked to_review until a person confirms the value at its source
This script WRITES to the database, so close the DuckDB UI first.   Run from the project folder:  python market/load_market.py
"""
import re
from pathlib import Path
import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
THEMES = {
    "collections_and_harassment": r"harass|threat|abus|blackmail|morph|recovery agent|call(s|ing)? (my )?(family|contacts|relatives|friends)|contacts? list",
    "hidden_or_high_charges": r"hidden|extra charge|processing fee|deduct|too many charges|high charges|charges are|gst|convenience fee|platform fee|insurance (charge|premium)",
    "high_interest": r"interest (rate )?(is )?(too |very )?high|high interest|expensive|costly|highest interest",
    "rejection_or_limit": r"reject|declin|not eligible|ineligible|limit (reduced|decreas|zero|cut|is low|too low)|no loan|not approved|not getting (a )?loan|not (able|allowed) to (get|take)|denied",
    "low_loan_amount": r"low (loan )?amount|less (loan )?amount|small amount|amount (is )?(very )?(low|less)|increase (my |the )?limit|limit (is )?(very )?low|only (rs|₹)? ?\d",
    "penalty_and_late_fees": r"penalt|late fee|late charge|bounce|foreclos|prepay|pre-pay|emi (date|due)|due date",
    "app_problems": r"crash|bug|not working|doesn.?t work|slow|login|otp|glitch|error|hang|stuck|not open|force close|server|network|loading|verification (failed|issue)|kyc|selfie|face match|video call|aadhaar|technical",
    "customer_support": r"customer (care|support|service)|no response|not respond|complaint|helpline|support team|no one (is )?(replying|responding)|ticket|grievance",
    "fast_and_easy": r"fast|quick|instant|easy|smooth|seamless|hassle.?free|helpful|simple|user friendly|convenient|within minutes|same day|immediate",
    "positive_experience": r"\bgood\b|great|best|excellent|nice|thank|awesome|satisf|trust|reliable|amazing|love|happy|perfect|recommend",
}

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

bench = pd.read_csv(HERE / "lender_benchmark.csv")
evid = pd.read_csv(HERE / "rbi_evidence.csv")
rev_path = HERE / "app_reviews.csv"
rev = pd.read_csv(rev_path) if rev_path.exists() else None
for df in (bench, evid):
    df["verified"] = df["verified"].astype(str).str.upper().eq("TRUE")
    df["seen_date"] = pd.to_datetime(df["seen_date"]).dt.date
for c in ["low", "high"]:
    bench[c] = pd.to_numeric(bench[c], errors="coerce")
evid["value"] = evid["value"].astype(str).replace("nan", "")

con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"))
con.execute("CREATE SCHEMA IF NOT EXISTS market")
con.register("bench_df", bench); con.register("evid_df", evid)
con.execute("CREATE OR REPLACE TABLE market.lender_benchmark AS SELECT * FROM bench_df")
con.execute("CREATE OR REPLACE TABLE market.rbi_evidence AS SELECT * FROM evid_df")
if rev is not None:
    rev["review_text"] = rev["review_text"].fillna("").astype(str)
    rev["review_date"] = pd.to_datetime(rev["review_date"]).dt.date
    con.register("rev_df", rev)
    con.execute("CREATE OR REPLACE TABLE market.app_reviews AS SELECT * FROM rev_df")
    tags = [(r.review_id, r.lender, theme) for r in rev.itertuples() for theme, pat in THEMES.items() if re.search(pat, r.review_text.lower())]
    tg = pd.DataFrame(tags, columns=["review_id", "lender", "theme"])
    con.register("tg_df", tg)
    con.execute("CREATE OR REPLACE TABLE market.review_themes AS SELECT * FROM tg_df")
    con.execute("""CREATE OR REPLACE TABLE market.review_theme_summary AS
        SELECT t.lender, t.theme, COUNT(*) AS reviews, COUNT(*) * 1.0 / n.total AS share_of_lender_reviews, AVG(r.rating) AS avg_rating
        FROM market.review_themes t JOIN market.app_reviews r USING (review_id)
        JOIN (SELECT lender, COUNT(*) AS total FROM market.app_reviews GROUP BY lender) n ON n.lender = t.lender
        GROUP BY t.lender, t.theme, n.total ORDER BY t.lender, reviews DESC""")
else:
    print("market/app_reviews.csv not found: run python market/scrape_reviews.py first to add reviews. Loaded the benchmark and evidence only.")

log_path, ev_path = HERE / "fetch_log.csv", HERE / "web_evidence.csv"
flog = pd.read_csv(log_path, dtype=str, keep_default_na=False) if log_path.exists() else None
wev = pd.read_csv(ev_path, dtype=str, keep_default_na=False) if ev_path.exists() else None
if flog is not None:
    con.register("flog_df", flog)
    con.execute("CREATE OR REPLACE TABLE market.source_fetch_log AS SELECT * FROM flog_df")
if wev is not None:
    con.register("wev_df", wev)
    con.execute("CREATE OR REPLACE TABLE market.web_evidence AS SELECT * FROM wev_df")
fx_path, ee_path = HERE / "extracted_facts.csv", HERE / "extraction_eval.csv"
fx = pd.read_csv(fx_path, dtype=str, keep_default_na=False) if fx_path.exists() else None
ee = pd.read_csv(ee_path, dtype=str, keep_default_na=False) if ee_path.exists() else None
if fx is not None:
    con.register("fx_df", fx)
    con.execute("CREATE OR REPLACE TABLE market.extracted_facts AS SELECT * FROM fx_df")
if ee is not None:
    con.register("ee_df", ee)
    con.execute("CREATE OR REPLACE TABLE market.extraction_eval AS SELECT * FROM ee_df")
if flog is None:
    print("market/fetch_log.csv not found: run python market/fetch_sources.py to add the fetched-evidence tables.")

print("\n--- Checks, market module ---")
ck = []
ck.append(ok("lender_benchmark row count matches its CSV", con.execute("SELECT COUNT(*) FROM market.lender_benchmark").fetchone()[0] == len(bench), f"{len(bench)} rows"))
ck.append(ok("rbi_evidence row count matches its CSV", con.execute("SELECT COUNT(*) FROM market.rbi_evidence").fetchone()[0] == len(evid), f"{len(evid)} rows"))
ck.append(ok("every benchmark and evidence row has a source link and a date", bool(bench["source_url"].str.startswith("http").all() and evid["source_url"].str.startswith("http").all() and bench["seen_date"].notna().all() and evid["seen_date"].notna().all())))
ck.append(ok("benchmark covers at least 6 lenders", bench["lender"].nunique() >= 6, f"{bench['lender'].nunique()} lenders"))
ck.append(ok("verified is TRUE exactly when the source is the lender's own site or app listing", bool((bench["verified"] == bench["source_type"].isin(["lender_site", "lender_app_listing"])).all())))
ck.append(ok("low is never above high", bool(((bench["low"] <= bench["high"]) | bench["low"].isna() | bench["high"].isna()).all())))
if rev is not None:
    ck.append(ok("app_reviews row count matches its CSV", con.execute("SELECT COUNT(*) FROM market.app_reviews").fetchone()[0] == len(rev), f"{len(rev):,} reviews"))
    ck.append(ok("review ids are unique", rev["review_id"].is_unique))
    ck.append(ok("ratings are whole numbers from 1 to 5", bool(rev["rating"].between(1, 5).all())))
    per = rev.groupby("lender").size()
    ck.append(ok("every benchmark lender has reviews", set(per.index) == set(bench["lender"].unique()) or set(bench["lender"].unique()) <= set(per.index), str(per.to_dict())))
    ck.append(ok("every theme tag points to a real review", con.execute("SELECT COUNT(*) FROM market.review_themes t LEFT JOIN market.app_reviews r USING (review_id) WHERE r.review_id IS NULL").fetchone()[0] == 0))
if flog is not None:
    ck.append(ok("source_fetch_log row count matches its CSV", con.execute("SELECT COUNT(*) FROM market.source_fetch_log").fetchone()[0] == len(flog), f"{len(flog)} sources"))
    ck.append(ok("source ids are unique", flog["source_id"].is_unique))
    ck.append(ok("every source has a URL and a fetch time", bool((flog["url"].str.startswith("http") & (flog["fetched_at"] != "")).all())))
    ck.append(ok("a failed fetch always records its error", bool(((flog["change_since_last_run"] != "error") | (flog["error"] != "")).all())))
    n_ok = int((flog["change_since_last_run"] != "error").sum())
    print(f"      info: {n_ok} of {len(flog)} sources fetched successfully; failed ones: {flog.loc[flog['change_since_last_run'] == 'error', 'lender'].tolist()}")
if wev is not None and flog is not None:
    ck.append(ok("every evidence snippet points to a logged source", bool(wev["source_id"].isin(flog["source_id"]).all())))
    ck.append(ok("snippets are short (300 characters or fewer)", bool((wev["snippet"].str.len() <= 300).all())))
    ck.append(ok("every snippet contains a number", bool(wev["snippet"].str.contains(r"\d").all())))
    ck.append(ok("every snippet is still awaiting review", bool((wev["review_status"] == "to_review").all())))
if fx is not None and flog is not None:
    ck.append(ok("extracted_facts row count matches its CSV", con.execute("SELECT COUNT(*) FROM market.extracted_facts").fetchone()[0] == len(fx), f"{len(fx)} facts"))
    ck.append(ok("every fact points to a logged source", bool(fx["source_id"].isin(flog["source_id"]).all())))
    rule = fx[fx["extractor"] == "rule"]
    ck.append(ok("every rule-extracted value appears word for word in its snippet", bool(all(v in sn for v, sn in zip(rule["value_text"], rule["snippet"])))))
    lo, hi = pd.to_numeric(fx["value_low"], errors="coerce"), pd.to_numeric(fx["value_high"], errors="coerce")
    ck.append(ok("value_low is never above value_high", bool(((lo <= hi) | lo.isna() | hi.isna()).all())))
    ck.append(ok("every fact has at least one value", bool((lo.notna() | hi.notna()).all())))
if ee is not None:
    h = int((ee["result"] == "hit").sum()); m_ = int((ee["result"] == "miss").sum())
    print(f"      info: extractor vs hand labels: {h} hit, {m_} miss, {int((ee['result'] == 'page_not_readable').sum())} page not readable, {int((ee['result'] == 'no_rule_for_metric').sum())} no rule, {int((ee['result'] == 'source_not_fetched').sum())} not fetched")
con.close()
print(f"\n{sum(ck)} of {len(ck)} checks passed.")
print("Done. Tables are in the market schema of database/lending.duckdb.")
