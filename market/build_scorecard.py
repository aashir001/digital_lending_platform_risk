"""
Step 18: lender scorecard (growth side): one row per lender joining price, funding, credit cost and what reviewers say.

Objective: back the project's positioning question, "where are the service gaps among Indian digital lenders?", with data that is already in DuckDB.
Logic (plain words):
  1. From market.extracted_facts take, per lender: gross revenue range (gross_revenue_pct_of_loan_computed), middle cost_of_borrowing_pct
     and middle FY25 credit_cost_pct (blank where no source gave one).
  2. From market.app_reviews and market.review_themes take, per lender: number of reviews and the share of that lender's reviews carrying each theme.
     Themes come from keyword matching in load_market.py (rule-based, no language model). One review can carry several themes.
  3. The service gap of a lender = its complaint theme with the highest share. A market-wide gap = the complaint theme with the highest share overall.
  This table does not feed the approval cut-off. It feeds the positioning part of the memo and the dashboard.
New syntax: a pandas pivot_table reshapes rows (lender, theme, count) into one row per lender with one column per theme.
Writes: docs/lender_scorecard.csv, docs/service_gaps.csv and DuckDB tables market.lender_scorecard, market.service_gaps.
Run from the project folder (close the DuckDB UI first):
    python market/build_scorecard.py              build, check, write
    python market/build_scorecard.py --dry-run    build and check only
"""
import re
import sys
from pathlib import Path
from statistics import median

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "database" / "lending.duckdb"
DRY = "--dry-run" in sys.argv

COMPLAINTS = ["hidden_or_high_charges", "high_interest", "rejection_or_limit", "low_loan_amount", "penalty_and_late_fees",
              "collections_and_harassment", "app_problems", "customer_support"]
PRAISE = ["fast_and_easy", "positive_experience"]

def fy25(period):
    return bool(re.search(r"fy25|fiscal2025", (period or "").replace(" ", "").lower()))

def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None

checks = []
def ok(name, cond, detail=""):
    checks.append(bool(cond)); print(("PASS  " if cond else "FAIL  ") + name + (f": {detail}" if detail else ""))

con = duckdb.connect(str(DB), read_only=True)
facts = con.execute("SELECT lender, metric, value_low, value_high, period FROM market.extracted_facts").df()
rev = con.execute("SELECT review_id, lender, rating FROM market.app_reviews").df()
tags = con.execute("SELECT review_id, lender, theme FROM market.review_themes").df()
con.close()

lenders = sorted(rev["lender"].unique())
n_reviews = rev.groupby("lender").size()
cnt = tags.drop_duplicates(["review_id", "theme"]).groupby(["lender", "theme"]).size().unstack(fill_value=0)
rows = []
for l in lenders:
    fl = facts[facts["lender"] == l]
    gr = fl[fl["metric"] == "gross_revenue_pct_of_loan_computed"]
    lo = [num(x) if num(x) is not None else num(y) for x, y in zip(gr["value_low"], gr["value_high"])]
    hi = [num(y) if num(y) is not None else num(x) for x, y in zip(gr["value_low"], gr["value_high"])]
    cb = [num(x) for x in fl[fl["metric"] == "cost_of_borrowing_pct"]["value_low"] if num(x) is not None]
    cc = [num(r.value_low) for r in fl[fl["metric"] == "credit_cost_pct"].itertuples() if fy25(r.period) and num(r.value_low) is not None]
    row = {"lender": l, "reviews": int(n_reviews[l]),
           "gross_revenue_low_pct": min(lo) if lo else None, "gross_revenue_high_pct": max(hi) if hi else None,
           "cost_of_borrowing_pct": round(median(cb), 2) if cb else None, "credit_cost_fy25_pct": round(median(cc), 2) if cc else None}
    for t in COMPLAINTS + PRAISE:
        row[f"share_{t}"] = round(float(cnt.loc[l, t]) / n_reviews[l], 3) if (l in cnt.index and t in cnt.columns) else 0.0
    comp = {t: row[f"share_{t}"] for t in COMPLAINTS}
    row["top_complaint"] = max(comp, key=comp.get) if max(comp.values()) > 0 else ""
    row["top_complaint_share"] = max(comp.values())
    rows.append(row)
sc = pd.DataFrame(rows)

overall = [{"theme": t, "kind": "complaint" if t in COMPLAINTS else "praise",
            "reviews": int(tags[tags["theme"] == t]["review_id"].nunique()),
            "share_of_all_reviews": round(tags[tags["theme"] == t]["review_id"].nunique() / len(rev), 3),
            "highest_lender": (sc.loc[sc[f"share_{t}"].idxmax(), "lender"]), "highest_lender_share": float(sc[f"share_{t}"].max())}
           for t in COMPLAINTS + PRAISE]
gaps = pd.DataFrame(overall).sort_values(["kind", "share_of_all_reviews"], ascending=[True, False])

ok("scorecard has one row per lender with reviews, and 6 lenders", len(sc) == rev["lender"].nunique() == 6, f"{len(sc)} lenders")
ok("review counts add up to market.app_reviews", int(sc["reviews"].sum()) == len(rev), f"{int(sc['reviews'].sum())} reviews")
share_cols = [c for c in sc.columns if c.startswith("share_")]
ok("every share is between 0 and 1", bool(((sc[share_cols] >= 0) & (sc[share_cols] <= 1)).all().all()))
ok("every lender's top complaint is its highest complaint share",
   all(sc.loc[i, f"share_{sc.loc[i, 'top_complaint']}"] == max(sc.loc[i, f"share_{t}"] for t in COMPLAINTS) for i in sc.index if sc.loc[i, "top_complaint"]))
ok("revenue low is never above high", bool((sc["gross_revenue_low_pct"].fillna(0) <= sc["gross_revenue_high_pct"].fillna(1e9)).all()))
ok("theme counts equal distinct tagged reviews", int(gaps["reviews"].sum()) == len(tags.drop_duplicates(["review_id", "theme"])))
ok("at least 3 lenders have a revenue range and 2 have a credit cost", sc["gross_revenue_low_pct"].notna().sum() >= 3 and sc["credit_cost_fy25_pct"].notna().sum() >= 2,
   f"{int(sc['gross_revenue_low_pct'].notna().sum())} / {int(sc['credit_cost_fy25_pct'].notna().sum())}")

print("\n--- Lender scorecard ---")
for r in sc.itertuples():
    rv = f"{r.gross_revenue_low_pct}-{r.gross_revenue_high_pct}%" if pd.notna(r.gross_revenue_low_pct) else "n/a"
    print(f"{r.lender:<10} reviews {r.reviews:>3} | gross revenue {rv:<12} | credit cost FY25 {r.credit_cost_fy25_pct if pd.notna(r.credit_cost_fy25_pct) else 'n/a'} | top complaint {r.top_complaint} ({r.top_complaint_share:.0%})")
print("\n--- Market-wide service gaps (share of all reviews) ---")
for r in gaps[gaps["kind"] == "complaint"].itertuples():
    print(f"{r.theme:<28} {r.share_of_all_reviews:.1%}  highest at {r.highest_lender} ({r.highest_lender_share:.0%})")
if not all(checks):
    print("\nSTOPPED: a check failed, nothing was written."); sys.exit(1)
if DRY:
    print("\nDry run: nothing written."); sys.exit(0)

sc.to_csv(ROOT / "docs" / "lender_scorecard.csv", index=False)
gaps.to_csv(ROOT / "docs" / "service_gaps.csv", index=False)
con = duckdb.connect(str(DB))
for name, df in (("lender_scorecard", sc), ("service_gaps", gaps)):
    con.register("df_tmp", df)
    con.execute(f"CREATE OR REPLACE TABLE market.{name} AS SELECT * FROM df_tmp")
    con.unregister("df_tmp")
a = con.execute("SELECT COUNT(*) FROM market.lender_scorecard").fetchone()[0]
b = con.execute("SELECT COUNT(*) FROM market.service_gaps").fetchone()[0]
con.close()
print(f"\nWrote docs/lender_scorecard.csv, docs/service_gaps.csv and DuckDB tables market.lender_scorecard ({a} rows), market.service_gaps ({b} rows).")
