"""
Step 15: light evidence pipeline. Re-fetches every source page we rely on and pulls out the sentences that hold loss and pricing numbers.
Logic:
  1. Source list = market/loss_sources.csv (rating-agency reports, filings, news) + every source_url already used in
     lender_benchmark.csv and rbi_evidence.csv. Duplicates are removed. Each source gets a stable id (hash of its URL).
  2. For each source: download the page (HTML or PDF), turn it into plain text, save the text in market/snapshots/ (kept on your computer only).
  3. Find keyword hits (credit cost, gross NPA, write-off, provision coverage, delinquency, recovery, interest rate, processing fee) that have a
     number with %, crore or lakh next to them. Keep up to 5 short snippets (max 300 characters) per keyword per source.
  4. Write market/fetch_log.csv (one row per source: time, HTTP status, size, text fingerprint, new/same/changed since last run, error if any)
     and market/web_evidence.csv (the snippets).
This is keyword matching, NOT understanding: every snippet is marked to_review. A number only moves into the benchmark or evidence CSVs after
a person has read the snippet in its source and set verified there. Public pages only, a polite pause between requests, no logins.
Run from the project folder (needs internet; pip install certifi pypdf):
    python market/fetch_sources.py                 all sources
    python market/fetch_sources.py --only navi     only sources whose lender or URL contains "navi"
Options: --pause 2.5 (seconds between requests), --no-existing (use only loss_sources.csv).   Then:  python market/load_market.py
"""
import argparse
import csv
import hashlib
import html
import io
import random
import re
import ssl
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SNAP = HERE / "snapshots"
UA = "DigitalLendingResearch/1.0 (educational portfolio project; public pages only)"
MAX_BYTES = 20_000_000
PATTERNS = {
    "credit_cost": r"credit cost",
    "gross_npa": r"gross (?:NPA|non[- ]performing)|\bGNPA\b|\bGS3\b|stage[- ]?3 (?:assets|loans)",
    "net_npa": r"net (?:NPA|non[- ]performing)|\bNNPA\b",
    "write_off": r"write[- ]?offs?|written[- ]off|wrote off|wrote-off",
    "provision_coverage": r"provision(?:ing)? coverage|\bPCR\b",
    "delinquency": r"\b(?:30|60|90)\+? ?dpd|delinquenc",
    "recovery": r"recover(?:y|ies)|collection efficiency",
    "interest_rate": r"interest rate|rate of interest|\bAPR\b|per annum|p\.a\.",
    "processing_fee": r"processing fee",
}
NUM = r"\d[\d,]*(?:\.\d+)?\s?(?:%|per ?cent|crore|cr\b|lakh)"
PER_METRIC_MAX, SNIPPET_MAX = 5, 300

def read_rows(path):
    return list(csv.DictReader(open(path, encoding="utf-8"))) if path.exists() else []

def collect_sources(use_existing):
    rows = [{"lender": r["lender"], "url": r["url"].strip(), "source_type": r["source_type"], "doc_type": r.get("doc_type", "")} for r in read_rows(HERE / "loss_sources.csv")]
    if use_existing:
        for fn, lender_col in (("lender_benchmark.csv", "lender"), ("rbi_evidence.csv", None)):
            for r in read_rows(HERE / fn):
                rows.append({"lender": r[lender_col] if lender_col else "RBI / market", "url": r["source_url"].strip(), "source_type": r["source_type"], "doc_type": fn})
    seen, out = set(), []
    for r in rows:
        if r["url"] and r["url"] not in seen:
            seen.add(r["url"]); r["source_id"] = hashlib.sha1(r["url"].encode()).hexdigest()[:8]; out.append(r)
    return out

def make_context():
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()

def fetch(url, ctx, tries=2):
    last = ""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html,application/pdf,*/*"})
            with urllib.request.urlopen(req, timeout=30, context=ctx) as resp:
                return resp.status, resp.headers.get("Content-Type", ""), resp.read(MAX_BYTES), ""
        except urllib.error.HTTPError as e:
            return e.code, "", b"", f"HTTP {e.code}"
        except Exception as e:
            last = f"{type(e).__name__}: {str(e)[:120]}"; time.sleep(2 * (k + 1))
    return 0, "", b"", last

def to_text(data, ctype, url):
    if data[:5] == b"%PDF-" or "pdf" in ctype.lower() or url.lower().endswith(".pdf"):
        from pypdf import PdfReader
        pages = [(p.extract_text() or "") for p in PdfReader(io.BytesIO(data)).pages]
        text = "\n".join(pages)
    else:
        text = data.decode("utf-8", errors="ignore")
        text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", text)
        text = html.unescape(re.sub(r"(?s)<[^>]+>", " ", text))
    return re.sub(r"\s+", " ", text).strip()

def snippets(text):
    out = []
    for metric, pat in PATTERNS.items():
        last_end, kept = -1000, 0
        for m in re.finditer(pat, text, flags=re.I):
            if kept >= PER_METRIC_MAX:
                break
            if m.start() < last_end + 200:
                continue
            win = text[max(0, m.start() - 100): m.end() + 190]
            nums = re.findall(NUM, text[m.start(): m.end() + 150], flags=re.I)     # numbers just after the keyword only, so a neighbour's number is not picked up
            if not nums:
                continue
            out.append({"metric": metric, "snippet": win[:SNIPPET_MAX].strip(), "numbers_found": " | ".join(n.strip() for n in nums[:8])})
            kept += 1; last_end = m.end()
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--pause", type=float, default=2.5)
    ap.add_argument("--no-existing", action="store_true")
    a = ap.parse_args()
    SNAP.mkdir(exist_ok=True)
    prev = {r["url"]: r["text_sha256"] for r in read_rows(HERE / "fetch_log.csv")}
    srcs = [s for s in collect_sources(not a.no_existing) if a.only.lower() in (s["lender"] + s["url"]).lower()]
    ctx, now = make_context(), datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")
    log, ev = [], []
    print(f"{len(srcs)} sources to fetch")
    for i, s in enumerate(srcs, 1):
        status, ctype, data, err = fetch(s["url"], ctx)
        text, sha = "", ""
        if data and not err:
            try:
                text = to_text(data, ctype, s["url"])
            except Exception as e:
                err = f"text extraction failed: {type(e).__name__}: {str(e)[:100]}"
        if text:
            sha = hashlib.sha256(text.encode()).hexdigest()[:16]
            (SNAP / f"{s['source_id']}.txt").write_text(text, encoding="utf-8")
            for k, sn in enumerate(snippets(text), 1):
                ev.append({"evidence_id": f"{s['source_id']}-{k}", "source_id": s["source_id"], "lender": s["lender"], "metric": sn["metric"],
                           "snippet": sn["snippet"], "numbers_found": sn["numbers_found"], "review_status": "to_review"})
        change = "error" if not text else ("new" if s["url"] not in prev else ("same" if prev[s["url"]] == sha else "changed"))
        log.append({"source_id": s["source_id"], "lender": s["lender"], "doc_type": s["doc_type"], "url": s["url"], "source_type": s["source_type"], "fetched_at": now,
                    "http_status": status, "content_type": ctype.split(";")[0], "chars": len(text), "text_sha256": sha, "change_since_last_run": change, "error": err})
        n_ev = sum(1 for e in ev if e["source_id"] == s["source_id"])
        print(f"[{i}/{len(srcs)}] {s['lender']:<10} {change:<7} {len(text):>8,} chars  {n_ev:>2} snippets  {err or ''}")
        time.sleep(a.pause * random.uniform(0.8, 1.2))
    for fn, rows, cols in (("fetch_log.csv", log, ["source_id", "lender", "doc_type", "url", "source_type", "fetched_at", "http_status", "content_type", "chars", "text_sha256", "change_since_last_run", "error"]),
                           ("web_evidence.csv", ev, ["evidence_id", "source_id", "lender", "metric", "snippet", "numbers_found", "review_status"])):
        with open(HERE / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    ok = sum(1 for r in log if r["change_since_last_run"] != "error")
    print(f"\nFetched {ok} of {len(log)} sources, {len(ev)} snippets to review. Files: market/fetch_log.csv, market/web_evidence.csv. Next: python market/load_market.py")

if __name__ == "__main__":
    main()
