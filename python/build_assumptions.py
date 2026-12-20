"""
Step 17: build the scenario assumptions from the extracted facts (no LLM, no typed-in numbers).

Objective: replace the placeholder earn % and loss % in docs/scenario_assumptions.csv with numbers computed from market.extracted_facts.

Logic (plain words):
  EARN % per repaid loan, as a share of the loan
    1. From the facts, take the computed gross revenue range (interest + fee on a 12-month loan) of each lender.
    2. Optimistic = middle value of the lenders' high ends, Base = middle value of their mid points, Stress = middle value of their low ends.
    3. Subtract the funding cost: the lender's average cost of borrowing (extracted) applied to the same 12-month reducing-balance loan.
       Optimistic uses the lowest extracted cost, Base the middle, Stress the highest.
       Running costs (staff, collections, tech) are NOT sourced, so earn is "after funding cost, before running costs".
  LOSS % on a loan where the borrower struggles
    4. Lenders report credit cost = yearly credit loss as a share of loans. Our borrowers struggle at the rate measured in the Home Credit data.
       Loss on a struggling loan = credit cost / struggle rate, capped at 100%. This division is a MODELLING CHOICE, labelled as such.
    5. Optimistic = Navi credit cost in FY26 periods (middle value), Base = Navi FY25 (middle value), Stress = Fibe FY25 (middle value).
  Break-even struggle rate = earn / (earn + loss). Printed as a sanity check, not used as an input.

New syntax: statistics.median returns the middle value of a list, so one odd value cannot drag the result.
Writes: docs/scenario_assumptions.csv (same columns as before, so scenario_loss.py and policy_simulator.py need no change),
        docs/assumption_trace.csv (every number with the fact ids behind it), and DuckDB tables market.scenario_assumptions and market.assumption_trace.
Run from the project folder (close the DuckDB UI first):
    python python/build_assumptions.py              compute, check, write the CSVs and the DuckDB tables
    python python/build_assumptions.py --dry-run    compute and print only, write nothing
"""
import csv
import re
import sys
from datetime import datetime
from pathlib import Path
from statistics import median

import duckdb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "market"))
from extract_facts import gross_revenue            # same revenue formula the extractor uses (12-month reducing balance)

DRY = "--dry-run" in sys.argv
DB = ROOT / "database" / "lending.duckdb"
OUT_CSV = ROOT / "docs" / "scenario_assumptions.csv"
TRACE_CSV = ROOT / "docs" / "assumption_trace.csv"

# which facts feed each scenario's loss (a labelled modelling choice)
LOSS_RULE = {
    "Optimistic": ("Navi", "FY26"),
    "Base": ("Navi", "FY25"),
    "Stress": ("Fibe", "FY25"),
}

def year_of(period):
    """Map the period text to FY25 / FY26 (or '')."""
    p = (period or "").replace(" ", "").lower()
    if re.search(r"fy26|h1fy26|december2025|fiscal2026", p):
        return "FY26"
    if re.search(r"fy25|fiscal2025", p):
        return "FY25"
    return ""

def num(x):
    return float(x) if x not in ("", None) else None

# ---------------- read ----------------
con = duckdb.connect(str(DB), read_only=True)
facts = con.execute("SELECT fact_id, lender, metric, value_low, value_high, period FROM market.extracted_facts").fetchall()
struggle, n_borrowers = con.execute("SELECT AVG(TARGET), COUNT(*) FROM analytical.application_analytics").fetchone()
con.close()
facts = [dict(zip(["fact_id", "lender", "metric", "low", "high", "period"], r)) for r in facts]
print(f"read {len(facts)} extracted facts; Home Credit struggle rate {struggle:.4%} over {n_borrowers:,} borrowers")

trace, checks = [], []
def ok(name, cond):
    checks.append((name, bool(cond))); print(("PASS  " if cond else "FAIL  ") + name)

# ---------------- earn ----------------
rev = {}                                            # lender -> (low, high, fact_id)
for f in facts:
    if f["metric"] == "gross_revenue_pct_of_loan_computed":
        lo, hi = num(f["low"]), num(f["high"])
        lo, hi = (lo if lo is not None else hi), (hi if hi is not None else lo)
        rev.setdefault(f["lender"], []).append((lo, hi, f["fact_id"]))
lenders = sorted(rev)
lows = {l: min(x[0] for x in rev[l]) for l in lenders}
highs = {l: max(x[1] for x in rev[l]) for l in lenders}
mids = {l: (lows[l] + highs[l]) / 2 for l in lenders}
gross = {"Optimistic": median(highs.values()), "Base": median(mids.values()), "Stress": median(lows.values())}
rev_ids = ";".join(x[2] for l in lenders for x in rev[l])
print(f"gross revenue per lender (low-high): " + ", ".join(f"{l} {lows[l]}-{highs[l]}" for l in lenders))

costs = [(num(f["low"]), f["fact_id"]) for f in facts if f["metric"] == "cost_of_borrowing_pct" and num(f["low"]) is not None]
cost_vals = [c[0] for c in costs]
fund_rate = {"Optimistic": min(cost_vals), "Base": median(cost_vals), "Stress": max(cost_vals)}
cost_ids = ";".join(c[1] for c in costs)
funding = {s: gross_revenue(fund_rate[s], 0) for s in fund_rate}     # interest paid on the same reducing balance, no fee
print(f"extracted cost of borrowing: {sorted(cost_vals)}")

# ---------------- loss ----------------
credit, loss_ids = {}, {}
for s, (lender, yr) in LOSS_RULE.items():
    pick = [f for f in facts if f["metric"] == "credit_cost_pct" and f["lender"] == lender and year_of(f["period"]) == yr and num(f["low"]) is not None]
    credit[s] = median([num(f["low"]) for f in pick]) if pick else None
    loss_ids[s] = ";".join(f["fact_id"] for f in pick)
    print(f"{s}: {len(pick)} {lender} {yr} credit-cost facts -> median {credit[s]}")

# ---------------- assemble ----------------
rows = []
for s in ["Optimistic", "Base", "Stress"]:
    earn = gross[s] - funding[s]
    loss = min(1.0, credit[s] / (struggle * 100)) if credit[s] is not None else None
    rows.append({"scenario": s, "gross": gross[s], "fund_rate": fund_rate[s], "funding": funding[s], "earn": earn, "credit": credit[s], "loss": loss})
    trace += [
        (s, "gross_revenue_pct", round(gross[s], 2), "middle value across lenders of " + {"Optimistic": "high ends", "Base": "mid points", "Stress": "low ends"}[s], rev_ids),
        (s, "funding_cost_rate_pct", round(fund_rate[s], 2), {"Optimistic": "lowest", "Base": "middle", "Stress": "highest"}[s] + " extracted average cost of borrowing", cost_ids),
        (s, "funding_cost_pct_of_loan", round(funding[s], 2), "that rate applied to a 12-month reducing-balance loan", cost_ids),
        (s, "revenue_pct", round(earn, 2), "gross revenue minus funding cost (running costs not sourced, excluded)", rev_ids + ";" + cost_ids),
        (s, "credit_cost_pct", credit[s], f"middle value of {LOSS_RULE[s][0]} {LOSS_RULE[s][1]} credit costs", loss_ids[s]),
        (s, "loss_pct", None if loss is None else round(loss * 100, 1), "credit cost / struggle rate, capped at 100% (modelling choice)", loss_ids[s]),
    ]

# ---------------- checks ----------------
ok("revenue facts found for at least 3 lenders", len(lenders) >= 3)
ok("at least 3 cost-of-borrowing facts found", len(cost_vals) >= 3)
ok("a credit-cost fact found for every scenario's lender and year", all(r["credit"] is not None for r in rows))
if all(r["credit"] is not None for r in rows):
    e, l = [r["earn"] for r in rows], [r["loss"] for r in rows]
    ok("earn is positive and below 100% in every scenario", all(0 < x < 100 for x in e))
    ok("loss is above 0 and at most 100% in every scenario", all(0 < x <= 1 for x in l))
    ok("scenario order holds: earn falls and loss rises from Optimistic to Stress", e[0] > e[1] > e[2] and l[0] < l[1] < l[2])
    ok("every fact id in the trace exists in market.extracted_facts",
       {i for t in trace for i in str(t[4]).split(";") if i} <= {f["fact_id"] for f in facts})
    print("\n--- Result (before / after) ---")
    old = {"Optimistic": (12, 15), "Base": (10, 25), "Stress": (8, 40)}
    for r in rows:
        be = r["earn"] / (r["earn"] + r["loss"] * 100) * 100
        print(f"{r['scenario']:<11} earn {r['earn']:.1f}% (gross {r['gross']:.1f} - funding {r['funding']:.1f}) | loss {r['loss']*100:.0f}% (credit cost {r['credit']}% / struggle rate {struggle*100:.2f}%) "
              f"| break-even struggle rate {be:.1f}% | old placeholder {old[r['scenario']][0]}% / {old[r['scenario']][1]}%")
if not all(c for _, c in checks):
    print("\nSTOPPED: a check failed, nothing was written."); sys.exit(1)

if DRY:
    print("\nDry run: nothing written."); sys.exit(0)

# ---------------- write ----------------
note = {"Optimistic": "Highest lender revenue, lowest funding cost, Navi FY26 credit cost",
        "Base": "Middle lender revenue and funding cost, Navi FY25 credit cost",
        "Stress": "Lowest lender revenue, highest funding cost, Fibe FY25 credit cost (capped at 100%)"}
with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["scenario", "revenue_pct", "loss_pct", "note"])
    for r in rows:
        w.writerow([r["scenario"], round(r["earn"] / 100, 4), round(r["loss"], 4), note[r["scenario"]]])
with open(TRACE_CSV, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh); w.writerow(["scenario", "parameter", "value", "rule", "fact_ids"]); w.writerows(trace)

built = datetime.now().strftime("%Y-%m-%d %H:%M")
con = duckdb.connect(str(DB))
con.execute("DROP TABLE IF EXISTS market.scenario_assumptions")
con.execute("""CREATE TABLE market.scenario_assumptions (scenario VARCHAR, revenue_pct DOUBLE, loss_pct DOUBLE, gross_revenue_pct DOUBLE,
               funding_cost_pct DOUBLE, credit_cost_pct DOUBLE, struggle_rate DOUBLE, note VARCHAR, built_at VARCHAR)""")
for r in rows:
    con.execute("INSERT INTO market.scenario_assumptions VALUES (?,?,?,?,?,?,?,?,?)",
                [r["scenario"], r["earn"] / 100, r["loss"], r["gross"], r["funding"], r["credit"], struggle, note[r["scenario"]], built])
con.execute("DROP TABLE IF EXISTS market.assumption_trace")
con.execute("CREATE TABLE market.assumption_trace (scenario VARCHAR, parameter VARCHAR, value DOUBLE, rule VARCHAR, fact_ids VARCHAR)")
for t in trace:
    con.execute("INSERT INTO market.assumption_trace VALUES (?,?,?,?,?)", list(t))
n1 = con.execute("SELECT COUNT(*) FROM market.scenario_assumptions").fetchone()[0]
n2 = con.execute("SELECT COUNT(*) FROM market.assumption_trace").fetchone()[0]
con.close()
print(f"\nWrote docs/scenario_assumptions.csv, docs/assumption_trace.csv and DuckDB tables market.scenario_assumptions ({n1} rows), market.assumption_trace ({n2} rows).")
print("Next: python python/scenario_loss.py   then   python python/policy_simulator.py")
