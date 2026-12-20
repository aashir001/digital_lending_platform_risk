"""
Step 12: money rules. The Home Credit data says who struggled to pay but has no prices or profits, so we add labelled SCENARIOS.
Each scenario has two assumptions, both as a share of the loan amount (amounts are 'amount units', not rupees):
  revenue_pct : net revenue on a loan that is repaid (interest and fees, minus funding and running costs)
  loss_pct    : average net loss on a loan where the borrower struggled early (share who never repay x share of the loan lost, net of recoveries)
These are assumptions, NOT facts from the data. Edit docs/scenario_assumptions.csv (for example after the market benchmark) and re-run.
Rules per borrower (test rows only):  repaid loan -> + revenue_pct x loan amount;  struggling borrower -> - loss_pct x loan amount.
Break-even risk score = revenue / (revenue + loss): above it, an approval loses money on average (if scores are well calibrated).
Reads the database (read-only) and models/model_scores.csv. Writes docs/scenario_assumptions.csv (only if missing),
docs/scenario_results.csv and docs/scenario_by_risk_group.csv.
Run from the project folder:  python python/scenario_loss.py
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS, MODELS = ROOT / "docs", ROOT / "models"
ASSUMPTIONS = DOCS / "scenario_assumptions.csv"
DEFAULTS = pd.DataFrame({
    "scenario": ["Optimistic", "Base", "Stress"],
    "revenue_pct": [0.12, 0.10, 0.08],
    "loss_pct": [0.15, 0.25, 0.40],
    "note": ["Strong pricing, good recoveries", "Middle case", "Thin pricing, weak recoveries"]})
pd.set_option("display.width", 200)

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

# ---------------- assumptions ----------------
if ASSUMPTIONS.exists():
    A = pd.read_csv(ASSUMPTIONS)
    print(f"using the existing assumptions file ({ASSUMPTIONS.name}); delete it to restore the defaults")
else:
    A = DEFAULTS.copy()
    A.to_csv(ASSUMPTIONS, index=False)
    print(f"wrote default assumptions to docs/{ASSUMPTIONS.name} (edit it and re-run to try your own)")
A["breakeven_score"] = A["revenue_pct"] / (A["revenue_pct"] + A["loss_pct"])
print("\n--- Scenario assumptions (labelled assumptions, not data) ---")
for _, r in A.iterrows():
    print(f"    {r['scenario']:11s} repaid loan earns {100 * r['revenue_pct']:.0f}% of the loan, a struggling loan loses {100 * r['loss_pct']:.0f}%  ->  break-even risk score {100 * r['breakeven_score']:.1f}%")

# ---------------- load test borrowers ----------------
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
test = con.execute("""SELECT m.SK_ID_CURR, m.TARGET, m.AMT_CREDIT FROM analytical.application_analytics m
                      JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split = 'test' ORDER BY m.SK_ID_CURR""").df()
sc = pd.read_csv(MODELS / "model_scores.csv")
sc = sc[sc["split"] == "test"][["SK_ID_CURR", "TARGET", "score_final"]].rename(columns={"TARGET": "TARGET_scores"})
df = test.merge(sc, on="SK_ID_CURR", how="left")
y, loan, score = df["TARGET"].to_numpy().astype(int), df["AMT_CREDIT"].to_numpy().astype("float64"), df["score_final"].to_numpy()
n, vol = len(df), loan.sum()
print(f"\n{n:,} test borrowers, total loan volume {vol / 1e6:,.1f}M amount units, {int(y.sum()):,} struggled ({100 * y.mean():.2f}%)")

# risk groups: same definition as the training script (10 = highest scores)
df["risk_group"] = pd.qcut(df["score_final"].rank(method="first"), 10, labels=False) + 1

# ---------------- portfolio result if everyone is approved ----------------
rows, grp_rows = [], []
for _, a in A.iterrows():
    profit = np.where(y == 0, a["revenue_pct"] * loan, -a["loss_pct"] * loan)
    df[f"profit_{a['scenario']}"] = profit
    rev, loss = profit[y == 0].sum(), -profit[y == 1].sum()
    rows.append({"scenario": a["scenario"], "loan_volume": vol, "revenue_from_repaid_loans": rev, "losses_on_struggling_loans": loss,
                 "net_profit": rev - loss, "net_profit_pct_of_volume": (rev - loss) / vol, "breakeven_score": a["breakeven_score"],
                 "avg_loan": loan.mean(), "gain_per_good_loan": a["revenue_pct"] * loan[y == 0].mean(), "loss_per_struggling_loan": a["loss_pct"] * loan[y == 1].mean()})
    g = df.groupby("risk_group").agg(borrowers=("TARGET", "size"), strugglers=("TARGET", "sum"), loan_volume=("AMT_CREDIT", "sum"), profit=(f"profit_{a['scenario']}", "sum")).reset_index()
    g["scenario"] = a["scenario"]
    g["struggled_rate"] = g["strugglers"] / g["borrowers"]
    g["profit_pct_of_volume"] = g["profit"] / g["loan_volume"]
    g["breakeven_score"] = a["breakeven_score"]
    grp_rows.append(g)
res = pd.DataFrame(rows)
grp = pd.concat(grp_rows, ignore_index=True)
res.to_csv(DOCS / "scenario_results.csv", index=False)
grp.to_csv(DOCS / "scenario_by_risk_group.csv", index=False)

print("\n--- If every test borrower had been approved (amount units, millions) ---")
for _, r in res.iterrows():
    print(f"    {r['scenario']:11s} revenue {r['revenue_from_repaid_loans'] / 1e6:8,.1f}M   losses {r['losses_on_struggling_loans'] / 1e6:8,.1f}M   net {r['net_profit'] / 1e6:8,.1f}M  "
          f"({100 * r['net_profit_pct_of_volume']:.1f}% of volume)")
print(f"    average loan {loan.mean():,.0f}; in the base case a repaid loan earns about {res.loc[res.scenario == 'Base', 'gain_per_good_loan'].iloc[0]:,.0f} and a struggling one loses about {res.loc[res.scenario == 'Base', 'loss_per_struggling_loan'].iloc[0]:,.0f} (on average)")

print("\n--- Profit by risk group, as % of that group's loan volume (group 10 = riskiest 10% by model score) ---")
pv = grp.pivot(index="risk_group", columns="scenario", values="profit_pct_of_volume")[list(A["scenario"])]
sr = grp[grp["scenario"] == A["scenario"].iloc[0]].set_index("risk_group")["struggled_rate"]
print("    group  struggled-rate  " + "  ".join(f"{s:>11s}" for s in pv.columns))
for g in sorted(pv.index, reverse=True):
    print(f"    {g:>5d}  {100 * sr[g]:13.2f}%  " + "  ".join(f"{100 * pv.loc[g, s]:+10.1f}%" for s in pv.columns))
for _, a in A.iterrows():
    neg = [int(g) for g in sorted(pv.index, reverse=True) if pv.loc[g, a["scenario"]] < 0]
    print(f"    {a['scenario']:11s} loses money in risk groups: {neg if neg else 'none'}")

# ---------------- checks ----------------
print("\n--- Checks, scenario loss ---")
res_ck = []
split_n = con.execute("SELECT COUNT(*) FROM analytical.split_assignment WHERE split = 'test'").fetchone()[0]
split_d = con.execute("SELECT SUM(m.TARGET) FROM analytical.application_analytics m JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split = 'test'").fetchone()[0]
direct_vol = con.execute("SELECT SUM(m.AMT_CREDIT) FROM analytical.application_analytics m JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split = 'test'").fetchone()[0]
res_ck.append(ok("test rows and defaults match the split table", n == split_n and int(y.sum()) == int(split_d), f"{n:,} rows, {int(y.sum()):,} defaults"))
res_ck.append(ok("every test borrower has a model score, and the outcome matches the scores file", df["score_final"].notna().all() and bool((df["TARGET"] == df["TARGET_scores"]).all())))
res_ck.append(ok("loan amounts are present and positive for every test borrower", bool(df["AMT_CREDIT"].notna().all() and (df["AMT_CREDIT"] > 0).all())))
res_ck.append(ok("loan volume equals a direct SQL sum", abs(vol - direct_vol) < 1, f"{vol:,.0f}"))
res_ck.append(ok("assumptions are valid (names unique, rates between 0 and 1, loss above 0)",
                 A["scenario"].is_unique and bool(A["revenue_pct"].between(0, 1).all()) and bool(A["loss_pct"].between(0, 1).all()) and bool((A["loss_pct"] > 0).all())))
res_ck.append(ok("net profit = revenue - losses, recomputed another way, in every scenario",
                 all(abs(r["net_profit"] - (A.loc[A.scenario == r["scenario"], "revenue_pct"].iloc[0] * loan[y == 0].sum() - A.loc[A.scenario == r["scenario"], "loss_pct"].iloc[0] * loan[y == 1].sum())) < 1 for _, r in res.iterrows())))
res_ck.append(ok("break-even: a borrower scored at the break-even level has zero expected profit",
                 bool(np.allclose(A["revenue_pct"] * (1 - A["breakeven_score"]) - A["loss_pct"] * A["breakeven_score"], 0, atol=1e-12))))
res_ck.append(ok("risk-group profits add up to the portfolio net profit, every scenario",
                 all(abs(grp.loc[grp.scenario == s, "profit"].sum() - res.loc[res.scenario == s, "net_profit"].iloc[0]) < 1 for s in A["scenario"])))
res_ck.append(ok("risk groups are equal in size (within 1) and cover every borrower", int(grp["borrowers"].max() - grp.groupby("scenario")["borrowers"].min().min()) <= 1 and int(grp[grp.scenario == A.scenario.iloc[0]]["borrowers"].sum()) == n))
res_ck.append(ok("better pricing and recoveries always give higher profit (scenario order follows the assumptions)",
                 bool((res.set_index("scenario")["net_profit"].reindex(A.sort_values(["revenue_pct", "loss_pct"], ascending=[False, True])["scenario"]).diff().dropna() <= 0).all())))
res_ck.append(ok("the riskiest group loses more money than the safest, every scenario",
                 all(pv.loc[10, s] < pv.loc[1, s] for s in pv.columns)))
res_ck.append(ok("output files written", all((DOCS / f).exists() for f in ["scenario_assumptions.csv", "scenario_results.csv", "scenario_by_risk_group.csv"])))
con.close()
print(f"\n{sum(res_ck)} of {len(res_ck)} checks passed.")
print("Done. These are labelled assumptions: say so whenever a profit number is quoted. Wrote docs/scenario_results.csv and docs/scenario_by_risk_group.csv.")
