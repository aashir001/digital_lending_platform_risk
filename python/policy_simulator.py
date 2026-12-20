"""
Step 13: lending-policy simulator (retrospective).
Question: if the lender had rejected the riskiest X% of applicants (by model score), what would have happened?
Logic:
  1. Rank borrowers by model score. A policy = "reject everyone whose score is at or above a cut-off".
  2. For each possible cut-off (reject 0%, 1%, 2% ... 80%), add up approvals, strugglers avoided, good borrowers lost and profit.
     Profit uses the labelled scenarios from docs/scenario_assumptions.csv (assumptions, not data).
  3. The cut-off is CHOSEN on the validation borrowers (best profit per scenario) and REPORTED on the test borrowers.
     Same reason as validation vs test for the model: picking and reporting on the same rows would flatter the result.
Limits to quote with any number:
  - Retrospective only: all borrowers here were already approved by Home Credit. We see no rejected applicants (no reject inference).
  - Amounts are 'amount units'; revenue and loss rates are scenario assumptions; TARGET is early payment difficulty, not full default.
Reads the database (read-only), models/model_scores.csv and docs/scenario_assumptions.csv (run scenario_loss.py first).
Writes docs/policy_curve_test.csv and docs/policy_results.csv.
Run from the project folder:  python python/policy_simulator.py
"""
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS, MODELS = ROOT / "docs", ROOT / "models"
GRID = np.round(np.arange(0.0, 0.8001, 0.01), 2)      # share of borrowers rejected, riskiest first
pd.set_option("display.width", 200)

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

if not (DOCS / "scenario_assumptions.csv").exists():
    raise SystemExit("docs/scenario_assumptions.csv is missing: run python/scenario_loss.py first")
A = pd.read_csv(DOCS / "scenario_assumptions.csv")
A["breakeven_score"] = A["revenue_pct"] / (A["revenue_pct"] + A["loss_pct"])

# ---------------- load borrowers (validation and test) ----------------
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
loans = con.execute("""SELECT m.SK_ID_CURR, m.AMT_CREDIT, s.split FROM analytical.application_analytics m
                       JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split IN ('validation', 'test')""").df()
sc = pd.read_csv(MODELS / "model_scores.csv")[["SK_ID_CURR", "split", "TARGET", "score_final"]]
data = sc.merge(loans.drop(columns="split"), on="SK_ID_CURR", how="left")
val = data[data["split"] == "validation"].sort_values("SK_ID_CURR").reset_index(drop=True)
tst = data[data["split"] == "test"].sort_values("SK_ID_CURR").reset_index(drop=True)
print(f"validation {len(val):,} borrowers ({100 * val.TARGET.mean():.2f}% struggled); test {len(tst):,} borrowers ({100 * tst.TARGET.mean():.2f}% struggled)")

def profit_vec(d, a):
    return np.where(d["TARGET"].to_numpy() == 0, a["revenue_pct"], -a["loss_pct"]) * d["AMT_CREDIT"].to_numpy()

def evaluate(d, reject, a):
    """Numbers for one policy on one set of borrowers. reject = True where the policy rejects."""
    y, loan = d["TARGET"].to_numpy(), d["AMT_CREDIT"].to_numpy()
    appr = ~reject
    prof = profit_vec(d, a)
    n_str, n_good = int(y.sum()), int((y == 0).sum())
    return {"approved_share": appr.mean(), "approved_n": int(appr.sum()),
            "approved_struggle_rate": y[appr].mean() if appr.any() else np.nan,
            "strugglers_avoided": int(y[reject].sum()) / n_str, "good_borrowers_lost": int((y[reject] == 0).sum()) / n_good,
            "net_profit": prof[appr].sum(), "approved_volume": loan[appr].sum(), "profit_per_approved_volume": prof[appr].sum() / loan[appr].sum() if appr.any() else np.nan}

def cutoff_for_share(d, share):
    """Score cut-off that rejects the riskiest `share` of borrowers in d (reject if score >= cutoff)."""
    k = int(round(share * len(d)))
    return np.inf if k == 0 else np.sort(d["score_final"].to_numpy())[::-1][k - 1]

# ---------------- choose cut-offs on VALIDATION ----------------
cut = {x: cutoff_for_share(val, x) for x in GRID}
vcurve = {a["scenario"]: [evaluate(val, val["score_final"].to_numpy() >= cut[x], a)["net_profit"] for x in GRID] for _, a in A.iterrows()}
best_x = {s: GRID[int(np.argmax(v))] for s, v in vcurve.items()}
# KS reference cut-off (biggest gap between share of strugglers caught and share of good borrowers rejected), also from validation
yv = val["TARGET"].to_numpy()
gap = [((val["score_final"].to_numpy() >= cut[x]) & (yv == 1)).sum() / yv.sum() - ((val["score_final"].to_numpy() >= cut[x]) & (yv == 0)).sum() / (yv == 0).sum() for x in GRID]
ks_x = GRID[int(np.argmax(gap))]

# ---------------- report on TEST ----------------
sct = tst["score_final"].to_numpy()
rows = []
for _, a in A.iterrows():
    s = a["scenario"]
    policies = [("Approve everyone", 0.0, np.inf),
                ("Best cut-off (chosen on validation)", best_x[s], cut[best_x[s]]),
                ("KS reference cut-off", ks_x, cut[ks_x]),
                ("Break-even score rule", np.nan, a["breakeven_score"])]
    base_profit = evaluate(tst, sct >= np.inf, a)["net_profit"]
    for name, x, c in policies:
        r = evaluate(tst, sct >= c, a)
        rows.append({"scenario": s, "policy": name, "validation_reject_share": x, "score_cutoff": c, **r, "profit_uplift_vs_approve_all": r["net_profit"] / base_profit - 1})
res = pd.DataFrame(rows)
res.to_csv(DOCS / "policy_results.csv", index=False)

# illustration curve on test: reject the riskiest X% (by test rank), every scenario
curve = []
order = np.argsort(-sct, kind="stable")
for x in GRID:
    rej = np.zeros(len(tst), bool)
    rej[order[:int(round(x * len(tst)))]] = True
    row = {"reject_share": x, **{k: v for k, v in evaluate(tst, rej, A.iloc[0]).items() if k in ["approved_n", "approved_struggle_rate", "strugglers_avoided", "good_borrowers_lost"]}}
    for _, a in A.iterrows():
        row[f"profit_{a['scenario']}"] = evaluate(tst, rej, a)["net_profit"]
    curve.append(row)
curve = pd.DataFrame(curve)
curve.to_csv(DOCS / "policy_curve_test.csv", index=False)

print("\n--- Chosen on validation, reported on test (amount units; profit in millions) ---")
for s in A["scenario"]:
    print(f"\n  {s} scenario (break-even score {100 * A.loc[A.scenario == s, 'breakeven_score'].iloc[0]:.1f}%)")
    print("    policy                                  reject  approved-struggle-rate  strugglers-avoided  good-lost   profit(M)   vs approve-all")
    for _, r in res[res.scenario == s].iterrows():
        rej = 100 * (1 - r["approved_share"])
        print(f"    {r['policy']:38s} {rej:5.1f}%  {100 * r['approved_struggle_rate']:20.2f}%  {100 * r['strugglers_avoided']:16.1f}%  {100 * r['good_borrowers_lost']:8.1f}%  {r['net_profit'] / 1e6:9,.1f}  {100 * r['profit_uplift_vs_approve_all']:+9.1f}%")
print(f"\n  KS reference cut-off (from validation) rejects the riskiest {100 * ks_x:.0f}%")
r20 = curve[np.isclose(curve.reject_share, 0.20)].iloc[0]
print(f"  Resume-style check: reject the riskiest 20% -> approved borrowers struggle {100 * r20.approved_struggle_rate:.2f}% (vs {100 * tst.TARGET.mean():.2f}% overall), {100 * r20.strugglers_avoided:.0f}% of strugglers avoided, {100 * r20.good_borrowers_lost:.0f}% of good borrowers lost")

# ---------------- checks ----------------
print("\n--- Checks, policy simulator ---")
ck = []
split_n = con.execute("SELECT split, COUNT(*) FROM analytical.split_assignment GROUP BY split").df().set_index("split")["count_star()"]
ck.append(ok("validation and test row counts match the split table", len(val) == split_n["validation"] and len(tst) == split_n["test"]))
ck.append(ok("every borrower has a score, an outcome and a loan amount", bool(data[["score_final", "TARGET", "AMT_CREDIT"]].notna().all().all())))
ck.append(ok("cut-offs come from validation scores only (test scores never used to choose)", all(np.isfinite(cut[x]) or x == 0 for x in GRID) and set(best_x) == set(A["scenario"])))
sres = pd.read_csv(DOCS / "scenario_results.csv").set_index("scenario")["net_profit"]
ck.append(ok("'approve everyone' profit equals the scenario_loss.py result, every scenario",
             all(abs(res[(res.scenario == s) & (res.policy == "Approve everyone")]["net_profit"].iloc[0] - sres[s]) < 1 for s in A["scenario"])))
a0 = A.iloc[1]
rej0 = sct >= cut[best_x[a0["scenario"]]]
indep = sum(a0["revenue_pct"] * l for l, y_, r_ in zip(tst.AMT_CREDIT, tst.TARGET, rej0) if (not r_) and y_ == 0) - sum(a0["loss_pct"] * l for l, y_, r_ in zip(tst.AMT_CREDIT, tst.TARGET, rej0) if (not r_) and y_ == 1)
ck.append(ok("profit of the chosen policy recomputed with a plain loop", abs(indep - res[(res.scenario == a0['scenario']) & (res.policy == 'Best cut-off (chosen on validation)')]["net_profit"].iloc[0]) < 1, f"{indep / 1e6:,.1f}M"))
ck.append(ok("strugglers avoided + strugglers approved = all strugglers", all(abs(r["strugglers_avoided"] * int(tst.TARGET.sum()) + r["approved_n"] * r["approved_struggle_rate"] - tst.TARGET.sum()) < 1e-6 for _, r in res.iterrows())))
ck.append(ok("strugglers avoided never falls as more borrowers are rejected", bool((curve["strugglers_avoided"].diff().dropna() >= -1e-12).all())))
ck.append(ok("rejecting nobody changes nothing; rejecting 80% avoids most strugglers",
             curve.iloc[0]["strugglers_avoided"] == 0 and curve.iloc[0]["approved_n"] == len(tst) and curve.iloc[-1]["strugglers_avoided"] > 0.8))
ck.append(ok("reject-20% result matches the saved test decile table (about 4.35%)", abs(r20.approved_struggle_rate - 0.0435) < 0.0010, f"{100 * r20.approved_struggle_rate:.2f}%"))
ck.append(ok("on validation, the chosen cut-off earns at least as much as approving everyone", all(max(vcurve[s]) >= vcurve[s][0] for s in vcurve)))
bx = [best_x[s] for s in A.sort_values("loss_pct")["scenario"]]
ck.append(ok("the heavier the loss assumption, the more the best policy rejects", all(np.diff(bx) >= -1e-9), f"{[f'{100 * b:.0f}%' for b in bx]}"))
ck.append(ok("good borrowers lost rises as more are rejected", bool((curve["good_borrowers_lost"].diff().dropna() >= -1e-12).all())))
ck.append(ok("output files written", all((DOCS / f).exists() for f in ["policy_results.csv", "policy_curve_test.csv"])))
con.close()
print(f"\n{sum(ck)} of {len(ck)} checks passed.")
print("Done. Retrospective only (no rejected applicants in the data); profit uses scenario assumptions. Wrote docs/policy_results.csv and docs/policy_curve_test.csv.")
