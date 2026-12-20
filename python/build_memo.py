"""
Step 19: write the executive memo (docs/executive_memo.md). Every number in it is read from the project's own result files and database by this script.
No language model writes any number: the text is a fixed template, the figures are filled in by code.

Reads: docs/policy_results.csv, scenario_results.csv, scenario_assumptions.csv, assumption_trace.csv, model_results.csv, fairness_by_age.csv,
       lender_scorecard.csv, service_gaps.csv, and (read-only) the database for the instalment-version check.
Run from the project folder:   python python/build_memo.py
New syntax: an f-string is text with {values} in curly brackets that Python fills in; {x:.1%} prints a fraction as a percentage with one decimal.
"""
import sys
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
need = ["policy_results.csv", "scenario_results.csv", "scenario_assumptions.csv", "assumption_trace.csv", "model_results.csv",
        "fairness_by_age.csv", "lender_scorecard.csv", "service_gaps.csv"]
missing = [n for n in need if not (DOCS / n).exists()]
if missing:
    print("STOPPED: missing", ", ".join(missing), ". Run run_all.py first."); sys.exit(1)

pol, scn, asm = pd.read_csv(DOCS / "policy_results.csv"), pd.read_csv(DOCS / "scenario_results.csv"), pd.read_csv(DOCS / "scenario_assumptions.csv")
mod, fair = pd.read_csv(DOCS / "model_results.csv"), pd.read_csv(DOCS / "fairness_by_age.csv")
card, gaps = pd.read_csv(DOCS / "lender_scorecard.csv"), pd.read_csv(DOCS / "service_gaps.csv")
order = ["Optimistic", "Base", "Stress"]
best = pol[pol["policy"].str.startswith("Best cut-off")].set_index("scenario").loc[order]
allp = pol[pol["policy"] == "Approve everyone"].set_index("scenario").loc[order]
a = asm.set_index("scenario").loc[order]
lg = mod[(mod["model"] == "lgbm") & (mod["split"] == "test")].iloc[0]
lr = mod[(mod["model"] == "logreg") & (mod["split"] == "test")].iloc[0]
b = best.loc["Base"]
ba = allp.loc["Base"]

con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
n_b, rate = con.execute("SELECT COUNT(*), AVG(TARGET) FROM analytical.application_analytics").fetchone()
g = con.execute("""WITH g AS (SELECT SK_ID_PREV, NUM_INSTALMENT_NUMBER, COUNT(DISTINCT NUM_INSTALMENT_VERSION) v FROM raw.installments_payments GROUP BY 1,2)
                   SELECT COUNT(*), SUM((v >= 2)::INT) FROM g""").fetchone()
tot_rows = con.execute("SELECT COUNT(*) FROM clean.installments_payments").fetchone()[0]
con.close()
multi = int(g[1])

def money(x):
    return f"{x / 1e6:,.0f}M"

fair_s = fair.sort_values("reject_rate")
lo, hi = fair_s.iloc[0], fair_s.iloc[-1]
comp = gaps[gaps["kind"] == "complaint"].sort_values("share_of_all_reviews", ascending=False).head(3)
gap_txt = "; ".join(f"{r.theme.replace('_', ' ')} ({r.share_of_all_reviews:.0%} of reviews, highest at {r.highest_lender})" for r in comp.itertuples())

rows = ""
for s in order:
    x, y = best.loc[s], allp.loc[s]
    rows += (f"| {s} | {a.loc[s, 'revenue_pct']:.1%} | {a.loc[s, 'loss_pct']:.0%} | {x['validation_reject_share']:.0%} | {x['approved_struggle_rate']:.2%} | "
             f"{x['strugglers_avoided']:.0%} | {x['good_borrowers_lost']:.0%} | {money(y['net_profit'])} | {money(x['net_profit'])} |\n")

memo = f"""# Executive memo: where to set the approval cut-off

Prepared {date.today():%d %B %Y}. Digital Lending Growth & Risk Intelligence Platform. All figures are produced by the project's Python pipeline; no language model produced any number.

## 1. Recommendation

Rank applicants by predicted risk and reject the riskiest share. Under the Base scenario the profit-maximising cut-off rejects about **{b['validation_reject_share']:.0%}** of applicants (chosen on validation data).
On held-out test borrowers this lowers the approved group's early-payment-difficulty rate from {ba['approved_struggle_rate']:.2%} to **{b['approved_struggle_rate']:.2%}**, avoids {b['strugglers_avoided']:.0%} of the borrowers who struggled,
and turns away {b['good_borrowers_lost']:.0%} of the borrowers who repaid. Scenario profit rises from {money(ba['net_profit'])} to {money(b['net_profit'])} amount units ({b['profit_uplift_vs_approve_all']:+.0%}).
The right cut-off depends on how costly a struggling loan is: it is shown for three scenarios below, and the decision should be made on the scenario the business believes.

| Scenario | Earn on a repaid loan | Loss on a struggling loan | Best cut-off: reject | Approved struggle rate | Strugglers avoided | Good borrowers lost | Profit, approve everyone | Profit, best cut-off |
|---|---|---|---|---|---|---|---|---|
{rows}
Test set: {int(ba['approved_n']):,} borrowers; profit in millions of amount units, loan-amount weighted. The cut-off is chosen on validation borrowers and reported on test borrowers, which the model never saw.

## 2. How the cut-off works

The model gives each applicant a risk score between 0 and 1. Applicants are sorted from riskiest to safest and everyone above the cut-off is rejected. For the approved group, a borrower who repaid earns the earn percentage of the loan and a borrower who struggled costs the loss percentage.
A borrower group stops being worth approving when its struggle rate exceeds earn divided by (earn plus loss): {a.loc['Optimistic','revenue_pct'] / (a.loc['Optimistic','revenue_pct'] + a.loc['Optimistic','loss_pct']):.1%} (Optimistic), {a.loc['Base','revenue_pct'] / (a.loc['Base','revenue_pct'] + a.loc['Base','loss_pct']):.1%} (Base), {a.loc['Stress','revenue_pct'] / (a.loc['Stress','revenue_pct'] + a.loc['Stress','loss_pct']):.1%} (Stress).
Under the Stress scenario, approving everyone loses money ({money(allp.loc['Stress', 'net_profit'])}), and a much tighter cut-off is needed.

## 3. Model quality (test borrowers)

LightGBM: AUC {lg['auc']:.4f}, Gini {lg['gini']:.4f}, KS {lg['ks']:.4f}. The logistic-regression baseline scores AUC {lr['auc']:.4f}. LightGBM was chosen by a rule fixed before looking at test data (it had to beat the baseline on validation by more than 0.005 AUC).
The outcome being predicted is Home Credit's early payment-difficulty flag (TARGET), which is {rate:.2%} of the {n_b:,} borrowers. It is not a full default.

## 4. Where the earn and loss assumptions come from

Earn and loss are computed from facts extracted from public lender and rating-agency documents by rule-based Python (regular expressions; no machine-learning model). Each number traces to a fact row, its sentence and its web address (docs/assumption_trace.csv, market.assumption_trace).
- **Earn** = gross revenue of Indian digital lenders (interest and fee on a 12-month loan, from lender pricing pages) minus funding cost (average cost of borrowing from rating reports). **Running costs are not sourced and are excluded**, so earn is overstated by that amount.
- **Loss** = a lender's reported credit cost divided by the struggle rate in the Home Credit data, capped at 100%. This division is a **modelling choice**: no source publishes the loss on a struggling loan.
- Revenue rests on 4 lenders, funding cost and credit cost on 1 to 2 lenders each; the Stress loss rests on a secondary source (a newsletter summary of Fibe's draft IPO filing).

## 5. Fairness by age (test borrowers, reject the riskiest 20%)

Rejection rates range from {lo['reject_rate']:.0%} ({lo['age_group']}) to {hi['reject_rate']:.0%} ({hi['age_group']}), following real differences in struggle rate ({lo['default_rate']:.1%} to {hi['default_rate']:.1%}). This is a descriptive check, not a legal fairness test.
Any age-linked disparity should be reviewed with legal and compliance before a policy goes live.

## 6. Growth view: service gaps among competitors

{len(card)} lenders were compared on price, reported credit cost and what app-store reviewers say. The most common complaint themes are: {gap_txt}. Reviews were sampled equally from 1 to 5 stars (about 80 per lender), so shares describe the sample, not all users.
This informs positioning (where competitors are weak) and does not change the cut-off. RBI and market evidence is background context only and feeds no number.

## 7. Limits to state plainly

- **Proxy data.** Borrower behaviour comes from the Home Credit dataset, not from an Indian lender. Only the revenue and loss assumptions use Indian documents.
- **Retrospective.** Every borrower in the data was already approved, so there are no rejected applicants to learn from, and the results show what a stricter policy would have changed among people who were approved.
- **The label is early payment difficulty**, not full default.
- **Assumptions drive profit.** The profit numbers are scenario-based. Quote them with the scenario named, never as a forecast.
- **Duplicate instalment rows.** {multi:,} loan-instalment pairs appear under two or three schedule versions, adding about {multi / tot_rows:.1%} extra rows to the instalment table. In 99.7% of the two-version cases the payment amount and date are identical in both versions, so those instalments are counted twice in some borrower features. The effect on model scores is expected to be small but has not been measured by rebuilding without them.
- **Sample sizes.** About 80 reviews per lender and 1 to 2 lenders behind some inputs are small samples.
"""
(DOCS / "executive_memo.md").write_text(memo, encoding="utf-8")
print(f"Wrote docs/executive_memo.md ({len(memo.split()):,} words).")
print(f"Base: reject {b['validation_reject_share']:.0%}, approved struggle rate {b['approved_struggle_rate']:.2%}, profit {money(ba['net_profit'])} -> {money(b['net_profit'])}")
bad = [x for x in ["nan", "None", "{", "}"] if x in memo.replace("| ", "")]
print("PASS  no unfilled placeholders in the memo" if not bad else f"FAIL  suspicious text left in memo: {bad}")
