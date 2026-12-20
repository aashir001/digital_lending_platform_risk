# Executive memo: where to set the approval cut-off

Prepared 20 December 2026. Digital Lending Growth & Risk Intelligence Platform. All figures are produced by the project's Python pipeline; no language model produced any number.

## 1. Recommendation

Rank applicants by predicted risk and reject the riskiest share. Under the Base scenario the profit-maximising cut-off rejects about **19%** of applicants (chosen on validation data).
On held-out test borrowers this lowers the approved group's early-payment-difficulty rate from 8.07% to **4.46%**, avoids 55% of the borrowers who struggled,
and turns away 16% of the borrowers who repaid. Scenario profit rises from 940M to 1,227M amount units (+31%).
The right cut-off depends on how costly a struggling loan is: it is shown for three scenarios below, and the decision should be made on the scenario the business believes.

| Scenario | Earn on a repaid loan | Loss on a struggling loan | Best cut-off: reject | Approved struggle rate | Strugglers avoided | Good borrowers lost | Profit, approve everyone | Profit, best cut-off |
|---|---|---|---|---|---|---|---|---|
| Optimistic | 12.3% | 29% | 5% | 6.54% | 23% | 3% | 2,556M | 2,595M |
| Base | 7.9% | 53% | 19% | 4.46% | 55% | 16% | 940M | 1,227M |
| Stress | 3.0% | 100% | 63% | 1.96% | 91% | 61% | -1,317M | 95M |

Test set: 46,127 borrowers; profit in millions of amount units, loan-amount weighted. The cut-off is chosen on validation borrowers and reported on test borrowers, which the model never saw.

## 2. How the cut-off works

The model gives each applicant a risk score between 0 and 1. Applicants are sorted from riskiest to safest and everyone above the cut-off is rejected. For the approved group, a borrower who repaid earns the earn percentage of the loan and a borrower who struggled costs the loss percentage.
A borrower group stops being worth approving when its struggle rate exceeds earn divided by (earn plus loss): 29.9% (Optimistic), 13.1% (Base), 2.9% (Stress).
Under the Stress scenario, approving everyone loses money (-1,317M), and a much tighter cut-off is needed.

## 3. Model quality (test borrowers)

LightGBM: AUC 0.7843, Gini 0.5687, KS 0.4258. The logistic-regression baseline scores AUC 0.7652. LightGBM was chosen by a rule fixed before looking at test data (it had to beat the baseline on validation by more than 0.005 AUC).
The outcome being predicted is Home Credit's early payment-difficulty flag (TARGET), which is 8.07% of the 307,511 borrowers. It is not a full default.

## 4. Where the earn and loss assumptions come from

Earn and loss are computed from facts extracted from public lender and rating-agency documents by rule-based Python (regular expressions; no machine-learning model). Each number traces to a fact row, its sentence and its web address (docs/assumption_trace.csv, market.assumption_trace).
- **Earn** = gross revenue of Indian digital lenders (interest and fee on a 12-month loan, from lender pricing pages) minus funding cost (average cost of borrowing from rating reports). **Running costs are not sourced and are excluded**, so earn is overstated by that amount.
- **Loss** = a lender's reported credit cost divided by the struggle rate in the Home Credit data, capped at 100%. This division is a **modelling choice**: no source publishes the loss on a struggling loan.
- Revenue rests on 4 lenders, funding cost and credit cost on 1 to 2 lenders each; the Stress loss rests on a secondary source (a newsletter summary of Fibe's draft IPO filing).

## 5. Fairness by age (test borrowers, reject the riskiest 20%)

Rejection rates range from 8% (60 and over) to 33% (under 30), following real differences in struggle rate (4.8% to 11.9%). This is a descriptive check, not a legal fairness test.
Any age-linked disparity should be reviewed with legal and compliance before a policy goes live.

## 6. Growth view: service gaps among competitors

6 lenders were compared on price, reported credit cost and what app-store reviewers say. The most common complaint themes are: app problems (6% of reviews, highest at CASHe); rejection or limit (5% of reviews, highest at KreditBee); customer support (5% of reviews, highest at Moneyview). Reviews were sampled equally from 1 to 5 stars (about 80 per lender), so shares describe the sample, not all users.
This informs positioning (where competitors are weak) and does not change the cut-off. RBI and market evidence is background context only and feeds no number.

## 7. Limits to state plainly

- **Proxy data.** Borrower behaviour comes from the Home Credit dataset, not from an Indian lender. Only the revenue and loss assumptions use Indian documents.
- **Retrospective.** Every borrower in the data was already approved, so there are no rejected applicants to learn from, and the results show what a stricter policy would have changed among people who were approved.
- **The label is early payment difficulty**, not full default.
- **Assumptions drive profit.** The profit numbers are scenario-based. Quote them with the scenario named, never as a forecast.
- **Duplicate instalment rows.** 89,897 loan-instalment pairs appear under two or three schedule versions, adding about 0.7% extra rows to the instalment table. In 99.7% of the two-version cases the payment amount and date are identical in both versions, so those instalments are counted twice in some borrower features. The effect on model scores is expected to be small but has not been measured by rebuilding without them.
- **Sample sizes.** About 80 reviews per lender and 1 to 2 lenders behind some inputs are small samples.
