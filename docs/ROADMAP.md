# Digital Lending Growth & Risk Intelligence Platform: Build Roadmap

Hypothetical client: a Series A Indian digital lender (unsecured personal loans).
Data: Home Credit Default Risk (real-data proxy, NOT Indian, NOT the startup's own data).
Rule: build in order. Every number in the final report must trace to a query, a script output or an archived source.

## How the tools split the work
- Python (`python/*.py`): runs each step with one command, connects to DuckDB, does statistics, modelling, simulator, dashboard.
- SQL (`sql/*.sql`): joins, grouping and summaries inside DuckDB. Python reads and runs these files.
- Excel (`excel/*.xlsx`): competitor notes, assumptions register, spot-check reconciliations. Not a master database.
- Streamlit (`dashboard/app.py`): final presentation only.

## Fixed decisions
- Target = TARGET column = early payment difficulty. Never call it lifetime default or regulatory PD.
- Exclude gender (CODE_GENDER) from model inputs. Check performance across age groups.
- Do not show amounts in rupees. Call them "amount units" (currency is not stated in the data).
- Dates are days relative to each application (negative = before). No calendar dates, so no "growth over time" charts.
- Rejected applicants have no repayment outcome, so the simulator is a retrospective illustration, not proof of causal impact.
- Aggregate each history table to one row per borrower BEFORE joining. Never join raw history tables directly.
- Add up split payments per instalment before counting late or short payments.
- Build the database in a scratch folder, then copy it into `database/` (this folder blocks file deletion, which DuckDB needs while saving).

## Status
- [x] Step 0: folders created, CSVs placed in `data/raw/home_credit/`
- [x] Step 1: ingestion (`python/ingestion.py`, schema `raw`)
- [x] Step 2: data quality (`python/data_quality.py`)
- [x] Step 3: clean relational layer (`python/build_clean_layer.py`, `python/data_quality_clean.py`)
- [x] Step 4: borrower summary tables (`python/feature_engineering.py`)
- [x] Step 5: master table and leakage checks (`python/build_master.py`, `python/leakage_checks.py`)
- [x] Step 6 and 7: business, customer and portfolio analytics (`python/statistical_analysis.py`, dashboard Features page)
- [x] Step 8: risk model (`python/make_split.py`, `python/train_model.py`)
- [x] Step 9: explainability and fairness by age (`python/explain_model.py`)
- [x] Step 10: financial scenario proxy (`python/scenario_loss.py`)
- [x] Step 11: policy simulator (`python/policy_simulator.py`, sweep 0 to 80% rejected)
- [x] Step 12: market research as a pipeline with no language model: sources -> `market/fetch_sources.py` -> `market/extract_facts.py` -> `market/load_market.py` -> `python/build_assumptions.py`; lender scorecard `market/build_scorecard.py`
- [x] Step 13: dashboard (`dashboard/app.py`, 8 pages including Market evidence)
- [x] Step 14: executive memo (`python/build_memo.py` -> `docs/executive_memo.md`), `README.md`, `run_all.py`, build log PDF
- [ ] Open: instalment rows under two schedule versions (about 90,000 pairs, 99.7% with identical payment and date) are counted twice in some features; measure the effect by rebuilding with the latest version only
- [ ] Open: JavaScript-only source pages (CRISIL 2023 Navi page, Navi 10-lakh page) need another copy; running costs and eligibility are not extracted

Run everything: `python run_all.py` (see its header for options).

## Facts confirmed in Step 1 (raw data)
- Total rows across 8 files: about 58.5M.
- application_train 307,511 rows, 122 columns. TARGET = 1 for 24,825 rows (8.07%).
- application_test 48,744 rows, no TARGET. No overlap with train.
- previous_application 1,670,214 rows. bureau 1,716,428. bureau_balance 27,299,925.
- POS_CASH_balance 10,001,358. credit_card_balance 3,840,312. installments_payments 13,605,401.
- SK_ID_CURR, SK_ID_PREV (previous_application) and SK_ID_BUREAU (bureau) are unique in their own tables.
- bureau_balance (SK_ID_BUREAU, MONTHS_BALANCE) has no duplicates.
- installments_payments: 640,905 rows share (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER) with another row (split payments).
- installments_payments: 1,250,826 rows have an SK_ID_PREV that is not in previous_application (orphans; decide treatment in Step 2).
- Every bureau row matches an application.

---

## Step 2: Data quality
Aim: know exactly which rows can be trusted, and never drop anything silently.
Files: `python/data_quality.py`, `sql/staging/dq_*.sql`
Work:
1. Row counts per table (store, so a later reload that changes counts is flagged).
2. Key checks: uniqueness of each primary key and each composite key.
3. Foreign-key coverage for every relationship in the roadmap (report orphan counts and percentages).
4. Missing-value percentage per column, flag columns above thresholds.
5. Invalid values: negative ages or amounts, impossible ratios, placeholder codes (for example DAYS_EMPLOYED = 365243, a known sentinel), XNA categories.
6. Unexpected categories: compare each categorical column to its documented values in `HomeCredit_columns_description.csv`.
7. Date logic: days fields should be zero or negative where they mean "before application"; payment date vs due date direction.
8. Failed rows go to `dq.failed_rows` with table, key, rule name and reason code.
Output: `dq.rule_results` (rule, table, rows checked, rows failed, severity), `dq.failed_rows`, `docs/data_quality_report.md`.
Done when: about 30 rules run with one command, and each failure has a documented decision (fix, flag, or keep).

## Step 3: Clean relational layer
Aim: trusted copies of the 7 logical tables, same grain as the source.
Files: `sql/relational/*.sql`, `python/build_clean_layer.py`
Work:
1. `clean.application_current` = train + test stacked, with `source_split` and TARGET null for test.
2. Fix sentinels (DAYS_EMPLOYED 365243 to NULL plus a flag column), standardise XNA to NULL.
3. `clean.installments_payments`: add a per-instalment table that sums split payments (due amount once, paid amount summed, last payment date).
4. Keep orphan rows in a flagged state, not deleted.
5. Add primary keys and document grain per table.
Output: schema `clean` in DuckDB, `docs/table_grain.md`.
Done when: row counts reconcile to raw minus documented exclusions.

## Step 4: Borrower summary tables (feature engineering)
Aim: turn millions of history rows into one row per borrower.
Files: `sql/analytical/feature_*.sql`, `python/feature_engineering.py`
Tables (each one row per SK_ID_CURR): `customer_previous_summary`, `customer_bureau_summary`, `customer_bureau_monthly_summary`, `customer_pos_summary`, `customer_card_summary`, `customer_installment_summary`.
Method:
1. Choose measures per source (counts, late share, average and max delay, underpaid share, balances, utilisation, overdue amounts).
2. Compute each over time windows relative to the application: all history, last 12, 6, 3 months (using the negative day/month fields).
3. Target about 200 NEW features overall. Count only features we create, not original application columns.
4. Name features consistently: `<source>_<measure>_<window>`.
5. Document every feature in `docs/feature_dictionary.md` (definition, source table, window, null meaning).
Done when: each table has one row per borrower (assert row count = distinct SK_ID_CURR) and the feature dictionary is complete.

## Step 5: Master table and leakage checks
Aim: one modelling table with no accidental row multiplication and no future information.
Files: `sql/analytical/application_analytics.sql`, `python/leakage_checks.py`
Work:
1. LEFT JOIN the six summaries to `clean.application_current`.
2. Assert rows = 356,255 (train + test) and 307,511 labelled.
3. Check every feature uses only information dated at or before the application (day fields <= 0).
4. Drop or flag fields that could leak the outcome.
5. Save a Parquet copy in `data/processed/parquet_files/`.
Done when: row counts match, leakage checks pass, the dictionary lists which fields were excluded and why.

## Step 6: Business and customer analytics
Aim: understand who applies and how they differ in payment difficulty.
Files: `python/statistical_analysis.py`, `sql/analytical/segments_*.sql`
Work:
1. Profiles: income, loan amount, employment, age, family, existing obligations.
2. Previous application patterns (approved vs refused). Label as Home Credit history, not the startup's own approval rate.
3. Rule-based segments (income band, debt load, credit history length, employment type), then clustering to find hidden groups.
4. Per segment: customer count, average request, payment-difficulty rate, sample size.
5. Hypothesis tests with sample size, effect size, confidence interval and limitation noted for each. Example: more late historical payments vs difficulty rate.
Output: `docs/business_analytics_report.md`, `excel/` summary sheets.

## Step 7: Repayment and portfolio analytics
Aim: show how borrowers have managed obligations before.
Work: late-payment proportions, delinquency frequency, overdue amounts, utilisation, number of active accounts, and which combinations point to higher difficulty rates.
Note: this is observed borrower history, not the startup's own loan book.

## Step 8: Risk model
Aim: estimate how likely an applicant is to have early payment difficulty.
Files: `python/risk_model.py`
Work:
1. Split labelled data into train / validation / holdout (stratified, fixed seed). Fit all preprocessing on train only.
2. Model 1: logistic regression (impute, encode, scale). Model 2: LightGBM.
3. Metrics: ROC-AUC, precision-recall AUC, precision, recall, F1, confusion matrix at a stated threshold, calibration curve, Brier score.
4. Handle imbalance (about 8% positives) with class weights or thresholds, and say which.
5. Document that no true time-based split exists because dates are relative.
6. Save model, feature list, preprocessing, parameters, metrics and metadata to `models/` with a version tag.
Done when: both models beat a naive baseline on holdout, with numbers recorded for the resume bullet.

## Step 9: Explainability and fairness checks
- Logistic coefficients, LightGBM feature importance, SHAP (global and a few individual borrowers).
- Performance by segment and by age group. CODE_GENDER stays out of the model.
- Wording: importance shows association, not cause.

## Step 10: Financial scenario proxy
Aim: turn risk into amounts, honestly labelled.
Work: use requested loan amount (AMT_CREDIT) as the exposure proxy. Loss proxy = predicted risk x assumed loss severity x exposure, under low / medium / high severity assumptions held in an assumptions register (`excel/financial_scenarios.xlsx`). Call it a scenario loss proxy, never ECL or actual losses.

## Step 11: Policy simulator
Aim: show the trade-off between lending volume and risk.
Work:
1. Conservative / balanced / aggressive policies by predicted-risk cut-off.
2. Per policy: eligible applicants and share, average predicted risk, observed difficulty rate among eligible labelled holdout applicants, total requested amount, exposure proxy, scenario loss proxy.
3. Sensitivity to cut-off, severity assumption and segment.
4. Limit stated on every output: outcomes only exist for the labelled population, so this is retrospective.
Output: the numbers for the policy bullet ("approve lowest-risk X% to cut rate from 8% to Y%").

## Step 12: Market research (parallel, manual)
Aim: give the business setting, with proof saved locally.
Tables: `research_sources`, `market_metrics`, `competitors`, `competitor_products`, `customer_feedback`.
Work:
1. Save RBI and credit-bureau reports in `data/research/reports/`. Record each extracted figure with publisher, title, date, period, page and file path.
2. Pick 5 to 8 lenders. Save dated screenshots of product pages in `competitor_evidence/`. Record loan range, rate, fees, tenure, eligibility, and whether the rate is advertised "starting" or actual.
3. Collect public app reviews in `customer_feedback/`. Tag themes (hidden charges, slow payout, collections behaviour, support). Record counts.
4. Do not invent competitor approval or default rates. Mark as unavailable.
Output: `excel/market_research.xlsx`, then imported to DuckDB.
Replace the resume placeholders "~6 lenders" and "~500 reviews" with the real counts.

## Step 13: Dashboard (`dashboard/app.py`)
Pages: Business Overview, Customer Intelligence, Portfolio and Repayment Health, Credit Risk, Growth and Underwriting Simulator, Market Intelligence and Evidence.
Rules: same metric definitions on every page, show sample sizes, label observed vs predicted vs simulated, include a methodology and limitations page, exportable tables.

## Step 14: Reconciliation, documentation, delivery
1. Reproduce key SQL results independently in Python (and a few in Excel with SUMIFS/INDEX-MATCH). Record matches in `excel/data_reconciliation.xlsx`.
2. Check dashboard numbers equal database numbers.
3. Claim register: each headline claim linked to its query, file or source.
4. Assumption register and model registry.
5. Executive memo, README with run order, GitHub repo (exclude the large raw CSVs and the .duckdb file with a `.gitignore`; Home Credit data should not be redistributed).
6. Update resume bullets with real numbers.

## Resume placeholders to replace with real results
- "~58M records, 8 files": confirmed (58.5M).
- "~30 data-quality rules": actual count after Step 2.
- "~200 borrower features": actual count after Step 4.
- Model AUC: after Step 8 (do not state numbers before they exist).
- "approve lowest-risk ~80%, ~8% to ~5%": after Step 11.
- "~6 lenders, ~500 reviews": after Step 12.

## How to run (will grow as steps are built)
```
python python/ingestion.py              # Step 1 (use LENDING_DB=<scratch path> if the project folder blocks deletes)
python python/data_quality.py           # Step 2
```
