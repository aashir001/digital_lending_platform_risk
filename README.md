# Digital Lending Growth & Risk Intelligence Platform

An end-to-end analytics and credit-risk project for a hypothetical Series A Indian digital lender (unsecured personal loans).
It answers one question: **where should the approval cut-off sit so that tighter lending does not hurt the company?**

## Read this first (what is real and what is not)
- **Borrower data is a proxy.** The Home Credit Default Risk dataset (8 Kaggle CSVs, about 58.5M rows) is not Indian and not the startup's own data. It is not included in this repository.
- **The label is early payment difficulty** (`TARGET`), not full default. It is called "struggle" in the project, never PD or ECL.
- **Every borrower in the data was already approved**, so the policy simulator is a retrospective illustration, not a causal estimate.
- **Earn and loss assumptions come from public documents.** Revenue per loan comes from lender pricing pages, funding cost and credit cost from rating-agency reports. They are extracted by rule-based Python (regular expressions), with no language model and no machine-learning model.
  The loss on a struggling loan is not published anywhere, so it is a **labelled modelling choice** (credit cost divided by the struggle rate). Earn is after funding cost and before running costs. See `docs/assumption_trace.csv` for the fact behind every number.
- Profit figures are **scenario-based** (Optimistic, Base, Stress). Quote them with the scenario named.

## What is in it
| Folder | Contents |
|---|---|
| `python/` | Warehouse build, data-quality checks, features, split, models, SHAP, scenario loss, policy simulator, assumptions builder, memo builder |
| `market/` | Source list, fetch pipeline, rule-based fact extractor, DuckDB loader, review scraper, lender scorecard |
| `dashboard/app.py` | Streamlit explorer (8 pages, read-only) |
| `docs/` | Roadmap, build log, all result CSVs, `executive_memo.md` |
| `models/` | Saved logistic regression and LightGBM bundles and scores |
| `excel/` | 10,000-borrower sample workbooks for the raw, clean and analytical layers (not in the repository because of size; regenerate with `python/export_excel.py`) |

## Pipeline in one picture
raw CSVs -> DuckDB `raw` -> `clean` (checked, split payments added up) -> `analytical` (about 255 borrower features, one row per borrower) -> 70/15/15 split ->
logistic regression and LightGBM -> risk score per borrower.
Public documents -> `market/fetch_sources.py` -> `market/extract_facts.py` -> `market.extracted_facts` -> `python/build_assumptions.py` -> earn % and loss % per scenario ->
`scenario_loss.py` and `policy_simulator.py` -> best cut-off per scenario -> `build_memo.py` and the dashboard.

## Run it
1. `pip install -r requirements.txt`
2. Put the Home Credit CSVs in `data/raw/home_credit/` (from Kaggle, "Home Credit Default Risk").
3. `python run_all.py --full` rebuilds everything (long: the models take several minutes). If `database/lending.duckdb` already exists, `python run_all.py` re-runs everything from the market evidence onward.
4. Close the DuckDB UI before running (some steps write to the database). Use `--no-dashboard` to skip opening the dashboard, `--fetch` to re-download sources, `--from=N` to resume.

## Method notes
- Cut-offs are chosen on validation borrowers and reported on test borrowers.
- LightGBM must beat logistic regression on validation AUC by more than 0.005 to be chosen (rule fixed before looking at test).
- Known limitation: about 90,000 loan-instalment pairs appear under two schedule versions, so some instalments are counted twice in a few borrower features (about 0.7% extra rows). Not yet measured by rebuilding without them.
