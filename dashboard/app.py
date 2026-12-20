"""
Digital Lending Explorer: a no-code view of the whole project.
Pages: Overview, Tables (every warehouse table), Features (plain-English catalogue with IV, AUC, SHAP and default-rate bands),
       Model results (AUC, Gini, KS, ROC, risk groups, fairness by age), Scenarios (earn and loss assumptions priced on real test
       outcomes), Policy simulator (cut-off sweep and best policy per scenario), Market evidence (assumption sources, lender scorecard, RBI context), Inputs and method.
Reads (read-only): database/lending.duckdb, docs/*.csv, models/*, data/raw/home_credit/HomeCredit_columns_description.csv.
Run from the project folder:  streamlit run dashboard/app.py
"""
import re
from pathlib import Path
import altair as alt
import duckdb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DOCS, MODELS = ROOT / "docs", ROOT / "models"
DB_PATH = ROOT / "database" / "lending.duckdb"
DICT_PATH = ROOT / "data" / "raw" / "home_credit" / "HomeCredit_columns_description.csv"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"      # categorical slot 1, slot 2, reference lines
MODEL_NAMES = {"lgbm": "LightGBM", "logreg": "Logistic regression"}

st.set_page_config(page_title="Digital Lending Explorer", layout="wide")

# ---------------- helpers ----------------
def show_df(df, **kw):
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)

def show_chart(chart):
    chart = chart.configure_axis(gridColor="#e6e6e6", domain=False, tickColor="#e6e6e6").configure_view(stroke=None)
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)

@st.cache_data(show_spinner=False)
def load_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None

def docs(name):
    return load_csv(str(DOCS / name))

def need(df, name, script):
    if df is None:
        st.info(f"`docs/{name}` is not there yet. Run `{script}` from the project folder, then refresh this page.")
        return False
    return True

@st.cache_resource
def db():
    return duckdb.connect(str(DB_PATH), read_only=True)

def q(sql):
    return db().cursor().execute(sql).df()

def pct(x, d=2):
    return f"{100 * x:.{d}f}%"

# ---------------- plain-English descriptions ----------------
WINDOW_TEXT = {"all": "all history before the application", "12m": "last 12 months before the application",
               "6m": "last 6 months before the application", "3m": "last 3 months before the application"}
SOURCE_TEXT = {"inst": "Instalment repayments", "prev": "Past Home Credit applications", "bureau": "Outside-lender loans (credit bureau)",
               "bbal": "Monthly status of outside loans", "pos": "Past POS and cash loans (monthly)", "cc": "Past credit cards (monthly)",
               "app": "Current application (ratios we computed)", "orig": "Current application (original field)", "flag": "Flag we added"}
STEMS = {
    "app_ext_source_mean": "Average of the external credit scores that exist for the borrower (EXT_SOURCE_1, 2, 3). Higher means a better external score.",
    "app_ext_source_min": "The lowest of the three external credit scores.",
    "app_ext_source_n_missing": "How many of the 3 external credit scores are blank (0 to 3).",
    "app_age_years": "Borrower's age in years on the application day.",
    "app_employed_to_age": "Share of the borrower's life spent employed (days employed divided by days of age). Blank if employment length is unknown.",
    "app_goods_credit_ratio": "Price of the goods the loan buys divided by the loan amount.",
    "app_implied_term": "Loan amount divided by the instalment (annuity): roughly the number of instalments.",
    "app_annuity_income_ratio": "Instalment (annuity) divided by income: how heavy the repayment is.",
    "app_credit_income_ratio": "Loan amount divided by income.",
    "app_income_per_member": "Income divided by the number of family members.",
    "app_n_documents": "Number of supporting documents the borrower provided (out of 20 document flags).",
    "inst_n": "Number of scheduled instalments on past Home Credit loans.",
    "inst_n_late": "Instalments paid late: some money arrived, but less than the full amount by the due day.",
    "inst_n_short": "Instalments where the full amount was never paid, even counting late payments.",
    "inst_n_unpaid": "Instalments with no payment recorded at all.",
    "inst_pct_late": "Share of instalments that were late.",
    "inst_avg_days_late": "Average number of days late (last payment day minus due day, never below 0).",
    "inst_max_days_late": "Longest delay, in days, on any instalment.",
    "inst_paid_ratio": "Money actually paid divided by money scheduled.",
    "inst_amt_late": "Total amount not in by the due day on late instalments (amount units).",
    "prev_n": "Number of past applications to Home Credit.",
    "prev_n_approved": "Past applications that were approved.",
    "prev_n_refused": "Past applications that were refused.",
    "prev_n_canceled": "Past applications that were canceled.",
    "prev_pct_refused": "Share of past applications that were refused.",
    "prev_avg_credit_approved": "Average loan amount of the approved past applications.",
    "prev_max_credit_approved": "Largest loan amount among the approved past applications.",
    "prev_days_since_last_application": "Days since the most recent past application.",
    "prev_days_since_last_refusal": "Days since the most recent refusal. Blank if never refused.",
    "prev_n_cash_loans": "Number of past applications for cash loans.",
    "prev_n_consumer_loans": "Number of past applications for consumer loans.",
    "prev_n_revolving_loans": "Number of past applications for revolving loans.",
    "bureau_n": "Loans from other lenders reported to the credit bureau (by the day the outside loan was taken).",
    "bureau_n_active": "Of those outside loans, how many are still active.",
    "bureau_n_overdue": "Of those outside loans, how many have an amount overdue right now.",
    "bureau_sum_credit": "Total sanctioned amount across those outside loans.",
    "bureau_sum_debt_active": "Total debt still owed on the active outside loans.",
    "bureau_debt_ratio_active": "Debt still owed divided by the sanctioned amount, on active outside loans. Close to 1 means little repaid yet.",
    "bureau_n_bad_debt": "Outside loans the bureau labels 'Bad debt'.",
    "bureau_n_sold": "Outside loans the bureau labels 'Sold' (sold on to another party).",
    "bureau_max_overdue_amt": "Largest overdue amount ever recorded on any outside loan.",
    "bureau_n_prolonged": "Outside loans that were extended at least once.",
    "bureau_days_since_last_loan": "Days since the borrower took their most recent outside loan.",
    "bureau_n_credit_types": "Number of different types of outside credit the borrower has had (card, car loan, and so on).",
    "bbal_n_months": "Monthly status records on outside loans (one per loan per month).",
    "bbal_n_late": "Loan-months where an outside loan was at least 1 day late.",
    "bbal_n_severe": "Loan-months where an outside loan was more than 60 days late.",
    "bbal_pct_late": "Share of open, known loan-months that were late.",
    "bbal_worst_status": "Worst monthly status: 0 on time, 1 up to 30 days late, ... 5 is 120+ days late or written off.",
    "bbal_n_loans": "Number of outside loans that have monthly history.",
    "bbal_n_loans_ever_late": "Number of those outside loans that were late in at least one month.",
    "bbal_months_since_last_late": "Months since the last late month on an outside loan. Blank if never late.",
    "pos_n_months": "Monthly snapshots of past POS and cash loans.",
    "pos_n_dpd": "Loan-months with at least 1 day past due.",
    "pos_n_dpd_def": "Loan-months past due after ignoring small overdue amounts (a tolerance set by the data owner).",
    "pos_pct_dpd": "Share of loan-months that were past due.",
    "pos_max_dpd": "Worst days-past-due in any month.",
    "pos_n_loans": "Number of past POS and cash loans.",
    "pos_n_loans_ever_dpd": "Number of those loans that were ever past due.",
    "pos_n_loans_completed": "Number of those loans that were completed.",
    "pos_months_since_last_dpd": "Months since the last past-due month. Blank if never past due.",
    "cc_n_months": "Monthly snapshots of past Home Credit credit cards.",
    "cc_n_dpd": "Card-months with at least 1 day past due.",
    "cc_n_min_missed": "Card-months where the payment was less than the minimum due.",
    "cc_n_over_limit": "Card-months where the balance was above the card limit.",
    "cc_avg_util": "Average utilisation: balance divided by card limit. 1.0 means the whole limit is used.",
    "cc_max_util": "Highest monthly utilisation. Above 1.0 means over the limit.",
    "cc_n_cards": "Number of past Home Credit credit cards.",
    "cc_max_dpd": "Worst days-past-due on any card in any month.",
    "cc_months_since_last_dpd": "Months since the last past-due card month. Blank if never past due.",
    "cc_atm_share": "Share of card spending that was taken out as ATM cash.",
}
FLAGS = {
    "has_bureau": ("1 if the borrower has any outside-lender loan record, else 0.", "Flag we added"),
    "has_bureau_balance": ("1 if the borrower has any monthly status history on outside loans, else 0.", "Flag we added"),
    "has_previous_application": ("1 if the borrower has any past Home Credit application, else 0.", "Flag we added"),
    "has_installments": ("1 if the borrower has any past instalment history, else 0.", "Flag we added"),
    "has_pos_cash": ("1 if the borrower has any past POS or cash loan history, else 0.", "Flag we added"),
    "has_credit_card": ("1 if the borrower has any past Home Credit credit card history, else 0.", "Flag we added"),
    "days_employed_unknown": ("1 where the employment length was a placeholder or missing in the raw data (we turned it blank and flagged it).", "Flag we added"),
}
PREFIX_SOURCE = {"inst": "inst", "prev": "prev", "bureau": "bureau", "bbal": "bbal", "pos": "pos", "cc": "cc", "app": "app"}

@st.cache_data(show_spinner=False)
def original_descriptions():
    if not DICT_PATH.exists():
        return {}
    d = pd.read_csv(DICT_PATH, encoding="latin-1")
    d = d[d["Table"].astype(str).str.startswith("application_")]
    return {str(r).strip(): str(t).strip() for r, t in zip(d["Row"], d["Description"])}

def describe_feature(name):
    """Return (plain-English meaning, source label, window label)."""
    if name in FLAGS:
        return FLAGS[name][0], SOURCE_TEXT["flag"], "-"
    m = re.match(r"^(inst|prev|bureau|bbal|pos|cc|app)_(.+?)(?:_(all|12m|6m|3m))?$", name)
    if m:
        stem = f"{m.group(1)}_{m.group(2)}"
        if stem in STEMS:
            win = WINDOW_TEXT[m.group(3)] if m.group(3) else ("-" if m.group(1) == "app" else "whole history")
            return STEMS[stem], SOURCE_TEXT[PREFIX_SOURCE[m.group(1)]], win
    od = original_descriptions()
    if name in od:
        return od[name], SOURCE_TEXT["orig"], "-"
    return "No description written for this feature yet.", "Unknown", "-"

@st.cache_data(show_spinner=False)
def feature_table():
    mf = docs("model_features.csv")
    if mf is None:
        return None
    t = mf[["feature", "type"]].copy()
    desc = [describe_feature(f) for f in t["feature"]]
    t["what_it_measures"] = [d[0] for d in desc]
    t["source"] = [d[1] for d in desc]
    t["window"] = [d[2] for d in desc]
    rk = docs("feature_ranking.csv")
    if rk is not None:
        rk = rk.rename(columns={"rank": "iv_rank"})[["feature", "null_pct", "iv", "iv_class", "auc", "iv_rank"]]
        rk["standalone_auc"] = np.where(rk["auc"].notna(), np.maximum(rk["auc"], 1 - rk["auc"]), np.nan)
        t = t.merge(rk.drop(columns="auc"), on="feature", how="left")
    sh = docs("shap_global.csv")
    if sh is not None:
        t = t.merge(sh.rename(columns={"rank": "shap_rank", "share": "shap_share"})[["feature", "shap_rank", "shap_share", "direction"]], on="feature", how="left")
    return t

# ---------------- table notes ----------------
TABLE_NOTES = {
    "application_train": "One row per current loan application, with the outcome (TARGET). Kaggle's training file.",
    "application_test": "Applications without an outcome (Kaggle's hold-out file). Kept for completeness, never used for modelling.",
    "application_current": "Train and test applications together, cleaned. The column source_split says which file a row came from.",
    "bureau": "Loans from other lenders, as reported by the credit bureau: one row per outside loan.",
    "bureau_balance": "Monthly status of each outside loan: one row per loan per month. It has no borrower ID, so it reaches the borrower through bureau.",
    "previous_application": "Past applications to Home Credit: one row per past application (SK_ID_PREV).",
    "installments_payments": "Repayment history of past Home Credit loans: one row per instalment, with the amount due and the amount paid.",
    "pos_cash_balance": "Monthly snapshots of past POS and cash loans, including days past due.",
    "credit_card_balance": "Monthly snapshots of past Home Credit credit cards: balance, limit, payments, days past due.",
    "feat_installments": "One row per borrower: instalment behaviour (late, short, unpaid, money paid) over 4 time windows.",
    "feat_previous_application": "One row per borrower: past Home Credit applications (approved, refused, canceled, loan sizes) over 4 time windows.",
    "feat_bureau": "One row per borrower: loans from other lenders (count, active, overdue, debt) over 4 time windows.",
    "feat_bureau_balance": "One row per borrower: monthly late-payment history of outside loans over 4 month windows.",
    "feat_pos_cash": "One row per borrower: days past due on past POS and cash loans over 4 month windows.",
    "feat_credit_card": "One row per borrower: credit card balances, limit use and missed minimum payments over 4 month windows.",
    "feat_application": "One row per application: ratios and cleaned fields from the current application (affordability, age, external scores).",
    "application_analytics": "The master modelling table: one row per labelled borrower with the application fields, ratios, all history features, has_ flags and TARGET.",
    "split_assignment": "Which part each labelled borrower belongs to: train 70%, validation 15% or test 15%, cut within defaulters and non-defaulters separately.",
}
LAYER_NOTES = {"raw": "Raw layer: untouched copy of the Kaggle file.", "clean": "Clean layer: problems fixed or flagged, nothing silently dropped.",
               "analytical": "Analytical layer: features, master table and split, built from the clean layer."}

@st.cache_data(show_spinner=False)
def table_inventory():
    t = q("SELECT schema_name AS layer, table_name AS table_name, column_count AS columns FROM duckdb_tables() ORDER BY 1, 2")
    t["rows"] = [int(q(f'SELECT COUNT(*) AS n FROM "{a}"."{b}"')["n"].iloc[0]) for a, b in zip(t["layer"], t["table_name"])]
    order = {"raw": 0, "clean": 1, "analytical": 2}
    return t.sort_values(by=["layer", "table_name"], key=lambda s: s.map(order) if s.name == "layer" else s).reset_index(drop=True)

# ---------------- pages ----------------
def page_overview():
    st.title("Digital Lending Growth and Risk Intelligence Platform")
    st.caption("A credit-risk analytics project for a hypothetical Series A digital lender. Home Credit's public data is a real-data proxy: it is not Indian data and not the lender's own data.")
    res = docs("model_results.csv")
    scores = load_csv(str(MODELS / "model_scores.csv"))
    if res is not None and scores is not None:
        final = scores["final_model"].iloc[0]
        r = res[(res["model"] == final) & (res["split"] == "test")].iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final model", MODEL_NAMES.get(final, final))
        c2.metric("Test AUC", f"{r['auc']:.3f}", help="Chance a random borrower who struggled gets a higher risk score than a random one who did not. 0.5 is a coin flip.")
        c3.metric("Test Gini", f"{r['gini']:.3f}", help="2 x AUC - 1: AUC rescaled so a coin flip is 0.")
        c4.metric("Test KS", f"{r['ks']:.3f}", help="Largest gap between the share of strugglers flagged and the share of good borrowers flagged, at the best cut-off.")
    st.subheader("How the project flows")
    st.markdown(
        "1. **Raw layer** - the 8 Kaggle files, untouched.\n"
        "2. **Clean layer** - placeholders and impossible values fixed or flagged, with checks.\n"
        "3. **Features** - history tables collapsed to one row per borrower over 4 time windows.\n"
        "4. **Master table and leakage audit** - one modelling table, then 255 approved features.\n"
        "5. **Split** - 70/15/15 into train, validation and test, each with the same 8.07% rate.\n"
        "6. **Analysis, models, explanation** - bands and IV, logistic regression and LightGBM, SHAP and fairness by age.\n"
        "7. **Scenarios and policy simulator** - labelled earn and loss assumptions turn risk scores into money, then a cut-off sweep finds the best policy per scenario.")
    st.subheader("What the target means")
    st.markdown("`TARGET = 1` means the borrower had a late payment of more than a set number of days on at least one of the first few instalments of the loan "
                "(Home Credit's definition). It is **early payment difficulty**, not a full default, so the scores are risk scores, not probabilities of default.")
    inv = table_inventory()
    st.caption(f"The warehouse holds {len(inv)} tables across 3 layers. Open the Tables page to see each one.")

def page_tables():
    st.title("Tables")
    inv = table_inventory()
    layer = st.radio("Layer", ["raw", "clean", "analytical"], horizontal=True, index=2)
    st.caption(LAYER_NOTES[layer])
    sub = inv[inv["layer"] == layer].copy()
    sub["what it is"] = sub["table_name"].map(TABLE_NOTES).fillna("")
    show_df(sub[["table_name", "rows", "columns", "what it is"]], column_config={"rows": st.column_config.NumberColumn(format="%d")})
    name = st.selectbox("Open a table", sub["table_name"].tolist(), index=sub["table_name"].tolist().index("application_analytics") if "application_analytics" in sub["table_name"].tolist() else 0)
    row = sub[sub["table_name"] == name].iloc[0]
    st.markdown(f"**{layer}.{name}** - {int(row['rows']):,} rows, {int(row['columns'])} columns. {TABLE_NOTES.get(name, '')}")
    cols = q(f"SELECT ordinal_position AS position, column_name, data_type FROM information_schema.columns WHERE table_schema = '{layer}' AND table_name = '{name}' ORDER BY ordinal_position")
    left, right = st.columns([1, 3])
    with left:
        st.caption("Columns")
        show_df(cols, height=420)
    with right:
        st.caption("First 20 rows")
        show_df(q(f'SELECT * FROM "{layer}"."{name}" LIMIT 20'), height=420)

def page_features():
    st.title("Features")
    t = feature_table()
    if t is None:
        st.info("`docs/model_features.csv` is missing. Run `python python/leakage_checks.py` first.")
        return
    st.caption("The 255 features the model uses, in plain English. IV and standalone AUC come from the statistical analysis (train rows only); "
               "SHAP importance comes from the trained LightGBM model (test rows).")
    if "iv" not in t.columns:
        st.info("Run `python python/statistical_analysis.py` to add IV and AUC columns.")
    if "shap_rank" not in t.columns:
        st.info("Run `python python/explain_model.py` to add SHAP columns.")
    c1, c2, c3, c4 = st.columns([2, 2, 2, 2])
    text = c1.text_input("Search name or meaning")
    src = c2.multiselect("Source", sorted(t["source"].unique()))
    win = c3.multiselect("Time window", [w for w in ["all history before the application", "last 12 months before the application", "last 6 months before the application", "last 3 months before the application", "whole history", "-"] if w in set(t["window"])])
    ivc = c4.multiselect("IV class", [c for c in ["useless", "weak", "medium", "strong", "very strong (check for leakage)"] if "iv_class" in t.columns and c in set(t["iv_class"].dropna())])
    f = t.copy()
    if text:
        f = f[f["feature"].str.contains(text, case=False, regex=False) | f["what_it_measures"].str.contains(text, case=False, regex=False)]
    if src:
        f = f[f["source"].isin(src)]
    if win:
        f = f[f["window"].isin(win)]
    if ivc:
        f = f[f["iv_class"].isin(ivc)]
    sort_col = "iv" if "iv" in f.columns else "feature"
    f = f.sort_values(sort_col, ascending=(sort_col == "feature")).reset_index(drop=True)
    st.caption(f"{len(f)} of {len(t)} features shown. Standalone AUC: 0.5 means no signal on its own, higher is stronger (either direction).")
    show_cols = [c for c in ["feature", "what_it_measures", "source", "window", "type", "null_pct", "iv", "iv_class", "standalone_auc", "shap_rank", "shap_share", "direction"] if c in f.columns]
    show_df(f[show_cols], height=380, column_config={
        "what_it_measures": st.column_config.TextColumn("What it measures", width="large"),
        "null_pct": st.column_config.NumberColumn("Blank %", format="%.1f"),
        "iv": st.column_config.NumberColumn("IV", format="%.3f", help="Information Value: how differently the default rate varies across the feature's bands."),
        "iv_class": st.column_config.TextColumn("IV class"),
        "standalone_auc": st.column_config.NumberColumn("Standalone AUC", format="%.3f"),
        "shap_rank": st.column_config.NumberColumn("SHAP rank", format="%d", help="Rank among 255 features by average push on the LightGBM score."),
        "shap_share": st.column_config.NumberColumn("SHAP share", format="%.3f"),
        "direction": st.column_config.TextColumn("Direction in the model")})
    if len(f) == 0:
        return
    st.subheader("One feature in detail")
    pick = st.selectbox("Feature", f["feature"].tolist())
    r = t[t["feature"] == pick].iloc[0]
    st.markdown(f"**{pick}** - {r['what_it_measures']}")
    st.caption(f"Source: {r['source']}   |   Window: {r['window']}   |   Type: {r['type']}")
    m = st.columns(4)
    if "iv" in r.index and pd.notna(r["iv"]):
        m[0].metric("IV", f"{r['iv']:.3f}", help=str(r["iv_class"]))
        m[1].metric("Blank", f"{r['null_pct']:.1f}%")
        if pd.notna(r["standalone_auc"]):
            m[2].metric("Standalone AUC", f"{r['standalone_auc']:.3f}")
    if "shap_rank" in r.index and pd.notna(r["shap_rank"]):
        m[3].metric("SHAP rank", f"{int(r['shap_rank'])} of {len(t)}", help=str(r["direction"]))
    bands = docs("default_rate_by_band.csv")
    if bands is None:
        st.info("Run `python python/statistical_analysis.py` to see the default rate by band.")
        return
    b = bands[bands["feature"] == pick].reset_index(drop=True)
    if len(b) == 0:
        return
    overall = b["defaults"].sum() / b["n"].sum()
    b["band"] = b["band"].astype(str)
    b["order"] = range(len(b))
    st.markdown("**Share of borrowers who struggled to pay, by band** (each numeric band holds about 10% of train borrowers)")
    st.caption(f"The dashed line is the overall rate across all train borrowers: {pct(overall)}.")
    bars = alt.Chart(b).mark_bar(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("band:N", sort=alt.SortField("order"), title=None, axis=alt.Axis(labelAngle=-35, labelLimit=140)),
        y=alt.Y("default_rate:Q", axis=alt.Axis(format=".0%", title="Struggled to pay")),
        tooltip=[alt.Tooltip("band:N", title="Band"), alt.Tooltip("n:Q", title="Borrowers", format=","),
                 alt.Tooltip("default_rate:Q", title="Struggled to pay", format=".2%"), alt.Tooltip("lift:Q", title="Lift vs overall", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"y": [overall]})).mark_rule(color=GRAY, strokeDash=[4, 3]).encode(y="y:Q")
    show_chart(bars + rule)
    with st.expander("Band table"):
        show_df(b[["band", "n", "defaults", "default_rate", "lift", "ci_low", "ci_high"]],
                column_config={"default_rate": st.column_config.NumberColumn("Default rate", format="%.4f"), "lift": st.column_config.NumberColumn(format="%.2f"),
                               "ci_low": st.column_config.NumberColumn("95% low", format="%.4f"), "ci_high": st.column_config.NumberColumn("95% high", format="%.4f")})
    if "iv_class" in t.columns:
        st.subheader("How many features are useful on their own?")
        order = ["useless", "weak", "medium", "strong", "very strong (check for leakage)"]
        cnt = t["iv_class"].value_counts().reindex(order).dropna().reset_index()
        cnt.columns = ["IV class", "features"]
        show_chart(alt.Chart(cnt).mark_bar(color=BLUE, cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("IV class:N", sort=order, title=None, axis=alt.Axis(labelAngle=0, labelLimit=160)), y=alt.Y("features:Q", title="Features"),
            tooltip=["IV class", "features"]))

def roc_points(y, s, n=300):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    idx = np.unique(np.linspace(0, len(fpr) - 1, n).astype(int))
    return fpr[idx], tpr[idx], float((tpr - fpr).max()), float(fpr[np.argmax(tpr - fpr)]), float(tpr[np.argmax(tpr - fpr)])

def page_model():
    st.title("Model results")
    res, dec = docs("model_results.csv"), docs("score_deciles_test.csv")
    scores = load_csv(str(MODELS / "model_scores.csv"))
    if not need(res, "model_results.csv", "python python/train_model.py"):
        return
    st.subheader("Scoreboard")
    st.caption("AUC: chance a random borrower who struggled outranks a random one who did not (0.5 coin flip, 1 perfect). Gini = 2 x AUC - 1. KS: largest gap between strugglers flagged and good borrowers flagged. "
               "Validation picked the model and its settings; test was scored once at the end.")
    r = res.copy()
    r["model"] = r["model"].map(MODEL_NAMES).fillna(r["model"])
    show_df(r[["model", "split", "n", "defaults", "auc", "gini", "ks"]], column_config={
        "n": st.column_config.NumberColumn("Borrowers", format="%d"), "defaults": st.column_config.NumberColumn("Strugglers", format="%d"),
        "auc": st.column_config.NumberColumn("AUC", format="%.3f"), "gini": st.column_config.NumberColumn("Gini", format="%.3f"), "ks": st.column_config.NumberColumn("KS", format="%.3f")})
    if scores is not None:
        st.subheader("ROC curve, test borrowers")
        st.caption("Each point on a curve is one cut-off. The dashed diagonal is a coin flip. The vertical line is the biggest gap above the diagonal: KS.")
        te = scores[scores["split"] == "test"]
        y = te["TARGET"].to_numpy().astype(int)
        parts, ks_info = [], None
        for col, name in [("score_lgbm", "LightGBM"), ("score_logreg", "Logistic regression")]:
            fpr, tpr, ks, kx, ky = roc_points(y, te[col].to_numpy())
            parts.append(pd.DataFrame({"fpr": fpr, "tpr": tpr, "model": name}))
            if name == "LightGBM":
                ks_info = (ks, kx, ky)
        roc = pd.concat(parts)
        scale = alt.Scale(domain=["LightGBM", "Logistic regression"], range=[BLUE, ORANGE])
        lines = alt.Chart(roc).mark_line(strokeWidth=2).encode(
            x=alt.X("fpr:Q", title="Good borrowers wrongly flagged", axis=alt.Axis(format=".0%")), y=alt.Y("tpr:Q", title="Strugglers caught", axis=alt.Axis(format=".0%")),
            color=alt.Color("model:N", scale=scale, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("model:N"), alt.Tooltip("fpr:Q", title="Wrongly flagged", format=".1%"), alt.Tooltip("tpr:Q", title="Caught", format=".1%")])
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(color=GRAY, strokeDash=[4, 3]).encode(x="x:Q", y="y:Q")
        ks, kx, ky = ks_info
        kseg = alt.Chart(pd.DataFrame({"x": [kx], "y": [kx], "y2": [ky]})).mark_rule(color="#666666", strokeDash=[2, 2]).encode(x="x:Q", y="y:Q", y2="y2:Q")
        ktxt = alt.Chart(pd.DataFrame({"x": [kx], "y": [(kx + ky) / 2], "t": [f"KS {ks:.3f}"]})).mark_text(align="left", dx=6, color="#666666").encode(x="x:Q", y="y:Q", text="t:N")
        show_chart((diag + lines + kseg + ktxt).properties(height=380))
    if need(dec, "score_deciles_test.csv", "python python/train_model.py"):
        st.subheader("Risk groups, test borrowers")
        st.caption("Borrowers sorted by model score and cut into 10 equal groups; group 10 has the highest scores. Bars are what actually happened, dots are what the model predicted on average. Close together means well calibrated.")
        d = dec.sort_values("decile").copy()
        d["group"] = d["decile"].astype(int)
        long = pd.concat([d.assign(series="Actually struggled", value=d["default_rate"]), d.assign(series="Model's average score", value=d["avg_score"])])
        sc = alt.Scale(domain=["Actually struggled", "Model's average score"], range=[BLUE, ORANGE])
        base = alt.Chart(long).encode(x=alt.X("group:O", title="Risk group (10 = highest scores)", axis=alt.Axis(labelAngle=0)),
                                      y=alt.Y("value:Q", title=None, axis=alt.Axis(format=".0%")),
                                      color=alt.Color("series:N", scale=sc, legend=alt.Legend(orient="bottom", title=None)),
                                      tooltip=[alt.Tooltip("group:O", title="Group"), alt.Tooltip("series:N", title=""), alt.Tooltip("value:Q", title="Rate", format=".2%")])
        bars = base.transform_filter(alt.datum.series == "Actually struggled").mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        dots = base.transform_filter(alt.datum.series == "Model's average score").mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=60, filled=True))
        show_chart((bars + dots).properties(height=320))
        top = d.sort_values("decile", ascending=False)
        t3 = top[top["decile"] >= 8]
        st.markdown(f"The riskiest 10% of borrowers account for **{pct(float(top.iloc[0]['cum_defaults_captured']), 0)}** of all strugglers, "
                    f"and the riskiest 30% for **{pct(float(t3.iloc[-1]['cum_defaults_captured']), 0)}**.")
        with st.expander("Risk group table"):
            show_df(top[["decile", "n", "defaults", "default_rate", "avg_score", "lift", "cum_borrowers_share", "cum_defaults_captured"]],
                    column_config={c: st.column_config.NumberColumn(format="%.4f") for c in ["default_rate", "avg_score", "cum_borrowers_share", "cum_defaults_captured"]})
    sh = docs("shap_global.csv")
    if sh is not None:
        st.subheader("What drives the LightGBM score")
        st.caption("Average push each feature gives to a borrower's score (SHAP, test rows). Hover for the direction.")
        s15 = sh.head(15).copy()
        show_chart(alt.Chart(s15).mark_bar(color=BLUE, cornerRadiusTopRight=3, cornerRadiusBottomRight=3).encode(
            y=alt.Y("feature:N", sort=alt.SortField("rank"), title=None, axis=alt.Axis(labelLimit=220)),
            x=alt.X("share:Q", title="Share of total push", axis=alt.Axis(format=".0%")),
            tooltip=[alt.Tooltip("feature:N"), alt.Tooltip("share:Q", format=".1%", title="Share"), alt.Tooltip("direction:N", title="Direction")]).properties(height=380))
    fa = docs("fairness_by_age.csv")
    if fa is not None:
        st.subheader("Fairness check by age group, test borrowers")
        st.caption("Reference policy: reject the riskiest 20% by score. Gender is not a model feature. This is a descriptive screen, not a legal fairness test.")
        long = pd.concat([fa.assign(series="Actually struggled", value=fa["default_rate"]), fa.assign(series="Model's average score", value=fa["avg_score"])])
        sc = alt.Scale(domain=["Actually struggled", "Model's average score"], range=[BLUE, ORANGE])
        show_chart(alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("age_group:N", sort=list(fa["age_group"]), title=None, axis=alt.Axis(labelAngle=0)), xOffset=alt.XOffset("series:N"),
            y=alt.Y("value:Q", title=None, axis=alt.Axis(format=".0%")), color=alt.Color("series:N", scale=sc, legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("age_group:N", title="Age group"), alt.Tooltip("series:N", title=""), alt.Tooltip("value:Q", title="Rate", format=".2%")]).properties(height=300))
        show_df(fa[["age_group", "borrowers", "default_rate", "avg_score", "reject_rate", "good_rejected_rate", "defaulters_caught_rate", "auc_within_group", "approval_ratio_vs_best_group"]],
                column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ["default_rate", "avg_score", "reject_rate", "good_rejected_rate", "defaulters_caught_rate", "auc_within_group", "approval_ratio_vs_best_group"]})
        low = fa[fa["approval_ratio_vs_best_group"] < 0.8]["age_group"].tolist()
        st.caption("Groups with an approval rate below 80% of the best group's (a screening rule of thumb only): " + (", ".join(low) if low else "none") +
                   ". A lower approval rate here mirrors a higher actual rate of payment difficulty in that group.")
    rc = docs("reason_codes_examples.csv")
    if rc is not None:
        st.subheader("Why one borrower got their score")
        ex = st.selectbox("Example borrower", list(rc["example"].unique()))
        sub = rc[rc["example"] == ex]
        st.caption(f"Borrower {int(sub['SK_ID_CURR'].iloc[0])}, model score {pct(float(sub['score'].iloc[0]), 1)}. Positive numbers push the score (the risk) up, negative push it down.")
        show_df(sub[["effect", "rank", "feature", "value", "shap"]], column_config={"shap": st.column_config.NumberColumn("Push (log-odds)", format="%+.3f")})

def page_inputs():
    st.title("Inputs and method")
    st.subheader("Target")
    st.markdown("`TARGET = 1`: late payment of more than a set number of days on at least one of the first few instalments (Home Credit's wording). Early payment difficulty, not a full default.")
    st.subheader("The split")
    sp = q("""SELECT s.split, COUNT(*) AS borrowers, SUM(a.TARGET) AS strugglers, AVG(a.TARGET) AS rate
              FROM analytical.split_assignment s JOIN analytical.application_analytics a USING (SK_ID_CURR) GROUP BY s.split""")
    sp["order"] = sp["split"].map({"train": 0, "validation": 1, "test": 2})
    sp = sp.sort_values("order").drop(columns="order")
    show_df(sp, column_config={"borrowers": st.column_config.NumberColumn(format="%d"), "strugglers": st.column_config.NumberColumn(format="%d"), "rate": st.column_config.NumberColumn("Rate", format="%.4f")})
    st.markdown("Borrowers are ordered by a fixed-seed hash (seed 42) **within** strugglers and non-strugglers separately, then cut at 70% and 85%, so every part has the same rate and the split is repeatable. "
                "Train fits the models, validation picks the model and its settings, test is scored once at the end.")
    st.subheader("Features")
    t = feature_table()
    if t is not None:
        by = t["source"].value_counts().reset_index()
        by.columns = ["source", "features"]
        st.markdown(f"**{len(t)}** approved features. Never used: borrower ID, the target, the train/test source flag and gender.")
        show_df(by)
    aud = docs("feature_audit.csv")
    if aud is not None:
        d = aud[aud["decision"] == "drop"].copy()
        d["why"] = np.where(d["reason"].astype(str).str.startswith("copy of"), "near-duplicate of a stronger feature",
                            np.where(d["reason"].astype(str).str.startswith("building"), "building or housing column (weak, mostly blank, location proxy)", "other"))
        st.markdown("**Candidate columns dropped by the leakage audit**")
        show_df(d["why"].value_counts().reset_index().rename(columns={"count": "columns"}))
        with st.expander("List every dropped column"):
            show_df(d[["feature", "why", "reason"]])
    st.subheader("Models and settings")
    st.markdown("- **Logistic regression** (baseline): extreme values clipped at the 0.5th and 99.5th percentile, blanks filled with the median plus a 'was blank' flag, numbers scaled, text split into yes/no columns. All learned from train rows only.\n"
                "- **LightGBM** (stronger): gradient-boosted trees on the raw features; adds trees until validation AUC has not improved for 50 rounds.\n"
                "- LightGBM is used only if it beats the baseline by more than 0.005 validation AUC.")
    try:
        import joblib
        lr, gb = joblib.load(MODELS / "logreg_bundle.joblib"), joblib.load(MODELS / "lgbm_bundle.joblib")
        st.markdown(f"Chosen on validation: logistic regression shrinkage C = **{lr['C']}**, LightGBM **{gb['num_leaves']} leaves** with **{gb['model'].best_iteration_} trees**.")
    except Exception:
        st.caption("Run `python python/train_model.py` to see the chosen settings.")


# ---------------- scenarios and policy simulator ----------------
AQUA = "#00b894"                                       # categorical slot 3
SCEN_COLORS = {"Optimistic": BLUE, "Base": ORANGE, "Stress": AQUA}

def scen_scale(names):
    return alt.Scale(domain=list(names), range=[SCEN_COLORS.get(n, GRAY) for n in names])

def zero_rule():
    return alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=GRAY, strokeDash=[4, 3]).encode(y="y:Q")

def page_scenarios():
    st.title("Scenarios: putting money on the outcomes")
    a, res, grp = docs("scenario_assumptions.csv"), docs("scenario_results.csv"), docs("scenario_by_risk_group.csv")
    if not all(need(df, n, "python python/scenario_loss.py") for df, n in [(a, "scenario_assumptions.csv"), (res, "scenario_results.csv"), (grp, "scenario_by_risk_group.csv")]):
        return
    if (DOCS / "assumption_trace.csv").exists():
        st.warning("The earn and loss percentages below are scenario assumptions built from facts extracted from public lender and rating-agency documents (see the Market evidence page). "
                   "Earn is after funding cost and before running costs; loss is a labelled modelling choice. Every profit number on this page and the next depends on them.")
    else:
        st.warning("The earn and loss percentages below are labelled placeholder assumptions. They are not from the Home Credit data and not yet from market evidence. "
                   "Every profit number on this page and the next depends on them.")
    st.markdown("The data says who struggled to pay but has no prices. Each scenario adds two numbers, both as a share of the loan amount: "
                "what a **repaid** loan earns, and what a **struggling** loan loses. A borrower who repaid gets `+earn x loan`; a borrower who struggled gets `-loss x loan`. "
                "The model score is not used for these profits. It is only used to sort borrowers into 10 equal risk groups.")
    st.subheader("Assumptions")
    show_df(pd.DataFrame({"Scenario": a["scenario"], "Repaid loan earns": 100 * a["revenue_pct"], "Struggling loan loses": 100 * a["loss_pct"],
                          "Break-even risk score": 100 * a["breakeven_score"] if "breakeven_score" in a else 100 * a["revenue_pct"] / (a["revenue_pct"] + a["loss_pct"]),
                          "Note": a["note"] if "note" in a else ""}),
            column_config={c: st.column_config.NumberColumn(format="%.1f%%") for c in ["Repaid loan earns", "Struggling loan loses", "Break-even risk score"]})
    st.caption("Break-even risk score = earn / (earn + loss). A borrower scored exactly there has zero expected profit; below it lending earns on average, above it lending loses on average.")
    st.subheader("If every test borrower had been approved")
    r = res.copy()
    show_df(pd.DataFrame({"Scenario": r["scenario"], "Revenue from repaid loans (M)": r["revenue_from_repaid_loans"] / 1e6,
                          "Losses on struggling loans (M)": r["losses_on_struggling_loans"] / 1e6, "Net profit (M)": r["net_profit"] / 1e6,
                          "Net profit, % of loan volume": 100 * r["net_profit_pct_of_volume"]}),
            column_config={"Revenue from repaid loans (M)": st.column_config.NumberColumn(format="%.1f"), "Losses on struggling loans (M)": st.column_config.NumberColumn(format="%.1f"),
                           "Net profit (M)": st.column_config.NumberColumn(format="%.1f"), "Net profit, % of loan volume": st.column_config.NumberColumn(format="%.1f%%")})
    st.caption(f"{int(grp.groupby('scenario')['borrowers'].sum().iloc[0]):,} test borrowers, amounts in amount units (millions). Most borrowers repay, so approving everyone is still profitable in every scenario.")
    st.subheader("Profit by risk group")
    st.caption("Test borrowers sorted by model score and cut into 10 equal groups; group 10 has the highest scores. Profit is shown as a share of each group's own loan volume. Below the dashed zero line a group loses money.")
    names = list(a["scenario"])
    g = grp.copy()
    lines = alt.Chart(g).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=55, filled=True)).encode(
        x=alt.X("risk_group:O", title="Risk group (10 = highest scores)", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("profit_pct_of_volume:Q", title="Profit as % of the group's loan volume", axis=alt.Axis(format=".0%")),
        color=alt.Color("scenario:N", scale=scen_scale(names), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("risk_group:O", title="Risk group"), alt.Tooltip("struggled_rate:Q", title="Actually struggled", format=".2%"),
                 alt.Tooltip("profit_pct_of_volume:Q", title="Profit % of volume", format=".1%")])
    show_chart((zero_rule() + lines).properties(height=340))
    for n in names:
        neg = sorted(int(x) for x in g[(g["scenario"] == n) & (g["profit_pct_of_volume"] < 0)]["risk_group"])
        st.markdown(f"- **{n}** loses money in risk group{'s' if len(neg) != 1 else ''}: **{', '.join(map(str, neg)) if neg else 'none'}**")
    with st.expander("Risk group table"):
        t = g[["scenario", "risk_group", "borrowers", "strugglers", "struggled_rate", "loan_volume", "profit", "profit_pct_of_volume"]].copy()
        show_df(t, column_config={"struggled_rate": st.column_config.NumberColumn(format="%.4f"), "profit_pct_of_volume": st.column_config.NumberColumn(format="%.4f"),
                                  "loan_volume": st.column_config.NumberColumn(format="%.0f"), "profit": st.column_config.NumberColumn(format="%.0f")})

def page_policy():
    st.title("Lending policy simulator")
    res, curve, a = docs("policy_results.csv"), docs("policy_curve_test.csv"), docs("scenario_assumptions.csv")
    if not all(need(df, n, s) for df, n, s in [(a, "scenario_assumptions.csv", "python python/scenario_loss.py"), (res, "policy_results.csv", "python python/policy_simulator.py"),
                                              (curve, "policy_curve_test.csv", "python python/policy_simulator.py")]):
        return
    st.warning("Retrospective only: every borrower here was already approved by Home Credit, so we see no rejected applicants (no reject inference). "
               "Profit uses the placeholder scenario assumptions. TARGET is early payment difficulty, not a full default.")
    st.markdown("A policy is a score cut-off: **reject everyone whose risk score is at or above it**. The simulator slides the cut-off from approving everyone to rejecting 80% "
                "(riskiest first), adds up the real profit of the approved borrowers at each step, and keeps the best. "
                "The cut-off is **chosen on validation borrowers and reported on test borrowers**, so the result is not flattered by the choice.")
    names = list(a["scenario"])
    best = res[res["policy"].str.startswith("Best")].copy()
    best["reject_share"] = 1 - best["approved_share"]
    st.subheader("Profit against how many riskiest borrowers are rejected")
    st.caption("Change in total profit compared with approving everyone, test borrowers. Dots mark the cut-off chosen on validation for each scenario. Higher loss assumptions push the best cut-off to the right.")
    long = pd.concat([pd.DataFrame({"reject_share": curve["reject_share"], "change": curve[f"profit_{n}"] / curve[f"profit_{n}"].iloc[0] - 1, "scenario": n}) for n in names])
    ln = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=alt.X("reject_share:Q", title="Share of borrowers rejected (riskiest first)", axis=alt.Axis(format=".0%")),
        y=alt.Y("change:Q", title="Profit vs approving everyone", axis=alt.Axis(format=".0%")),
        color=alt.Color("scenario:N", scale=scen_scale(names), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("reject_share:Q", title="Rejected", format=".0%"), alt.Tooltip("change:Q", title="Profit vs approve-all", format="+.1%")])
    pts = alt.Chart(best).mark_point(size=110, filled=True, stroke="#ffffff", strokeWidth=2).encode(
        x="reject_share:Q", y=alt.Y("profit_uplift_vs_approve_all:Q"), color=alt.Color("scenario:N", scale=scen_scale(names), legend=None),
        tooltip=[alt.Tooltip("scenario:N", title="Scenario"), alt.Tooltip("reject_share:Q", title="Rejected on test", format=".1%"), alt.Tooltip("profit_uplift_vs_approve_all:Q", title="Profit vs approve-all", format="+.1%")])
    show_chart((zero_rule() + ln + pts).properties(height=360))
    st.subheader("What rejecting more buys and costs")
    st.caption("Same cut-offs, test borrowers. The blue line is the benefit (share of all strugglers turned away). The orange line is the cost (share of good borrowers turned away with them).")
    tl = pd.concat([pd.DataFrame({"reject_share": curve["reject_share"], "value": curve["strugglers_avoided"], "series": "Strugglers avoided"}),
                    pd.DataFrame({"reject_share": curve["reject_share"], "value": curve["good_borrowers_lost"], "series": "Good borrowers lost"})])
    sc = alt.Scale(domain=["Strugglers avoided", "Good borrowers lost"], range=[BLUE, ORANGE])
    show_chart(alt.Chart(tl).mark_line(strokeWidth=2).encode(
        x=alt.X("reject_share:Q", title="Share of borrowers rejected (riskiest first)", axis=alt.Axis(format=".0%")),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(format=".0%")), color=alt.Color("series:N", scale=sc, legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("series:N", title=""), alt.Tooltip("reject_share:Q", title="Rejected", format=".0%"), alt.Tooltip("value:Q", title="Share", format=".1%")]).properties(height=300))
    r20 = curve[np.isclose(curve["reject_share"], 0.20)].iloc[0]
    base_rate = float(curve["approved_struggle_rate"].iloc[0])
    st.markdown(f"**Reference point:** rejecting the riskiest 20% leaves approved borrowers with a struggle rate of **{pct(float(r20['approved_struggle_rate']))}** "
                f"(against {pct(base_rate)} overall), avoids **{pct(float(r20['strugglers_avoided']), 0)}** of strugglers and turns away **{pct(float(r20['good_borrowers_lost']), 0)}** of good borrowers. "
                "That is a risk result, not the profit-best policy.")
    st.subheader("Policies compared")
    scen = st.radio("Scenario", names, horizontal=True)
    sub = res[res["scenario"] == scen].copy()
    b = sub[sub["policy"].str.startswith("Best")].iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best cut-off rejects", pct(1 - float(b["approved_share"]), 1), help="Share of test borrowers at or above the cut-off chosen on validation.")
    c2.metric("Reject if risk score at or above", pct(float(b["score_cutoff"]), 1))
    c3.metric("Profit vs approving everyone", f"{100 * float(b['profit_uplift_vs_approve_all']):+.1f}%")
    c4.metric("Struggle rate of approved", pct(float(b["approved_struggle_rate"]), 2))
    cut = sub["score_cutoff"].replace([np.inf, -np.inf], np.nan)
    tbl = pd.DataFrame({"Policy": sub["policy"], "Rejected": 100 * (1 - sub["approved_share"]), "Reject if score at or above": 100 * cut,
                        "Struggle rate of approved": 100 * sub["approved_struggle_rate"], "Strugglers avoided": 100 * sub["strugglers_avoided"],
                        "Good borrowers lost": 100 * sub["good_borrowers_lost"], "Net profit (M)": sub["net_profit"] / 1e6, "Profit vs approve-all": 100 * sub["profit_uplift_vs_approve_all"]})
    show_df(tbl, column_config={**{c: st.column_config.NumberColumn(format="%.1f%%") for c in ["Rejected", "Reject if score at or above", "Struggle rate of approved", "Strugglers avoided", "Good borrowers lost"]},
                                "Net profit (M)": st.column_config.NumberColumn(format="%.1f"), "Profit vs approve-all": st.column_config.NumberColumn(format="%+.1f%%")})
    with st.expander("What the four policies mean"):
        st.markdown("- **Approve everyone**: no cut-off. The baseline.\n"
                    "- **Best cut-off (chosen on validation)**: the cut-off with the highest total profit on validation borrowers, then applied to test borrowers.\n"
                    "- **KS reference cut-off**: the cut-off where strugglers caught minus good borrowers wrongly flagged is largest. It measures how well the model separates risk, not what is best for profit.\n"
                    "- **Break-even score rule**: no search. Reject if the score is above earn / (earn + loss). Each borrower below it earns more than they cost on average, so profit peaks where the line crosses it. "
                    "It lands close to the searched cut-off because the scores are well calibrated.")
    st.caption("Profit is loan-amount weighted: earn on the volume of approved loans that repaid, minus loss on the volume of approved loans that struggled. Amounts are in amount units.")

def page_market():
    st.title("Market evidence and where the assumptions come from")
    a = docs("scenario_assumptions.csv")
    trace = docs("assumption_trace.csv")
    if trace is None:
        st.info("`docs/assumption_trace.csv` is not there yet. Run `python run_all.py` (or `python python/build_assumptions.py`) from the project folder, then refresh this page.")
    else:
        st.subheader("1. The three scenarios and the facts behind them")
        st.markdown("Earn and loss are **computed from facts extracted from public documents** by rules written in Python (no AI model). "
                    "Earn = lender gross revenue minus funding cost, **before running costs** (those are not sourced). "
                    "Loss = a lender's reported credit cost divided by the struggle rate in the Home Credit data, capped at 100%: **a labelled modelling choice**, because nobody publishes the loss on a struggling loan.")
        try:
            sa = q("SELECT scenario, revenue_pct, loss_pct, gross_revenue_pct, funding_cost_pct, credit_cost_pct, struggle_rate, note FROM market.scenario_assumptions")
            order = {"Optimistic": 0, "Base": 1, "Stress": 2}
            sa = sa.sort_values("scenario", key=lambda s: s.map(order))
            show_df(pd.DataFrame({"Scenario": sa["scenario"], "Gross revenue (%)": sa["gross_revenue_pct"], "Funding cost (%)": sa["funding_cost_pct"],
                                  "Earn on a repaid loan (%)": 100 * sa["revenue_pct"], "Credit cost used (%)": sa["credit_cost_pct"],
                                  "Loss on a struggling loan (%)": 100 * sa["loss_pct"], "Basis": sa["note"]}),
                    column_config={c: st.column_config.NumberColumn(format="%.1f") for c in ["Gross revenue (%)", "Funding cost (%)", "Earn on a repaid loan (%)", "Credit cost used (%)", "Loss on a struggling loan (%)"]})
        except Exception:
            if a is not None:
                show_df(a)
        st.subheader("Trace any number back to its source")
        t = trace.copy()
        c1, c2 = st.columns(2)
        sc_pick = c1.selectbox("Scenario", list(t["scenario"].drop_duplicates()))
        pr_pick = c2.selectbox("Number", list(t[t["scenario"] == sc_pick]["parameter"]))
        row = t[(t["scenario"] == sc_pick) & (t["parameter"] == pr_pick)].iloc[0]
        st.markdown(f"**{pr_pick} = {row['value']}**. Rule: {row['rule']}.")
        ids = [i for i in str(row["fact_ids"]).split(";") if i and i != "nan"]
        if ids:
            lst = ",".join("'" + i.replace("'", "") + "'" for i in ids)
            try:
                ft = q(f"SELECT f.fact_id, f.lender, f.metric, f.value_low, f.value_high, f.period, f.snippet, l.url FROM market.extracted_facts f "
                       f"LEFT JOIN market.source_fetch_log l USING (source_id) WHERE f.fact_id IN ({lst}) ORDER BY f.lender, f.metric")
                show_df(ft, column_config={"url": st.column_config.LinkColumn("source page")})
            except Exception as e:
                st.warning(f"Could not read the fact table: {e}")
        else:
            st.caption("This number is a calculation on the numbers above it; it has no fact of its own.")
    st.subheader("2. Lender scorecard (growth side)")
    sc, gaps = docs("lender_scorecard.csv"), docs("service_gaps.csv")
    if need(sc, "lender_scorecard.csv", "python market/build_scorecard.py"):
        st.markdown("One row per lender: what it earns per loan, what it reports losing, and what reviewers complain about. "
                    "This informs **positioning**, not the approval cut-off.")
        t2 = sc[["lender", "reviews", "gross_revenue_low_pct", "gross_revenue_high_pct", "cost_of_borrowing_pct", "credit_cost_fy25_pct", "top_complaint", "top_complaint_share"]].copy()
        t2["top_complaint_share"] = 100 * t2["top_complaint_share"]
        show_df(t2.rename(columns={"gross_revenue_low_pct": "gross revenue low %", "gross_revenue_high_pct": "gross revenue high %", "cost_of_borrowing_pct": "cost of borrowing %",
                                   "credit_cost_fy25_pct": "credit cost FY25 %", "top_complaint_share": "top complaint share %"}))
        if gaps is not None:
            g = gaps[gaps["kind"] == "complaint"].copy()
            bars = alt.Chart(g).mark_bar(color=ORANGE, cornerRadiusEnd=3).encode(
                y=alt.Y("theme:N", sort="-x", title=None), x=alt.X("share_of_all_reviews:Q", title="Share of all 477 reviews", axis=alt.Axis(format=".0%")),
                tooltip=[alt.Tooltip("theme:N", title="Theme"), alt.Tooltip("share_of_all_reviews:Q", title="Share", format=".1%"),
                         alt.Tooltip("highest_lender:N", title="Highest at"), alt.Tooltip("highest_lender_share:Q", title="Their share", format=".0%")])
            show_chart(bars.properties(height=300))
        st.caption("Reviews were sampled equally from 1 to 5 stars, so these shares describe the sample, not all users, and the average rating is meaningless. "
                   "Themes come from keyword matching (rule-based), and one review can carry several themes. About 85 reviews per lender is a small sample.")
    st.subheader("3. RBI and market context (not used in any number)")
    try:
        show_df(q("SELECT theme, metric, value, unit, period, source_name, source_url FROM market.rbi_evidence"), column_config={"source_url": st.column_config.LinkColumn("source")})
        st.caption("Hand-collected background on why unsecured lending needs risk control. It feeds no assumption and is only context for the memo.")
    except Exception as e:
        st.info(f"market.rbi_evidence is not loaded yet ({e}).")
    st.subheader("4. Pipeline health")
    try:
        fl = q("SELECT change_since_last_run, COUNT(*) AS sources FROM market.source_fetch_log GROUP BY 1")
        ev = q("SELECT result, COUNT(*) AS labels FROM market.extraction_eval GROUP BY 1 ORDER BY 2 DESC")
        n = q("SELECT COUNT(*) AS n FROM market.extracted_facts")["n"].iloc[0]
        c1, c2 = st.columns(2)
        c1.markdown(f"**{int(fl['sources'].sum())} sources fetched; {int(n)} facts extracted.**")
        c1.dataframe(fl, hide_index=True)
        hit, miss = int(ev.loc[ev['result'] == 'hit', 'labels'].sum()), int(ev.loc[ev['result'] == 'miss', 'labels'].sum())
        c2.markdown(f"**Extractor vs my hand-labelled answers: {hit} hit, {miss} miss** (where a rule exists and the page is readable).")
        c2.dataframe(ev, hide_index=True)
    except Exception as e:
        st.info(f"Fetch and extraction tables are not loaded yet ({e}).")

PAGES = {"Overview": page_overview, "Tables": page_tables, "Features": page_features, "Model results": page_model, "Scenarios": page_scenarios,
         "Policy simulator": page_policy, "Market evidence": page_market, "Inputs and method": page_inputs}
st.sidebar.title("Explorer")
page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
if not DB_PATH.exists():
    st.error(f"Database not found at {DB_PATH}")
    st.stop()
missing = [n for n in ["model_features.csv", "feature_ranking.csv", "default_rate_by_band.csv", "model_results.csv", "score_deciles_test.csv", "shap_global.csv", "fairness_by_age.csv", "scenario_results.csv", "policy_results.csv"] if not (DOCS / n).exists()]
if missing:
    st.sidebar.caption("Not generated yet: " + ", ".join(missing))
PAGES[page]()
