"""
Step 11: explain the final LightGBM model and check how it behaves across age groups. Uses the TEST rows only.
  1. Global drivers: SHAP values show how much each feature pushed each borrower's score up or down.
     SHAP is computed by LightGBM's built-in TreeSHAP (predict(..., pred_contrib=True)), the exact tree version of SHAP.
     Units are log-odds: positive pushes the risk score up, negative pushes it down. Contributions + a base value add up to the score.
  2. Reason codes: for three example borrowers (riskiest, median, safest in the sample), the top reasons behind the score.
  3. Fairness by age group: reject the riskiest 20% by score, then compare groups on default rate, rejection rate,
     good borrowers wrongly rejected, defaulters caught, calibration and AUC. Gender is not a model feature.
     This is a descriptive screen, not a legal fairness test.
Reads the database, models/lgbm_bundle.joblib and models/model_scores.csv.
Writes docs/shap_global.csv, docs/reason_codes_examples.csv, docs/fairness_by_age.csv.
Run from the project folder:  python python/explain_model.py     (read-only, the DuckDB UI can stay open)
"""
import time
import warnings
from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore", message=".*input array is constant.*")   # a feature that never varies in the sample has no correlation
ROOT = Path(__file__).resolve().parents[1]
SEED = 42
SAMPLE_ROWS = 10_000                      # test rows used for SHAP (all test rows are used for fairness)
REJECT_SHARE = 0.20                       # reference policy: reject the riskiest 20% by score
AGE_BINS = [0, 30, 40, 50, 60, 200]
AGE_LABELS = ["under 30", "30-39", "40-49", "50-59", "60 and over"]
MIN_GROUP_ROWS = 500

con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
pd.set_option("display.width", 200)

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

# ---------------- load model, test rows and saved scores ----------------
t0 = time.time()
bundle = joblib.load(ROOT / "models" / "lgbm_bundle.joblib")
model, features, cat_cols, categories = bundle["model"], bundle["features"], bundle["cat_cols"], bundle["categories"]
num_cols = [f for f in features if f not in cat_cols]
fcols = ", ".join(f'm."{c}"' for c in features)
test = con.execute(f"""SELECT m.SK_ID_CURR, m.TARGET, {fcols}
                       FROM analytical.application_analytics m JOIN analytical.split_assignment s USING (SK_ID_CURR)
                       WHERE s.split = 'test' ORDER BY m.SK_ID_CURR""").df()
test[num_cols] = test[num_cols].replace([np.inf, -np.inf], np.nan).astype("float32")
scores = pd.read_csv(ROOT / "models" / "model_scores.csv")
scores = scores[scores["split"] == "test"].set_index("SK_ID_CURR")
test = test.join(scores[["score_lgbm", "score_final"]], on="SK_ID_CURR")
final_model = scores["final_model"].iloc[0]
y = test["TARGET"].to_numpy().astype(int)

def lgb_frame(d):
    X = d[features].copy()
    return X.assign(**{c: pd.Categorical(X[c], categories=categories[c]) for c in cat_cols})   # unseen category -> blank

print(f"loaded {len(test):,} test borrowers, final model in the scores file: {final_model} ({time.time() - t0:.0f}s)")
if final_model != "lgbm":
    print("note: the final model is not LightGBM; SHAP below explains LightGBM, fairness uses the final model's score.")

# ---------------- 1. SHAP: global drivers ----------------
t0 = time.time()
pos = np.sort(np.random.RandomState(SEED).choice(len(test), size=min(SAMPLE_ROWS, len(test)), replace=False))
samp = test.iloc[pos].reset_index(drop=True)
Xs = lgb_frame(samp)
contrib = model.predict(Xs, pred_contrib=True)               # (rows, features + 1); the last column is the base value
raw = model.predict(Xs, raw_score=True)                      # log-odds score
shap = pd.DataFrame(contrib[:, :-1], columns=features)
base = contrib[:, -1]
print(f"SHAP computed for {len(samp):,} test borrowers ({time.time() - t0:.0f}s)")

mean_abs = shap.abs().mean()
rho = {}
for f in features:
    rho[f] = samp[f].astype("float64").corr(shap[f], method="spearman") if f in num_cols else np.nan
def direction(f):
    if f in cat_cols:
        return "depends on the category"
    r = rho[f]
    return "mixed or non-linear" if (pd.isna(r) or abs(r) < 0.2) else ("higher value raises risk" if r > 0 else "higher value lowers risk")
glob = pd.DataFrame({"feature": features, "type": ["categorical" if f in cat_cols else "numeric" for f in features],
                     "mean_abs_shap": mean_abs.values, "spearman_value_vs_shap": [rho[f] for f in features],
                     "direction": [direction(f) for f in features]})
glob["share"] = glob["mean_abs_shap"] / glob["mean_abs_shap"].sum()
glob = glob.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
glob.insert(0, "rank", glob.index + 1)
glob.to_csv(ROOT / "docs" / "shap_global.csv", index=False)
print("\n--- Top 15 drivers by mean |SHAP| (average push on the log-odds score) ---")
for _, r in glob.head(15).iterrows():
    print(f"    {int(r['rank']):>2}. {r['feature']:34s} {100 * r['share']:5.1f}%   {r['direction']}")

# ---------------- 2. reason codes for three example borrowers ----------------
order = np.argsort(raw)
examples = {"riskiest in sample": order[-1], "median in sample": order[len(order) // 2], "safest in sample": order[0]}
code_rows = []
print("\n--- Reason codes (positive pushes risk up, negative pushes it down; units are log-odds) ---")
for label, i in examples.items():
    p = float(1 / (1 + np.exp(-raw[i])))
    c = shap.iloc[i].sort_values()
    print(f"\n  {label}: borrower {int(samp.loc[i, 'SK_ID_CURR'])}, score {100 * p:.1f}%, actual outcome {int(samp.loc[i, 'TARGET'])}")
    for direction_name, items in [("raises risk", c.iloc[::-1].head(5)), ("lowers risk", c.head(5))]:
        for rank_, (f, v) in enumerate(items.items(), 1):
            val = samp.loc[i, f]
            val_txt = "blank" if pd.isna(val) else (f"{val:.3g}" if f in num_cols else str(val))
            code_rows.append({"example": label, "SK_ID_CURR": int(samp.loc[i, "SK_ID_CURR"]), "score": p, "effect": direction_name,
                              "rank": rank_, "feature": f, "value": val_txt, "shap": float(v)})
            if rank_ <= 3:
                print(f"      {direction_name:11s} {f:32s} = {val_txt:>14s}   {v:+.3f}")
pd.DataFrame(code_rows).to_csv(ROOT / "docs" / "reason_codes_examples.csv", index=False)

# ---------------- 3. fairness by age group ----------------
test["age_group"] = pd.cut(test["app_age_years"].astype("float64"), bins=AGE_BINS, labels=AGE_LABELS, right=False)
s = test["score_final"].to_numpy()
cut = np.quantile(s, 1 - REJECT_SHARE)
test["rejected"] = (s > cut).astype(int)
rows = []
for g in AGE_LABELS:
    d = test[test["age_group"] == g]
    yy = d["TARGET"].to_numpy().astype(int)
    rows.append({"age_group": g, "borrowers": len(d), "share": len(d) / len(test), "default_rate": yy.mean(),
                 "avg_score": d["score_final"].mean(), "reject_rate": d["rejected"].mean(),
                 "good_rejected_rate": d.loc[yy == 0, "rejected"].mean(), "defaulters_caught_rate": d.loc[yy == 1, "rejected"].mean(),
                 "auc_within_group": roc_auc_score(yy, d["score_final"])})
fair = pd.DataFrame(rows)
fair["approval_rate"] = 1 - fair["reject_rate"]
fair["approval_ratio_vs_best_group"] = fair["approval_rate"] / fair["approval_rate"].max()
fair["calibration_score_over_actual"] = fair["avg_score"] / fair["default_rate"]
fair.to_csv(ROOT / "docs" / "fairness_by_age.csv", index=False)
print(f"\n--- Fairness by age group, test rows; reference policy: reject the riskiest {int(REJECT_SHARE * 100)}% by score (score above {100 * cut:.1f}%) ---")
print("    group          borrowers  default rate  avg score  rejected  good rejected  defaulters caught  AUC    approval vs best")
for _, r in fair.iterrows():
    print(f"    {r['age_group']:13s} {int(r['borrowers']):>9,}  {100 * r['default_rate']:10.2f}%  {100 * r['avg_score']:8.2f}%  {100 * r['reject_rate']:7.1f}%  "
          f"{100 * r['good_rejected_rate']:12.1f}%  {100 * r['defaulters_caught_rate']:16.1f}%  {r['auc_within_group']:.3f}  {r['approval_ratio_vs_best_group']:.2f}")
flag = fair[fair["approval_ratio_vs_best_group"] < 0.80]
print("\n    INFO: groups whose approval rate is below 80% of the best group's (screening rule of thumb only): " +
      (", ".join(flag["age_group"]) if len(flag) else "none"))
print("    INFO: lower approval for a group mirrors its higher actual default rate; compare 'avg score' with 'default rate' to see whether the model over- or under-predicts a group.")

# ---------------- checks ----------------
print("\n--- Checks, explainability and fairness ---")
res = []
test_ids = set(con.execute("SELECT SK_ID_CURR FROM analytical.split_assignment WHERE split = 'test'").df()["SK_ID_CURR"])
res.append(ok("only test rows were used (SHAP sample and fairness)", set(samp["SK_ID_CURR"]) <= test_ids and set(test["SK_ID_CURR"]) == test_ids, f"{len(test):,} test borrowers"))
res.append(ok("gender and other blocked columns are not model features", not ({"CODE_GENDER", "TARGET", "SK_ID_CURR", "source_split"} & set(features))))
res.append(ok("SHAP is additive: base value + feature contributions = the model's log-odds score",
              float(np.abs(contrib.sum(axis=1) - raw).max()) < 1e-6, f"max difference {np.abs(contrib.sum(axis=1) - raw).max():.2e}"))
res.append(ok("the SHAP-implied score matches the saved LightGBM score for those borrowers",
              float(np.abs(1 / (1 + np.exp(-raw)) - samp["score_lgbm"].to_numpy()).max()) < 1e-6))
res.append(ok("LightGBM rebuilt from the saved model reproduces the saved score for every test borrower",
              float(np.abs(model.predict_proba(lgb_frame(test))[:, 1] - test["score_lgbm"].to_numpy()).max()) < 1e-6))
gain = pd.read_csv(ROOT / "docs" / "lgbm_feature_importance.csv").head(10)["feature"].tolist()
res.append(ok("top-5 SHAP drivers overlap the top-10 by LightGBM gain in at least 3 features (two methods agree)",
              len(set(glob.head(5)["feature"]) & set(gain)) >= 3, ", ".join(glob.head(5)["feature"])))
r_ext = glob.loc[glob["feature"] == "app_ext_source_mean", "spearman_value_vs_shap"]
res.append(ok("direction makes sense: a higher external score mean lowers risk", len(r_ext) == 1 and float(r_ext.iloc[0]) < 0, f"correlation {float(r_ext.iloc[0]):+.2f}" if len(r_ext) else "feature not found"))
res.append(ok("age groups cover every test borrower exactly once, defaults add up",
              int(fair["borrowers"].sum()) == len(test) and test["age_group"].notna().all() and int(round((fair["default_rate"] * fair["borrowers"]).sum())) == int(y.sum())))
res.append(ok(f"every age group has at least {MIN_GROUP_ROWS} borrowers", int(fair["borrowers"].min()) >= MIN_GROUP_ROWS, f"smallest group {int(fair['borrowers'].min()):,}"))
res.append(ok(f"the reference policy rejects {int(REJECT_SHARE * 100)}% of test borrowers overall", abs(test["rejected"].mean() - REJECT_SHARE) < 0.001, f"{100 * test['rejected'].mean():.2f}%"))
res.append(ok("group rejection rates average back to the overall rate (weighted)", abs((fair["reject_rate"] * fair["borrowers"]).sum() / len(test) - test["rejected"].mean()) < 1e-9))
res.append(ok("reason-code file has 3 borrowers x 10 reasons", len(code_rows) == 30))
res.append(ok("all three output files were written", all((ROOT / "docs" / f).exists() for f in ["shap_global.csv", "reason_codes_examples.csv", "fairness_by_age.csv"])))
con.close()
print(f"\n{sum(res)} of {len(res)} checks passed.")
print("Done. Wrote docs/shap_global.csv, docs/reason_codes_examples.csv and docs/fairness_by_age.csv.")
