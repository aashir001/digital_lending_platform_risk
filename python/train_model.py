"""
Step 10: train and compare two credit-risk models on the train rows, tune on the validation rows,
score the test rows once at the end.
  Model 1 (baseline): logistic regression - simple, explainable.
  Model 2 (stronger): LightGBM - gradient-boosted trees, catches non-linear patterns and interactions.
Scoreboard: AUC (ranking quality), Gini = 2*AUC - 1, KS (largest gap between defaulters caught and good borrowers flagged).
Rows: analytical.application_analytics joined to analytical.split_assignment (train / validation / test).
Features: the 255 approved names in docs/model_features.csv. The target is early payment difficulty (TARGET), not a probability of default.
Writes: docs/model_results.csv, docs/score_deciles_test.csv, docs/lgbm_feature_importance.csv,
        models/model_scores.csv, models/logreg_bundle.joblib, models/lgbm_bundle.joblib.
Run from the project folder:  python python/train_model.py        (reads the database only, so the DuckDB UI can stay open; expect several minutes, mostly the logistic regression)
Test mode (small and fast, numbers are NOT final, files get a quick_ prefix):  python python/train_model.py --quick
"""
import sys
import time
import warnings
from pathlib import Path
import duckdb
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message=".*eval_set.*")      # LightGBM renamed this argument in newer versions; harmless
QUICK = "--quick" in sys.argv
PREFIX = "quick_" if QUICK else ""
SEED = 42
QUICK_TRAIN_ROWS = 40_000
LR_C_GRID = [0.1] if QUICK else [0.01, 0.1]          # logistic regression: smaller C = stronger shrinkage
LGB_LEAVES_GRID = [31] if QUICK else [15, 31]              # LightGBM: tree size
LGB_MAX_TREES = 300 if QUICK else 2000                     # early stopping decides the real number
LGB_SWITCH_MARGIN = 0.005                                  # use LightGBM only if it beats the baseline by more than this (validation AUC)

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(exist_ok=True)
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)
if QUICK:
    print("QUICK MODE: smaller train sample and fewer trees. Numbers are for testing the script only, not final.\n")

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

# ---------------- load ----------------
t0 = time.time()
mf = pd.read_csv(ROOT / "docs" / "model_features.csv")
features = mf["feature"].tolist()
num_cols = mf.loc[mf["type"] == "numeric", "feature"].tolist()
cat_cols = mf.loc[mf["type"] == "categorical", "feature"].tolist()
fcols = ", ".join(f'm."{c}"' for c in features)
df = con.execute(f"""SELECT m.SK_ID_CURR, m.TARGET, s.split, {fcols}
                     FROM analytical.application_analytics m JOIN analytical.split_assignment s USING (SK_ID_CURR)
                     ORDER BY m.SK_ID_CURR""").df()      # fixed row order, so reruns give identical results
n_inf = int(np.isinf(df[num_cols].to_numpy(dtype="float64")).sum())
df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).astype("float32")
tr, va, te = (df[df["split"] == s] for s in ["train", "validation", "test"])
if QUICK:
    tr = tr.sample(QUICK_TRAIN_ROWS, random_state=SEED)
ytr, yva, yte = (d["TARGET"].to_numpy().astype(int) for d in (tr, va, te))
print(f"loaded {len(df):,} labelled borrowers x {len(features)} features ({len(num_cols)} numeric, {len(cat_cols)} text) in {time.time() - t0:.0f}s; infinite values set to blank: {n_inf}")
print(f"train {len(tr):,} (defaults {ytr.mean():.2%}) | validation {len(va):,} ({yva.mean():.2%}) | test {len(te):,} ({yte.mean():.2%})")

# ---------------- scoreboard helpers ----------------
def metrics(y, s):
    auc = roc_auc_score(y, s)
    fpr, tpr, _ = roc_curve(y, s)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": float((tpr - fpr).max())}

def rank_auc(y, s):
    """AUC by the pair definition: chance that a random defaulter outscores a random good borrower (via ranks)."""
    r = pd.Series(s).rank().to_numpy()
    n1, n0 = int(y.sum()), int(len(y) - y.sum())
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def decile_table(y, s):
    d = pd.DataFrame({"y": y, "s": s})
    d["decile"] = pd.qcut(d["s"].rank(method="first"), 10, labels=False) + 1      # 10 = highest risk score
    t = d.groupby("decile").agg(n=("y", "size"), defaults=("y", "sum"), avg_score=("s", "mean")).reset_index()
    t["default_rate"] = t["defaults"] / t["n"]
    t["lift"] = t["default_rate"] / y.mean()
    t = t.sort_values("decile", ascending=False).reset_index(drop=True)
    t["cum_borrowers_share"] = t["n"].cumsum() / t["n"].sum()
    t["cum_defaults_captured"] = t["defaults"].cumsum() / t["defaults"].sum()
    return t

# ---------------- model 1: logistic regression ----------------
# Everything below is learned from the TRAIN rows only: clipping limits, medians, scaling, category lists.
lo, hi = tr[num_cols].quantile(0.005), tr[num_cols].quantile(0.995)

def lr_frame(d, lo, hi):
    num = d[num_cols].clip(lower=lo, upper=hi, axis=1)         # tame extreme values (outliers hurt linear models)
    cat = d[cat_cols].fillna("missing").astype(object)          # blank text -> its own 'missing' category
    return pd.concat([num, cat], axis=1)

prep = ColumnTransformer([
    ("num", Pipeline([("fill", SimpleImputer(strategy="median", add_indicator=True)),   # blank -> median, plus a 'was blank' flag
                      ("scale", StandardScaler())]), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=100, sparse_output=False, dtype=np.float32), cat_cols),
])
t0 = time.time()
Xtr_lr = prep.fit_transform(lr_frame(tr, lo, hi)).astype("float32")
Xva_lr, Xte_lr = (prep.transform(lr_frame(d, lo, hi)).astype("float32") for d in (va, te))
print(f"\nlogistic regression: prepared {Xtr_lr.shape[1]} model columns ({time.time() - t0:.0f}s)")
best_lr, best_lr_auc, best_C = None, -1.0, None
for C in LR_C_GRID:
    t0 = time.time()
    m = LogisticRegression(C=C, max_iter=500, solver="lbfgs", random_state=SEED).fit(Xtr_lr, ytr)
    a = roc_auc_score(yva, m.predict_proba(Xva_lr)[:, 1])
    print(f"    C={C:<5} validation AUC {a:.4f}   ({int(np.max(m.n_iter_))} iterations, {time.time() - t0:.0f}s)")
    if a > best_lr_auc:
        best_lr, best_lr_auc, best_C = m, a, C
print(f"    chosen C={best_C} (best validation AUC)")
lr_pipe = Pipeline([("prep", prep), ("lr", best_lr)])

# ---------------- model 2: LightGBM ----------------
categories = {c: sorted(tr[c].dropna().unique().tolist()) for c in cat_cols}

def lgb_frame(d):
    X = d[features].copy()
    for c in cat_cols:
        X[c] = pd.Categorical(X[c], categories=categories[c])   # a category never seen in train becomes blank
    return X

Xtr_g, Xva_g, Xte_g = lgb_frame(tr), lgb_frame(va), lgb_frame(te)
best_g, best_g_auc, best_leaves = None, -1.0, None
print("\nLightGBM (stops adding trees when validation AUC has not improved for 50 rounds):")
for leaves in LGB_LEAVES_GRID:
    t0 = time.time()
    g = lgb.LGBMClassifier(objective="binary", metric="auc", n_estimators=LGB_MAX_TREES, learning_rate=0.05, num_leaves=leaves,
                           min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=10.0,
                           random_state=SEED, n_jobs=-1, verbose=-1, deterministic=True, force_row_wise=True)
    g.fit(Xtr_g, ytr, eval_set=[(Xva_g, yva)], callbacks=[lgb.early_stopping(50, first_metric_only=True, verbose=False)])
    a = roc_auc_score(yva, g.predict_proba(Xva_g)[:, 1])
    print(f"    num_leaves={leaves:<3} trees used {g.best_iteration_:<5} validation AUC {a:.4f}   ({time.time() - t0:.0f}s)")
    if a > best_g_auc:
        best_g, best_g_auc, best_leaves = g, a, leaves
print(f"    chosen num_leaves={best_leaves}")

# ---------------- choose, then score the test rows ONCE ----------------
use_lgbm = best_g_auc > best_lr_auc + LGB_SWITCH_MARGIN
final_name = "lgbm" if use_lgbm else "logreg"
print(f"\nselection (validation AUC only): logistic {best_lr_auc:.4f} vs LightGBM {best_g_auc:.4f} -> final model: "
      f"{'LightGBM' if use_lgbm else 'logistic regression (LightGBM did not win by more than ' + str(LGB_SWITCH_MARGIN) + ')'}")

TEST_SCORED = {"times": 0}
def score_test_once():
    TEST_SCORED["times"] += 1
    return best_lr.predict_proba(Xte_lr)[:, 1], best_g.predict_proba(Xte_g)[:, 1]

scores = {"logreg": {"train": best_lr.predict_proba(Xtr_lr)[:, 1], "validation": best_lr.predict_proba(Xva_lr)[:, 1]},
          "lgbm": {"train": best_g.predict_proba(Xtr_g)[:, 1], "validation": best_g.predict_proba(Xva_g)[:, 1]}}
scores["logreg"]["test"], scores["lgbm"]["test"] = score_test_once()
ys = {"train": ytr, "validation": yva, "test": yte}

rows = []
print("\n--- Scoreboard (AUC / Gini / KS) ---")
for name, label in [("logreg", "logistic regression"), ("lgbm", "LightGBM")]:
    parts = []
    for sp in ["train", "validation", "test"]:
        m = metrics(ys[sp], scores[name][sp])
        rows.append({"model": name, "split": sp, "n": len(ys[sp]), "defaults": int(ys[sp].sum()), **{k: round(v, 4) for k, v in m.items()}})
        parts.append(f"{sp} {m['auc']:.3f}/{m['gini']:.3f}/{m['ks']:.3f}")
    print(f"    {label:20s} " + "   ".join(parts))
results = pd.DataFrame(rows)
results.to_csv(ROOT / "docs" / f"{PREFIX}model_results.csv", index=False)

fs = scores[final_name]["test"]
dec = decile_table(yte, fs)
dec.to_csv(ROOT / "docs" / f"{PREFIX}score_deciles_test.csv", index=False)
print(f"\n--- Test rows, final model ({final_name}), borrowers grouped by risk score (decile 10 = riskiest 10%) ---")
for _, r in dec.iterrows():
    print(f"    decile {int(r['decile']):>2}: default rate {100 * r['default_rate']:5.2f}%  lift {r['lift']:.2f}  avg score {100 * r['avg_score']:5.2f}%   "
          f"riskiest {100 * r['cum_borrowers_share']:3.0f}% of borrowers hold {100 * r['cum_defaults_captured']:3.0f}% of defaults")

imp = pd.DataFrame({"feature": features, "gain": best_g.booster_.feature_importance(importance_type="gain")})
imp["gain_share"] = imp["gain"] / imp["gain"].sum()
imp = imp.sort_values("gain", ascending=False).reset_index(drop=True)
imp.insert(0, "rank", imp.index + 1)
imp.to_csv(ROOT / "docs" / f"{PREFIX}lgbm_feature_importance.csv", index=False)
print("\n--- LightGBM, top 10 features by gain (how much each feature improved the trees) ---")
for _, r in imp.head(10).iterrows():
    print(f"    {int(r['rank']):>2}. {r['feature']:34s} {100 * r['gain_share']:5.1f}%")

# ---------------- save models and scores ----------------
lr_bundle = {"pipeline": lr_pipe, "lo": lo, "hi": hi, "num_cols": num_cols, "cat_cols": cat_cols, "C": best_C}
lgbm_bundle = {"model": best_g, "features": features, "cat_cols": cat_cols, "categories": categories, "num_leaves": best_leaves}
joblib.dump(lr_bundle, ROOT / "models" / f"{PREFIX}logreg_bundle.joblib")
joblib.dump(lgbm_bundle, ROOT / "models" / f"{PREFIX}lgbm_bundle.joblib")
out = pd.concat([pd.DataFrame({"SK_ID_CURR": d["SK_ID_CURR"].to_numpy(), "split": sp, "TARGET": ys[sp],
                               "score_logreg": scores["logreg"][sp], "score_lgbm": scores["lgbm"][sp]})
                 for sp, d in [("validation", va), ("test", te)]], ignore_index=True)
out["final_model"] = final_name
out["score_final"] = out["score_lgbm"] if use_lgbm else out["score_logreg"]
out.to_csv(ROOT / "models" / f"{PREFIX}model_scores.csv", index=False)

# ---------------- checks ----------------
print("\n--- Checks, model training ---")
cnt = dict(con.execute("SELECT split, COUNT(*) FROM analytical.split_assignment GROUP BY split").fetchall())
overall = con.execute("SELECT AVG(TARGET) FROM analytical.application_analytics").fetchone()[0]
ids = [set(d["SK_ID_CURR"]) for d in (tr, va, te)]
res = []
res.append(ok("row counts match the split table" + (" (train is a quick-mode sample)" if QUICK else ""),
              (len(tr) == (QUICK_TRAIN_ROWS if QUICK else cnt["train"])) and len(va) == cnt["validation"] and len(te) == cnt["test"],
              f"train {len(tr):,}, validation {len(va):,}, test {len(te):,}"))
res.append(ok("no borrower appears in more than one split", not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])))
res.append(ok("validation and test default rates equal the overall rate (stratified split)",
              abs(yva.mean() - overall) < 0.0005 and abs(yte.mean() - overall) < 0.0005, f"{yva.mean():.4f}, {yte.mean():.4f} vs {overall:.4f}"))
res.append(ok("train default rate equals the overall rate", abs(ytr.mean() - overall) < (0.006 if QUICK else 0.0005), f"{ytr.mean():.4f} vs {overall:.4f}"))
res.append(ok("model uses exactly the 255 approved features, none of the blocked columns",
              len(features) == len(set(features)) == 255 and not ({"SK_ID_CURR", "TARGET", "source_split", "CODE_GENDER"} & set(features)), f"{len(features)} features"))
res.append(ok("preprocessing learned from train rows only (median of one column equals the train median)",
              bool(np.isclose(prep.named_transformers_["num"].named_steps["fill"].statistics_[0], tr[num_cols[0]].median(), equal_nan=True)), num_cols[0]))
allscores = np.concatenate([scores[m][sp] for m in scores for sp in scores[m]])
res.append(ok("every score is a number between 0 and 1, for both models and all splits", bool(np.isfinite(allscores).all() and allscores.min() >= 0 and allscores.max() <= 1)))
res.append(ok("test rows were scored exactly once", TEST_SCORED["times"] == 1))
v = results[results["split"] == "validation"].set_index("model")
exact = metrics(yva, scores["lgbm"]["validation"])               # unrounded, for the exact comparisons below
res.append(ok("validation AUC is clearly better than a coin flip and below the leakage line (0.65 to 0.85), both models",
              bool(v["auc"].between(0.65, 0.85).all()), f"logistic {v.loc['logreg', 'auc']:.3f}, LightGBM {v.loc['lgbm', 'auc']:.3f}"))
gap = results[results["split"] == "train"].set_index("model")["auc"] - v["auc"]
res.append(ok("overfitting gap (train AUC minus validation AUC) is below 0.10 for both models", bool((gap < 0.10).all()),
              f"logistic {gap['logreg']:.3f}, LightGBM {gap['lgbm']:.3f}"))
res.append(ok("AUC by the pair definition (ranks) matches the library AUC",
              abs(rank_auc(yva, scores["lgbm"]["validation"]) - exact["auc"]) < 1e-9))
res.append(ok("KS matches an independent calculation (scipy two-sample KS)",
              abs(ks_2samp(scores["lgbm"]["validation"][yva == 1], scores["lgbm"]["validation"][yva == 0]).statistic - exact["ks"]) < 1e-9))
res.append(ok("Gini equals 2 x AUC - 1 in the results file", bool(np.allclose(results["gini"], 2 * results["auc"] - 1, atol=1e-3))))
res.append(ok("score deciles: counts and defaults add up, riskiest decile defaults more than the safest",
              int(dec["n"].sum()) == len(yte) and int(dec["defaults"].sum()) == int(yte.sum()) and dec.loc[0, "default_rate"] > dec.loc[9, "default_rate"]))
res.append(ok("average score is close to the actual default rate (calibration in the large), final model",
              abs(fs.mean() - yte.mean()) < 0.01, f"{fs.mean():.4f} vs {yte.mean():.4f}"))
lb, gb = joblib.load(ROOT / "models" / f"{PREFIX}logreg_bundle.joblib"), joblib.load(ROOT / "models" / f"{PREFIX}lgbm_bundle.joblib")
re_lr = lb["pipeline"].predict_proba(lr_frame(va, lb["lo"], lb["hi"]))[:, 1]
re_g = gb["model"].predict_proba(lgb_frame(va))[:, 1]
res.append(ok("saved models reload and reproduce the validation scores",
              float(np.abs(re_lr - scores["logreg"]["validation"]).max()) < 1e-6 and float(np.abs(re_g - scores["lgbm"]["validation"]).max()) < 1e-9))
res.append(ok("scores file has every validation and test borrower once", len(out) == len(va) + len(te) and out["SK_ID_CURR"].is_unique))

con.close()
print(f"\n{sum(res)} of {len(res)} checks passed." + ("  (quick mode: numbers are not final)" if QUICK else ""))
print("Done. Wrote docs/model_results.csv, docs/score_deciles_test.csv, docs/lgbm_feature_importance.csv, models/model_scores.csv and the two model files.")
