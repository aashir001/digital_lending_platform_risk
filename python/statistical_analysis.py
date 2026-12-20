"""
Step 9: statistical analysis on the TRAIN rows only (validation and test borrowers are never loaded).
Two questions: (1) which features separate borrowers who had payment difficulty from those who did not?
               (2) how does the default rate change across the range of each feature?
Method: cut every feature into bands (10 equal-sized groups for numbers, the categories for text, plus a 'missing' band),
then for every band compute: how many borrowers, default rate, lift (band rate / overall rate) and a 95% confidence interval.
From the bands we compute Information Value (IV), the standard credit-risk score for how useful a feature is,
and the single-feature AUC. Reads analytical.application_analytics, analytical.split_assignment and docs/model_features.csv.
Writes docs/feature_ranking.csv (one line per feature) and docs/default_rate_by_band.csv (one line per feature band).
Run from the project folder:  python python/statistical_analysis.py
"""
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

N_BANDS = 10            # equal-sized groups for numeric features
MIN_BAND_ROWS = 100     # text categories with fewer train rows are merged into 'other'
KEY_FEATURES = ["app_ext_source_mean", "inst_pct_late_all", "prev_pct_refused_all", "bureau_debt_ratio_active_all",
                "cc_max_util_12m", "app_credit_income_ratio", "app_age_years", "NAME_INCOME_TYPE", "NAME_EDUCATION_TYPE"]

# A feature with IV above 0.5 is a leakage smell, so each one must be reviewed by hand and written down here.
REVIEWED_HIGH_IV = {
    "app_ext_source_mean": "average of the three external scores that come with the application, so they are known at decision time; "
                           "the strongest known driver in this dataset; its single-feature AUC is about 0.72 (below the 0.80 leak line) and the time checks passed",
}

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))

# ---------------- load: train rows, approved features only ----------------
model_features = pd.read_csv(ROOT / "docs" / "model_features.csv")
features = model_features["feature"].tolist()
ftype = dict(zip(model_features["feature"], model_features["type"]))
cols = ", ".join(f'm."{c}"' for c in ["SK_ID_CURR", "TARGET"] + features)
t0 = time.time()
df = con.execute(f"""SELECT {cols} FROM analytical.application_analytics m
                     JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split = 'train'""").df()
y = df["TARGET"].to_numpy().astype(int)
n_rows, n_bad = len(df), int(y.sum())
overall = n_bad / n_rows
print(f"loaded {n_rows:,} train borrowers x {len(features)} approved features ({time.time() - t0:.0f}s); "
      f"{n_bad:,} had payment difficulty ({100 * overall:.2f}%)")

# ---------------- helpers ----------------
def make_bands(s):
    """Return (order, label) for each row: numeric -> 10 equal-sized bands, few values -> one band per value, text -> category."""
    if pd.api.types.is_numeric_dtype(s):
        if s.nunique() <= N_BANDS:
            vals = sorted(s.dropna().unique())
            order = s.map({v: i for i, v in enumerate(vals)})
            label = s.map({v: f"{v:g}" for v in vals})
        else:
            q = pd.qcut(s, N_BANDS, duplicates="drop")
            order = pd.Series(q.cat.codes, index=s.index).where(q.notna())
            label = q.astype(str)
    else:
        s = s.fillna("missing")
        small = s.map(s.value_counts()) < MIN_BAND_ROWS
        label = s.where(~small, "other")
        order = pd.Series(0, index=s.index)
    order = order.fillna(999)                       # blanks form their own band, listed last
    label = label.where(label.notna() & (label != "nan"), "missing")
    return order, label

def band_table(feature):
    order, label = make_bands(df[feature])
    g = (pd.DataFrame({"order": order, "band": label, "y": y}).groupby(["order", "band"])["y"]
         .agg(n="size", defaults="sum").reset_index())
    k = len(g)
    goods, bads = g["n"] - g["defaults"], g["defaults"]
    dg = (goods + 0.5) / (goods.sum() + 0.5 * k)    # 0.5 smoothing so an empty band cannot break the log
    db = (bads + 0.5) / (bads.sum() + 0.5 * k)
    g["woe"] = np.log(dg / db)
    g["iv_part"] = (dg - db) * g["woe"]
    g["share"] = g["n"] / n_rows
    g["default_rate"] = g["defaults"] / g["n"]
    g["lift"] = g["default_rate"] / overall
    half = 1.96 * np.sqrt(g["default_rate"] * (1 - g["default_rate"]) / g["n"])
    g["ci_low"], g["ci_high"] = (g["default_rate"] - half).clip(lower=0), g["default_rate"] + half
    if ftype[feature] == "categorical":
        g = g.sort_values("default_rate", ascending=False)
    g.insert(0, "feature", feature)
    return g.drop(columns="order")

def auc_of(s):
    present = s.notna().to_numpy()
    yy = y[present]
    n1, n0 = int(yy.sum()), int(len(yy) - yy.sum())
    if n1 == 0 or n0 == 0:
        return np.nan
    r = s[present].rank().to_numpy()
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def iv_class(v):
    return "useless" if v < 0.02 else "weak" if v < 0.1 else "medium" if v < 0.3 else "strong" if v < 0.5 else "very strong (check for leakage)"

# ---------------- run every feature ----------------
t0 = time.time()
tables, rows = [], []
for f in features:
    t = band_table(f)
    tables.append(t)
    iv = float(t["iv_part"].sum())
    auc = auc_of(df[f]) if ftype[f] == "numeric" else np.nan
    rows.append({"feature": f, "type": ftype[f], "null_pct": round(100 * df[f].isna().mean(), 2), "n_bands": len(t),
                 "auc": auc, "iv": iv, "iv_class": iv_class(iv)})
bands = pd.concat(tables, ignore_index=True)
ranking = pd.DataFrame(rows)
ranking["strength"] = (ranking["auc"] - 0.5).abs()
ranking = ranking.sort_values("iv", ascending=False).reset_index(drop=True)
ranking.insert(0, "rank", ranking.index + 1)
print(f"banded and scored {len(features)} features ({time.time() - t0:.0f}s)")

ranking.drop(columns="strength").to_csv(ROOT / "docs" / "feature_ranking.csv", index=False)
bands.drop(columns=["woe", "iv_part"]).to_csv(ROOT / "docs" / "default_rate_by_band.csv", index=False)

# ---------------- results ----------------
print("\n--- Top 20 features by Information Value (IV) ---")
print("    IV: below 0.02 useless, 0.02-0.1 weak, 0.1-0.3 medium, 0.3-0.5 strong. AUC below 0.5 = higher value, fewer defaults.")
for _, r in ranking.head(20).iterrows():
    a = f"{r['auc']:.3f}" if pd.notna(r["auc"]) else "  -  "
    print(f"    {int(r['rank']):>3}. {r['feature']:34s} IV {r['iv']:.3f} ({r['iv_class']})   AUC {a}   blank {r['null_pct']}%")
print("\n    Features by IV class:", ranking["iv_class"].value_counts().to_dict())

print("\n--- Default rate by band, key business features ---")
for f in KEY_FEATURES:
    if f not in features:
        print(f"\n{f}: not in the approved feature list, skipped")
        continue
    t = bands[bands["feature"] == f]
    print(f"\n{f}   (IV {ranking.loc[ranking.feature == f, 'iv'].iloc[0]:.3f})")
    for _, r in t.head(14).iterrows():
        print(f"    {str(r['band'])[:34]:34s} {int(r['n']):>8,} borrowers ({100 * r['share']:4.1f}%)   default rate {100 * r['default_rate']:5.2f}%   lift {r['lift']:.2f}")

# ---------------- checks ----------------
print("\n--- Checks, statistical analysis ---")
train_ids = con.execute("SELECT COUNT(*) FROM analytical.split_assignment WHERE split = 'train'").fetchone()[0]
non_train = con.execute("SELECT SK_ID_CURR FROM analytical.split_assignment WHERE split <> 'train'").df()["SK_ID_CURR"]
ok("rows used = train rows in the split table", n_rows == train_ids, f"{n_rows:,} vs {train_ids:,}")
ok("no validation or test borrower was loaded", not df["SK_ID_CURR"].isin(non_train).any())
ok("train defaults = direct count from the database", n_bad == con.execute(
    "SELECT SUM(m.TARGET) FROM analytical.application_analytics m JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.split = 'train'").fetchone()[0], f"{n_bad:,}")
whole = con.execute("SELECT AVG(TARGET) FROM analytical.application_analytics").fetchone()[0]
ok("train default rate within 0.05 percentage points of the overall rate", abs(overall - whole) < 0.0005, f"{100 * overall:.2f}% vs {100 * whole:.2f}%")
ok("every approved feature was found in the master table", len(df.columns) == len(features) + 2)
per = bands.groupby("feature").agg(n=("n", "sum"), d=("defaults", "sum"))
ok("bands cover every train row, for every feature (counts add up)", bool((per["n"] == n_rows).all()))
ok("bands cover every default, for every feature (defaults add up)", bool((per["d"] == n_bad).all()))
ok("IV is never negative and AUC stays within 0 to 1", bool((ranking["iv"] >= 0).all()) and bool(ranking["auc"].dropna().between(0, 1).all()))
ok("ranking has exactly one line per approved feature", len(ranking) == len(features) and ranking["feature"].is_unique)
ok("external score mean: higher score goes with fewer defaults (AUC below 0.5)",
   float(ranking.loc[ranking.feature == "app_ext_source_mean", "auc"].iloc[0]) < 0.5)
high = ranking.loc[ranking["iv"] > 0.5, "feature"].tolist()
ok("every feature with IV above 0.5 has been reviewed (leakage smell list)", set(high) <= set(REVIEWED_HIGH_IV), f"{len(high)} feature(s): {', '.join(high) if high else 'none'}")
for f in high:
    print(f"    reviewed: {f} - {REVIEWED_HIGH_IV.get(f, 'NOT REVIEWED')}")

con.close()
print("\nDone. Wrote docs/feature_ranking.csv and docs/default_rate_by_band.csv.")
