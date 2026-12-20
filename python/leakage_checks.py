"""
Step 7: leakage and redundancy audit of the master table (analytical.application_analytics).
Five questions, answered before any model is trained:
  1. TIME: is every history field at or before the application day? (no information from the future)
  2. LEAK SMELL: does any single feature predict TARGET suspiciously well? (AUC above 0.80 or below 0.20)
  3. USELESS: is any feature constant or almost entirely blank?
  4. DUPLICATES: which features are near-copies of a stronger one? (absolute correlation above 0.98)
  5. HOUSING: the 47 building / housing columns (elevators, floors, living area ...) are excluded by rule: weak, mostly blank, a location and wealth proxy
Writes docs/feature_audit.csv (one line per feature, with the decision and the reason)
and docs/model_features.csv (the final feature list the model will use). The database is only read.
Run from the project folder:  python python/leakage_checks.py
"""
import re
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
(ROOT / "docs").mkdir(exist_ok=True)

# Judgement-call thresholds (adjustable)
AUC_LEAK_HIGH, AUC_LEAK_LOW = 0.80, 0.20   # one feature this strong alone is a leakage smell
MAX_NULL_PCT = 99.0                        # drop features blank for more than this share of borrowers
MAX_ABS_CORR = 0.98                        # above this, two features are treated as copies of each other
# Never given to the model: identifiers, the answer, the split label, and gender (fairness policy)
NEVER_FEATURES = ["SK_ID_CURR", "TARGET", "source_split", "CODE_GENDER"]
# Excluded by rule: the 47 building / housing columns that come with the application file (each measure in _AVG, _MODE and _MEDI versions)
HOUSING_PATTERN = (r"^(APARTMENTS|BASEMENTAREA|YEARS_BEGINEXPLUATATION|YEARS_BUILD|COMMONAREA|ELEVATORS|ENTRANCES|FLOORSMAX|FLOORSMIN|LANDAREA"
                   r"|LIVINGAPARTMENTS|LIVINGAREA|NONLIVINGAPARTMENTS|NONLIVINGAREA)_(AVG|MODE|MEDI)$"
                   r"|^(FONDKAPREMONT_MODE|HOUSETYPE_MODE|TOTALAREA_MODE|WALLSMATERIAL_MODE|EMERGENCYSTATE_MODE)$")
HOUSING_REASON = "building / housing column: weak, mostly blank, and a location and wealth proxy"

def check(name, sql, expected):
    got = con.execute(sql).fetchone()[0]
    print(("PASS" if got == expected else "FAIL"), f" {name}: got {got:,}, expected {expected:,}")

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))

# ---------------- 1. Time: nothing from after the application day ----------------
print("--- 1. Time checks (day 0 = application day; history must not be after it) ---")
check("master holds labelled rows only (no test rows)",
      "SELECT COUNT(*) FROM analytical.application_analytics WHERE source_split <> 'train'", 0)
TIME_FIELDS = [
    ("clean.installments_payments", "DAYS_INSTALMENT"), ("clean.installments_payments", "LAST_PAYMENT_DAY"),
    ("clean.previous_application", "DAYS_DECISION"), ("clean.bureau", "DAYS_CREDIT"),
    ("clean.bureau_balance", "MONTHS_BALANCE"), ("clean.pos_cash_balance", "MONTHS_BALANCE"),
    ("clean.credit_card_balance", "MONTHS_BALANCE"),
]
for table, col in TIME_FIELDS:
    check(f"{table}.{col} after the application day, violations", f"SELECT COUNT(*) FROM {table} WHERE {col} > 0", 0)

# ---------------- 2 to 4. Load the master table ----------------
t0 = time.time()
df = con.execute("SELECT * FROM analytical.application_analytics").df()
y = df["TARGET"].to_numpy()
candidates = [c for c in df.columns if c not in NEVER_FEATURES]
numeric = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
categorical = [c for c in candidates if c not in numeric]
housing = [c for c in candidates if re.match(HOUSING_PATTERN, c)]
categorical_kept = [c for c in categorical if c not in housing]
X = df[numeric].astype("float32")
print(f"\nloaded {len(df):,} borrowers x {len(df.columns)} columns ({time.time() - t0:.0f}s): "
      f"{len(numeric)} numeric and {len(categorical)} categorical candidate features")

# Per feature: share blank, distinct values, and single-feature AUC against TARGET.
# AUC from ranks: 0.5 = no signal, 1.0 = perfect, below 0.5 = higher values mean fewer defaults.
rows = []
for c in numeric:
    s = X[c]
    present = s.notna().to_numpy()
    yy = y[present]
    n1, n0 = int(yy.sum()), int((1 - yy).sum())
    if n1 == 0 or n0 == 0:
        auc = np.nan
    else:
        ranks = s[present].rank().to_numpy()
        auc = (ranks[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    rows.append({"feature": c, "type": "numeric", "null_pct": round(100 * (1 - present.mean()), 2),
                 "n_unique": int(s.nunique()), "auc": auc})
audit = pd.DataFrame(rows)
audit["strength"] = (audit["auc"] - 0.5).abs()
audit["decision"], audit["reason"] = "keep", ""
audit.loc[audit["feature"].isin(housing), ["decision", "reason"]] = ["drop", HOUSING_REASON]   # rule 5, applied before the duplicate test

# ---------------- 2. Leak smell ----------------
suspects = audit[(audit["auc"] > AUC_LEAK_HIGH) | (audit["auc"] < AUC_LEAK_LOW)]
print("\n--- 2. Leak smell: strongest single features (AUC; 0.5 = no signal) ---")
top = audit.sort_values("strength", ascending=False).head(12)
for _, r in top.iterrows():
    print(f"    {r['feature']:34s} AUC {r['auc']:.3f}   blank {r['null_pct']}%")
ok(f"no single feature with AUC above {AUC_LEAK_HIGH} or below {AUC_LEAK_LOW}", len(suspects) == 0,
   ", ".join(suspects["feature"]) if len(suspects) else "")

# ---------------- 3. Constant or almost empty ----------------
const = audit["n_unique"] <= 1
empty = audit["null_pct"] > MAX_NULL_PCT
audit.loc[const, ["decision", "reason"]] = ["drop", "constant"]
audit.loc[empty & ~const, ["decision", "reason"]] = ["drop", f"blank for more than {MAX_NULL_PCT}% of borrowers"]

# ---------------- 4. Near-duplicates ----------------
# Fill blanks with the median only for this correlation test, standardise, then correlate everything at once.
alive = audit[audit["decision"] == "keep"].sort_values("strength", ascending=False)["feature"].tolist()
Xa = X[alive]
Xf = Xa.fillna(Xa.median()).to_numpy(dtype="float32")
Z = (Xf - Xf.mean(axis=0)) / np.where(Xf.std(axis=0) == 0, 1, Xf.std(axis=0))
C = (Z.T @ Z) / len(Z)
kept_idx = []
for i, f in enumerate(alive):                      # strongest feature first, so the strongest copy survives
    if kept_idx:
        j = kept_idx[int(np.abs(C[i, kept_idx]).argmax())]
        if abs(C[i, j]) > MAX_ABS_CORR:
            audit.loc[audit["feature"] == f, ["decision", "reason"]] = ["drop", f"copy of {alive[j]} (corr {C[i, j]:.3f})"]
            continue
    kept_idx.append(i)
kept_numeric = [alive[i] for i in kept_idx]
print("\n--- 4. Near-duplicates dropped (a few examples) ---")
for _, r in audit[audit["reason"].str.startswith("copy")].head(8).iterrows():
    print(f"    {r['feature']:34s} {r['reason']}")

# categorical features: kept as they are, encoded later in the model step
cat_rows = pd.DataFrame([{"feature": c, "type": "categorical", "null_pct": round(100 * df[c].isna().mean(), 2),
                          "n_unique": int(df[c].nunique()), "auc": np.nan, "strength": np.nan,
                          "decision": "drop" if c in housing else "keep",
                          "reason": HOUSING_REASON if c in housing else "categorical, encoded in the model step"} for c in categorical])
audit = pd.concat([audit, cat_rows], ignore_index=True)
audit.drop(columns="strength").to_csv(ROOT / "docs" / "feature_audit.csv", index=False)
final = pd.DataFrame({"feature": kept_numeric + categorical_kept, "type": ["numeric"] * len(kept_numeric) + ["categorical"] * len(categorical_kept)})
final.to_csv(ROOT / "docs" / "model_features.csv", index=False)

print("\n--- Summary ---")
print(f"    candidate features: {len(candidates)}   dropped constant: {int(const.sum())}   dropped almost empty: {int((empty & ~const).sum())}"
      f"   dropped as copies: {int(audit['reason'].str.startswith('copy').sum())}"
      f"   dropped as housing columns: {len(housing)}")
print(f"    final model features: {len(final)}  ({len(kept_numeric)} numeric, {len(categorical_kept)} categorical)")

print("\n--- Checks, final feature list ---")
ok("no housing columns in the feature list", not set(housing) & set(final["feature"]), f"{len(housing)} housing columns excluded")
ok("TARGET is not in the feature list", "TARGET" not in final["feature"].values)
ok("gender is not in the feature list (fairness policy)", "CODE_GENDER" not in final["feature"].values)
ok("no ID or split column in the feature list", not {"SK_ID_CURR", "source_split"} & set(final["feature"]))
ok("no duplicate feature names", final["feature"].is_unique)
kept_c = np.abs(C[np.ix_(kept_idx, kept_idx)]) - np.eye(len(kept_idx))
ok(f"kept numeric features: largest pairwise correlation is at most {MAX_ABS_CORR}",
   (kept_c.max() <= MAX_ABS_CORR + 1e-6) if len(kept_idx) > 1 else True, f"largest is {kept_c.max():.3f}")
ok("every kept numeric feature has at least 2 distinct values",
   bool((audit[audit["feature"].isin(kept_numeric)]["n_unique"] >= 2).all()))
ok("every candidate feature has a decision", bool(audit["decision"].isin(["keep", "drop"]).all()) and len(audit) == len(candidates))

con.close()
print("\nDone. Wrote docs/feature_audit.csv and docs/model_features.csv.")
