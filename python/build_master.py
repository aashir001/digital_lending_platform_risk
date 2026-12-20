"""
Step 6: master table. ONE row per labelled borrower (307,511), everything the model and the analysis will use.
Base      = clean.application_current, train rows only (the rows that have a TARGET).
Joined on = SK_ID_CURR, with LEFT JOINs, so no borrower is ever dropped.
Adds      = the 7 feature tables built in feature_engineering.py, plus one has_<source> flag per history table.
Blank history stays blank (NULL). The model step fills blanks using training data only, so nothing leaks.
Reads 'clean' and 'analytical', writes analytical.application_analytics. Raw and clean are never changed.
Run from the project folder:  python python/build_master.py
"""
import time
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"))   # read-write

def check(name, sql, expected):
    got = con.execute(sql).fetchone()[0]
    print(("PASS" if got == expected else "FAIL"), f" {name}: got {got:,}, expected {expected:,}")

# history tables: (table, short name used in the has_ flag, one count column used for the sum check)
HISTORY = [
    ("feat_installments",         "installments",         "inst_n_all"),
    ("feat_previous_application", "previous_application", "prev_n_all"),
    ("feat_bureau",               "bureau",               "bureau_n_all"),
    ("feat_bureau_balance",       "bureau_balance",       "bbal_n_months_all"),
    ("feat_pos_cash",             "pos_cash",             "pos_n_months_all"),
    ("feat_credit_card",          "credit_card",          "cc_n_months_all"),
]

# ---- build the SELECT: base columns, application ratios, then each history table with its has_ flag ----
select_parts = ["a.*", "fa.* EXCLUDE (SK_ID_CURR)"]
join_parts = ["LEFT JOIN analytical.feat_application fa ON fa.SK_ID_CURR = a.SK_ID_CURR"]
for i, (table, short, _) in enumerate(HISTORY):
    alias = f"h{i}"
    select_parts.append(f"CASE WHEN {alias}.SK_ID_CURR IS NOT NULL THEN 1 ELSE 0 END AS has_{short}")
    select_parts.append(f"{alias}.* EXCLUDE (SK_ID_CURR)")
    join_parts.append(f"LEFT JOIN analytical.{table} {alias} ON {alias}.SK_ID_CURR = a.SK_ID_CURR")
select_sql = ",\n       ".join(select_parts)
join_sql = "\n".join(join_parts)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.application_analytics AS
SELECT {select_sql}
FROM clean.application_current a
{join_sql}
WHERE a.source_split = 'train'
""")
n = con.execute("SELECT COUNT(*) FROM analytical.application_analytics").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.application_analytics LIMIT 0").description)
print(f"\nbuilt analytical.application_analytics: {n:,} borrowers, {n_cols} columns ({time.time() - t0:.0f}s)")

print("\n--- Checks, master table ---")
check("rows = labelled applications in clean table",
      "SELECT COUNT(*) FROM analytical.application_analytics",
      con.execute("SELECT COUNT(*) FROM clean.application_current WHERE source_split = 'train'").fetchone()[0])
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.application_analytics", 0)
check("rows = rows of the raw training file",
      "SELECT COUNT(*) FROM analytical.application_analytics",
      con.execute("SELECT COUNT(*) FROM raw.application_train").fetchone()[0])
check("every row has a TARGET, blanks",
      "SELECT COUNT(*) FROM analytical.application_analytics WHERE TARGET IS NULL", 0)
check("TARGET = 1 count matches the raw training file",
      "SELECT COUNT(*) FROM analytical.application_analytics WHERE TARGET = 1",
      con.execute("SELECT COUNT(*) FROM raw.application_train WHERE TARGET = 1").fetchone()[0])
check("only one column named TARGET (no leaked copy)",
      "SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'analytical' AND table_name = 'application_analytics' AND upper(column_name) LIKE '%TARGET%'", 1)

# columns expected = application columns + application ratios + history features + one flag per history table
n_app = len(con.execute("SELECT * FROM clean.application_current LIMIT 0").description)
n_fa = len(con.execute("SELECT * FROM analytical.feat_application LIMIT 0").description) - 1
n_hist = sum(len(con.execute(f"SELECT * FROM analytical.{t} LIMIT 0").description) - 1 for t, _, _ in HISTORY)
check("column count = application + ratios + history features + flags",
      "SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'analytical' AND table_name = 'application_analytics'",
      n_app + n_fa + n_hist + len(HISTORY))

for table, short, col in HISTORY:
    check(f"{short}: borrowers with history = labelled borrowers found in {table}",
          f"SELECT SUM(has_{short}) FROM analytical.application_analytics",
          con.execute(f"""SELECT COUNT(*) FROM analytical.{table} f
                          JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
                          WHERE a.source_split = 'train'""").fetchone()[0])
    check(f"{short}: {col} in master = {col} in {table} (labelled borrowers)",
          f"SELECT COALESCE(SUM({col}), 0) FROM analytical.application_analytics",
          con.execute(f"""SELECT COALESCE(SUM(f.{col}), 0) FROM analytical.{table} f
                          JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
                          WHERE a.source_split = 'train'""").fetchone()[0])
    check(f"{short}: history columns blank when has_{short} = 0, violations",
          f"SELECT COUNT(*) FROM analytical.application_analytics WHERE has_{short} = 0 AND {col} IS NOT NULL", 0)

print("\n--- Coverage: share of labelled borrowers that have history in each source ---")
cov = con.execute("SELECT " + ", ".join(f"ROUND(100.0 * AVG(has_{s}), 1)" for _, s, _ in HISTORY) + " FROM analytical.application_analytics").fetchone()
for (_, s, _), pct in zip(HISTORY, cov):
    print(f"    {s:22s} {pct}%")
rate = con.execute("SELECT COUNT(*), SUM(TARGET), ROUND(100.0 * AVG(TARGET), 2) FROM analytical.application_analytics").fetchone()
print(f"\nLabelled borrowers: {rate[0]:,}. Early payment difficulty (TARGET = 1): {int(rate[1]):,} ({rate[2]}%).")

con.close()
print("\nDone. analytical.application_analytics is ready (one row per labelled borrower).")
