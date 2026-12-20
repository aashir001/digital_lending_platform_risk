"""
Step 8: fix the train / validation / test split ONCE, for every later step.
Takes the 307,511 labelled borrowers in analytical.application_analytics and gives each one a group:
  train 70% (the model and the statistics learn from these), validation 15% (tuning and model comparison), test 15% (touched only at the very end).
The split is stratified on TARGET (each group keeps the same default rate) and repeatable (it uses a hash of SK_ID_CURR, not luck).
Writes analytical.split_assignment (SK_ID_CURR, split). Nothing else in the database is changed.
Run from the project folder:  python python/make_split.py
"""
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"))   # read-write

TRAIN_SHARE, VALID_SHARE = 0.70, 0.15     # the rest (0.15) is the test group
SEED = 42                                 # change it and you get a different, but still repeatable, split

def check(name, sql, expected):
    got = con.execute(sql).fetchone()[0]
    print(("PASS" if got == expected else "FAIL"), f" {name}: got {got:,}, expected {expected:,}")

# Within each TARGET class: order borrowers by a hash of their ID (a stable pseudo-random order),
# then cut the ordered list at 70% and 85%. Doing it per class keeps the default rate equal in every group.
SPLIT_SQL = f"""
WITH ranked AS (
    SELECT SK_ID_CURR, TARGET,
           ROW_NUMBER() OVER (PARTITION BY TARGET ORDER BY hash(SK_ID_CURR, {SEED})) AS rn,
           COUNT(*)     OVER (PARTITION BY TARGET) AS n
    FROM analytical.application_analytics
)
SELECT SK_ID_CURR,
       CASE WHEN rn <= {TRAIN_SHARE} * n THEN 'train'
            WHEN rn <= {TRAIN_SHARE + VALID_SHARE} * n THEN 'validation'
            ELSE 'test' END AS split
FROM ranked
"""
con.execute(f"CREATE OR REPLACE TABLE analytical.split_assignment AS {SPLIT_SQL}")

print("--- Split summary ---")
for g, n, d, r in con.execute("""
    SELECT s.split, COUNT(*), SUM(m.TARGET), ROUND(100.0 * AVG(m.TARGET), 2)
    FROM analytical.split_assignment s JOIN analytical.application_analytics m USING (SK_ID_CURR)
    GROUP BY 1 ORDER BY CASE s.split WHEN 'train' THEN 1 WHEN 'validation' THEN 2 ELSE 3 END""").fetchall():
    print(f"    {g:11s} {n:>8,} borrowers, {int(d):>6,} defaults ({r}%)")

print("\n--- Checks, split ---")
n_master = con.execute("SELECT COUNT(*) FROM analytical.application_analytics").fetchone()[0]
check("rows = labelled borrowers in the master table", "SELECT COUNT(*) FROM analytical.split_assignment", n_master)
check("one row per borrower", "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.split_assignment", 0)
check("borrowers in the master table without a group",
      """SELECT COUNT(*) FROM analytical.application_analytics m
         LEFT JOIN analytical.split_assignment s USING (SK_ID_CURR) WHERE s.SK_ID_CURR IS NULL""", 0)
check("groups other than train / validation / test, violations",
      "SELECT COUNT(*) FROM analytical.split_assignment WHERE split NOT IN ('train', 'validation', 'test')", 0)
check("group sizes within 0.1 percentage points of 70 / 15 / 15, violations",
      f"""SELECT SUM(CASE WHEN ABS(share - exp_share) > 0.001 THEN 1 ELSE 0 END) FROM (
              SELECT split, COUNT(*) * 1.0 / {n_master} AS share,
                     CASE split WHEN 'train' THEN {TRAIN_SHARE} WHEN 'validation' THEN {VALID_SHARE} ELSE {1 - TRAIN_SHARE - VALID_SHARE} END AS exp_share
              FROM analytical.split_assignment GROUP BY 1)""", 0)
check("default rate of any group more than 0.05 percentage points from the overall rate, violations",
      """SELECT SUM(CASE WHEN ABS(rate - overall) > 0.0005 THEN 1 ELSE 0 END) FROM (
              SELECT AVG(m.TARGET) AS rate, (SELECT AVG(TARGET) FROM analytical.application_analytics) AS overall
              FROM analytical.split_assignment s JOIN analytical.application_analytics m USING (SK_ID_CURR) GROUP BY s.split)""", 0)
check("rebuilding gives the identical split (repeatable), differences",
      f"SELECT COUNT(*) FROM (SELECT * FROM analytical.split_assignment EXCEPT SELECT * FROM ({SPLIT_SQL}))", 0)

con.close()
print("\nDone. analytical.split_assignment is ready; every later step reads this same split.")
