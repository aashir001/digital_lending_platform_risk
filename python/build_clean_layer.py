"""
Step 3: build all 7 'clean' tables from the 'raw' tables.
Raw tables are never changed. Nothing is deleted: fixes are blanks (NULL) plus flag columns.
Run from the project folder:  python python/build_clean_layer.py
"""
import time
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"))   # read-write
con.execute("CREATE SCHEMA IF NOT EXISTS clean")

def build(name, sql):
    t0 = time.time()
    con.execute(sql)
    n = con.execute(f"SELECT COUNT(*) FROM clean.{name}").fetchone()[0]
    print(f"built clean.{name}: {n:,} rows ({time.time() - t0:.0f}s)", flush=True)

def check(name, sql, expected):
    got = con.execute(sql).fetchone()[0]
    print(("PASS" if got == expected else "FAIL"), f" {name}: got {got:,}, expected {expected:,}")

def raw_count(table):
    return con.execute(f"SELECT COUNT(*) FROM raw.{table}").fetchone()[0]

# ---------- Block 1: application (train + test stacked; placeholders blanked and flagged) ----------
build("application_current", """
CREATE OR REPLACE TABLE clean.application_current AS
SELECT * REPLACE (
    NULLIF(DAYS_EMPLOYED, 365243) AS DAYS_EMPLOYED,
    NULLIF(CODE_GENDER, 'XNA') AS CODE_GENDER)
FROM (
    SELECT *,
           CASE WHEN DAYS_EMPLOYED = 365243 THEN 1 ELSE 0 END AS days_employed_unknown
    FROM (
        SELECT 'train' AS source_split, * FROM raw.application_train
        UNION ALL BY NAME
        SELECT 'test' AS source_split, * FROM raw.application_test
    )
)
""")

# ---------- Block 2: instalments (split payments added up: ONE row per instalment) ----------
build("installments_payments", """
CREATE OR REPLACE TABLE clean.installments_payments AS
SELECT i.SK_ID_PREV, i.SK_ID_CURR, i.NUM_INSTALMENT_VERSION, i.NUM_INSTALMENT_NUMBER,
       i.DAYS_INSTALMENT, i.AMT_INSTALMENT, i.AMT_PAYMENT, i.AMT_PAID_ON_TIME,
       i.FIRST_PAYMENT_DAY, i.LAST_PAYMENT_DAY, i.n_payment_rows,
       CASE WHEN i.AMT_PAYMENT IS NULL THEN 1 ELSE 0 END AS is_unpaid,
       CASE WHEN i.AMT_INSTALMENT <= 0 THEN 1 ELSE 0 END AS scheduled_not_positive,
       CASE WHEN p.SK_ID_PREV IS NULL THEN 0 ELSE 1 END AS previous_loan_found
FROM (
    SELECT SK_ID_PREV, MAX(SK_ID_CURR) AS SK_ID_CURR,
           NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER,
           MAX(DAYS_INSTALMENT) AS DAYS_INSTALMENT,
           MAX(AMT_INSTALMENT) AS AMT_INSTALMENT,
           SUM(AMT_PAYMENT) AS AMT_PAYMENT,
           SUM(CASE WHEN DAYS_ENTRY_PAYMENT <= DAYS_INSTALMENT THEN AMT_PAYMENT ELSE 0 END) AS AMT_PAID_ON_TIME,
           MIN(DAYS_ENTRY_PAYMENT) AS FIRST_PAYMENT_DAY,
           MAX(DAYS_ENTRY_PAYMENT) AS LAST_PAYMENT_DAY,
           COUNT(*) AS n_payment_rows
    FROM raw.installments_payments
    GROUP BY SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
) i
LEFT JOIN raw.previous_application p ON p.SK_ID_PREV = i.SK_ID_PREV
""")

# ---------- Block 3: the other 5 tables (keep every row; blank placeholders; add flags) ----------
build("previous_application", """
CREATE OR REPLACE TABLE clean.previous_application AS
SELECT * REPLACE (
    NULLIF(DAYS_FIRST_DRAWING, 365243) AS DAYS_FIRST_DRAWING,
    NULLIF(DAYS_FIRST_DUE, 365243) AS DAYS_FIRST_DUE,
    NULLIF(DAYS_LAST_DUE_1ST_VERSION, 365243) AS DAYS_LAST_DUE_1ST_VERSION,
    NULLIF(DAYS_LAST_DUE, 365243) AS DAYS_LAST_DUE,
    NULLIF(DAYS_TERMINATION, 365243) AS DAYS_TERMINATION)
FROM (
    SELECT *,
           CASE WHEN DAYS_FIRST_DRAWING = 365243 THEN 1 ELSE 0 END AS days_first_drawing_unknown,
           CASE WHEN DAYS_FIRST_DUE = 365243 THEN 1 ELSE 0 END AS days_first_due_unknown,
           CASE WHEN DAYS_LAST_DUE_1ST_VERSION = 365243 THEN 1 ELSE 0 END AS days_last_due_1st_version_unknown,
           CASE WHEN DAYS_LAST_DUE = 365243 THEN 1 ELSE 0 END AS days_last_due_unknown,
           CASE WHEN DAYS_TERMINATION = 365243 THEN 1 ELSE 0 END AS days_termination_unknown
    FROM raw.previous_application
)
""")

build("bureau", """
CREATE OR REPLACE TABLE clean.bureau AS
SELECT *,
       CASE WHEN AMT_CREDIT_SUM_DEBT < 0 THEN 1 ELSE 0 END AS negative_debt
FROM raw.bureau
""")

build("bureau_balance", """
CREATE OR REPLACE TABLE clean.bureau_balance AS
SELECT b.*,
       CASE WHEN bu.SK_ID_BUREAU IS NULL THEN 0 ELSE 1 END AS bureau_account_found
FROM raw.bureau_balance b
LEFT JOIN raw.bureau bu ON bu.SK_ID_BUREAU = b.SK_ID_BUREAU
""")

build("pos_cash_balance", """
CREATE OR REPLACE TABLE clean.pos_cash_balance AS
SELECT c.*,
       CASE WHEN p.SK_ID_PREV IS NULL THEN 0 ELSE 1 END AS previous_loan_found
FROM raw.pos_cash_balance c
LEFT JOIN raw.previous_application p ON p.SK_ID_PREV = c.SK_ID_PREV
""")

build("credit_card_balance", """
CREATE OR REPLACE TABLE clean.credit_card_balance AS
SELECT c.*,
       CASE WHEN p.SK_ID_PREV IS NULL THEN 0 ELSE 1 END AS previous_loan_found,
       CASE WHEN c.AMT_BALANCE < 0 THEN 1 ELSE 0 END AS negative_balance
FROM raw.credit_card_balance c
LEFT JOIN raw.previous_application p ON p.SK_ID_PREV = c.SK_ID_PREV
""")

# ---------- Checks: every expected number is worked out from raw ----------
print("\n--- Checks ---")
check("application rows = train + test", "SELECT COUNT(*) FROM clean.application_current", raw_count("application_train") + raw_count("application_test"))
check("application: placeholder 365243 left", "SELECT COUNT(*) FROM clean.application_current WHERE DAYS_EMPLOYED = 365243", 0)
check("application: flagged unknown job length", "SELECT SUM(days_employed_unknown) FROM clean.application_current", 64648)
check("application: gender XNA left", "SELECT COUNT(*) FROM clean.application_current WHERE CODE_GENDER = 'XNA'", 0)
check("instalments: one row per instalment", "SELECT COUNT(*) FROM clean.installments_payments",
      con.execute("SELECT COUNT(*) FROM (SELECT DISTINCT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER FROM raw.installments_payments)").fetchone()[0])
check("instalments: total paid same as raw (1 = yes)",
      "SELECT (ABS((SELECT SUM(AMT_PAYMENT) FROM clean.installments_payments) - (SELECT SUM(AMT_PAYMENT) FROM raw.installments_payments)) < 1)::INT", 1)
check("instalments: paid on time never more than total paid", "SELECT COUNT(*) FROM clean.installments_payments WHERE AMT_PAID_ON_TIME > AMT_PAYMENT + 0.01", 0)
check("instalments: unpaid flagged", "SELECT SUM(is_unpaid) FROM clean.installments_payments", 2905)
check("previous_application rows unchanged", "SELECT COUNT(*) FROM clean.previous_application", raw_count("previous_application"))
check("previous_application: placeholder 365243 left",
      """SELECT COUNT(*) FROM clean.previous_application WHERE 365243 IN
         (DAYS_FIRST_DRAWING, DAYS_FIRST_DUE, DAYS_LAST_DUE_1ST_VERSION, DAYS_LAST_DUE, DAYS_TERMINATION)""", 0)
check("previous_application: first-drawing flagged", "SELECT SUM(days_first_drawing_unknown) FROM clean.previous_application", 934444)
check("bureau rows unchanged", "SELECT COUNT(*) FROM clean.bureau", raw_count("bureau"))
check("bureau_balance rows unchanged", "SELECT COUNT(*) FROM clean.bureau_balance", raw_count("bureau_balance"))
check("bureau_balance: rows with no bureau account", "SELECT COUNT(*) - SUM(bureau_account_found) FROM clean.bureau_balance", 3120184)
check("pos_cash rows unchanged", "SELECT COUNT(*) FROM clean.pos_cash_balance", raw_count("pos_cash_balance"))
check("pos_cash: rows with no past loan", "SELECT COUNT(*) - SUM(previous_loan_found) FROM clean.pos_cash_balance", 340561)
check("credit_card rows unchanged", "SELECT COUNT(*) FROM clean.credit_card_balance", raw_count("credit_card_balance"))
check("credit_card: rows with no past loan", "SELECT COUNT(*) - SUM(previous_loan_found) FROM clean.credit_card_balance", 1082816)

# ---------- One real split instalment, before and after ----------
k = con.execute("""
    SELECT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
    FROM raw.installments_payments
    GROUP BY SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER
    HAVING COUNT(*) > 1
    ORDER BY SK_ID_PREV, NUM_INSTALMENT_NUMBER
    LIMIT 1
""").fetchone()
print(f"\nExample instalment (loan {k[0]}, version {k[1]}, number {k[2]})")
print("BEFORE (raw rows):  [due day, scheduled amount, paid day, paid amount]")
for r in con.execute("""SELECT DAYS_INSTALMENT, AMT_INSTALMENT, DAYS_ENTRY_PAYMENT, AMT_PAYMENT
                        FROM raw.installments_payments
                        WHERE SK_ID_PREV=? AND NUM_INSTALMENT_VERSION=? AND NUM_INSTALMENT_NUMBER=?
                        ORDER BY DAYS_ENTRY_PAYMENT""", list(k)).fetchall():
    print("   ", r)
print("AFTER (clean row):  [due day, scheduled, total paid, paid on time, number of payments]")
print("   ", con.execute("""SELECT DAYS_INSTALMENT, AMT_INSTALMENT, AMT_PAYMENT, AMT_PAID_ON_TIME, n_payment_rows
                           FROM clean.installments_payments
                           WHERE SK_ID_PREV=? AND NUM_INSTALMENT_VERSION=? AND NUM_INSTALMENT_NUMBER=?""", list(k)).fetchone())

con.close()
print("\nDone. Raw tables untouched. Clean tables are in the 'clean' section of lending.duckdb.")