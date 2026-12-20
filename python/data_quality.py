from pathlib import Path
import csv
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)

results = []

def run_check(name, sql, expected=0):
    result = con.execute(sql).fetchone()[0]
    status = "PASS" if result == expected else "FAIL"
    results.append([status, name, result, expected])
    print(f"{status}  {name}: got {result:,}, expected {expected:,}")

def info(name, sql):
    value = con.execute(sql).fetchone()[0]
    results.append(["INFO", name, value, ""])
    print(f"INFO  {name}: {value:,}")

def orphans(name, child, key, parent, parent_key):
    run_check(name, f"""SELECT COUNT(*) FROM {child} c
        WHERE NOT EXISTS (SELECT 1 FROM {parent} p WHERE p.{parent_key} = c.{key})""")

APPS = "(SELECT SK_ID_CURR FROM raw.application_train UNION ALL SELECT SK_ID_CURR FROM raw.application_test)"

print("--- A. Row counts: database vs CSV file ---")
files = {
    "application_train": "application_train.csv", "application_test": "application_test.csv",
    "previous_application": "previous_application.csv", "bureau": "bureau.csv",
    "bureau_balance": "bureau_balance.csv", "pos_cash_balance": "POS_CASH_balance.csv",
    "credit_card_balance": "credit_card_balance.csv", "installments_payments": "installments_payments.csv",
}
for table, csv_file in files.items():
    path = (ROOT / "data" / "raw" / "home_credit" / csv_file).as_posix()
    csv_rows = con.execute(f"SELECT COUNT(*) FROM read_csv('{path}', header=true)").fetchone()[0]
    run_check(f"{table} rows, database vs CSV", f"SELECT COUNT(*) FROM raw.{table}", csv_rows)

print("--- B. Keys: no duplicates ---")
run_check("train: duplicate SK_ID_CURR", "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM raw.application_train")
run_check("test: duplicate SK_ID_CURR", "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM raw.application_test")
run_check("train and test share a borrower", "SELECT COUNT(*) FROM raw.application_test WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM raw.application_train)")
run_check("previous_application: duplicate SK_ID_PREV", "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_PREV) FROM raw.previous_application")
run_check("bureau: duplicate SK_ID_BUREAU", "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_BUREAU) FROM raw.bureau")
run_check("bureau_balance: duplicate (account, month)", "SELECT COUNT(*) - COUNT(DISTINCT (SK_ID_BUREAU, MONTHS_BALANCE)) FROM raw.bureau_balance")
run_check("pos_cash: duplicate (loan, month)", "SELECT COUNT(*) - COUNT(DISTINCT (SK_ID_PREV, MONTHS_BALANCE)) FROM raw.pos_cash_balance")
run_check("credit_card: duplicate (loan, month)", "SELECT COUNT(*) - COUNT(DISTINCT (SK_ID_PREV, MONTHS_BALANCE)) FROM raw.credit_card_balance")
run_check("installments: extra rows for the same instalment", "SELECT COUNT(*) - COUNT(DISTINCT (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER)) FROM raw.installments_payments")

print("--- C. Links between tables (orphans) ---")
orphans("previous_application -> application", "raw.previous_application", "SK_ID_CURR", APPS, "SK_ID_CURR")
orphans("bureau -> application", "raw.bureau", "SK_ID_CURR", APPS, "SK_ID_CURR")
orphans("pos_cash -> application", "raw.pos_cash_balance", "SK_ID_CURR", APPS, "SK_ID_CURR")
orphans("credit_card -> application", "raw.credit_card_balance", "SK_ID_CURR", APPS, "SK_ID_CURR")
orphans("installments -> application", "raw.installments_payments", "SK_ID_CURR", APPS, "SK_ID_CURR")
orphans("bureau_balance -> bureau", "raw.bureau_balance", "SK_ID_BUREAU", "raw.bureau", "SK_ID_BUREAU")
orphans("pos_cash -> previous_application", "raw.pos_cash_balance", "SK_ID_PREV", "raw.previous_application", "SK_ID_PREV")
orphans("credit_card -> previous_application", "raw.credit_card_balance", "SK_ID_PREV", "raw.previous_application", "SK_ID_PREV")
orphans("installments -> previous_application", "raw.installments_payments", "SK_ID_PREV", "raw.previous_application", "SK_ID_PREV")
run_check("installments: borrower ID disagrees with previous_application",
          """SELECT COUNT(*) FROM raw.installments_payments i
             JOIN raw.previous_application p ON p.SK_ID_PREV = i.SK_ID_PREV
             WHERE i.SK_ID_CURR <> p.SK_ID_CURR""")

print("--- D. Missing values ---")
run_check("train: missing SK_ID_CURR", "SELECT COUNT(*) FROM raw.application_train WHERE SK_ID_CURR IS NULL")
run_check("train: missing TARGET", "SELECT COUNT(*) FROM raw.application_train WHERE TARGET IS NULL")
run_check("train: TARGET not 0 or 1", "SELECT COUNT(*) FROM raw.application_train WHERE TARGET NOT IN (0, 1)")
run_check("installments: missing payment amount", "SELECT COUNT(*) FROM raw.installments_payments WHERE AMT_PAYMENT IS NULL")
run_check("installments: missing payment date", "SELECT COUNT(*) FROM raw.installments_payments WHERE DAYS_ENTRY_PAYMENT IS NULL")
cols = [c[0] for c in con.execute("DESCRIBE raw.application_train").fetchall()]
shares = ", ".join(f'AVG(CASE WHEN "{c}" IS NULL THEN 1.0 ELSE 0 END)' for c in cols)
row = con.execute(f"SELECT {shares} FROM raw.application_train").fetchone()
wide = sum(1 for x in row if x > 0.5)
results.append(["INFO", "train: columns more than 50% empty (of 122)", wide, ""])
print(f"INFO  train: columns more than 50% empty: {wide} of {len(cols)}")

print("--- E. Strange values ---")
run_check("train: DAYS_EMPLOYED = 365243 (placeholder)", "SELECT COUNT(*) FROM raw.application_train WHERE DAYS_EMPLOYED = 365243")
run_check("test: DAYS_EMPLOYED = 365243 (placeholder)", "SELECT COUNT(*) FROM raw.application_test WHERE DAYS_EMPLOYED = 365243")
run_check("train: CODE_GENDER = XNA", "SELECT COUNT(*) FROM raw.application_train WHERE CODE_GENDER = 'XNA'")
run_check("train: income zero or negative", "SELECT COUNT(*) FROM raw.application_train WHERE AMT_INCOME_TOTAL <= 0")
run_check("train: loan amount zero or negative", "SELECT COUNT(*) FROM raw.application_train WHERE AMT_CREDIT <= 0")
run_check("train: DAYS_BIRTH not negative", "SELECT COUNT(*) FROM raw.application_train WHERE DAYS_BIRTH >= 0")
run_check("previous_application: DAYS_FIRST_DRAWING = 365243", "SELECT COUNT(*) FROM raw.previous_application WHERE DAYS_FIRST_DRAWING = 365243")
run_check("installments: scheduled amount zero or negative", "SELECT COUNT(*) FROM raw.installments_payments WHERE AMT_INSTALMENT <= 0")
run_check("installments: negative payment", "SELECT COUNT(*) FROM raw.installments_payments WHERE AMT_PAYMENT < 0")
run_check("credit_card: negative balance", "SELECT COUNT(*) FROM raw.credit_card_balance WHERE AMT_BALANCE < 0")
run_check("bureau: negative debt", "SELECT COUNT(*) FROM raw.bureau WHERE AMT_CREDIT_SUM_DEBT < 0")

print("--- F. Unexpected category values ---")
run_check("train: CODE_GENDER not F, M or XNA", "SELECT COUNT(*) FROM raw.application_train WHERE CODE_GENDER NOT IN ('F', 'M', 'XNA')")
run_check("train: contract type unexpected", "SELECT COUNT(*) FROM raw.application_train WHERE NAME_CONTRACT_TYPE NOT IN ('Cash loans', 'Revolving loans')")
run_check("bureau: CREDIT_ACTIVE unexpected", "SELECT COUNT(*) FROM raw.bureau WHERE CREDIT_ACTIVE NOT IN ('Active', 'Closed', 'Sold', 'Bad debt')")
run_check("bureau_balance: STATUS unexpected", "SELECT COUNT(*) FROM raw.bureau_balance WHERE STATUS NOT IN ('C', 'X', '0', '1', '2', '3', '4', '5')")
run_check("previous_application: status unexpected", "SELECT COUNT(*) FROM raw.previous_application WHERE NAME_CONTRACT_STATUS NOT IN ('Approved', 'Refused', 'Canceled', 'Unused offer')")

print("--- G. Dates and months ---")
run_check("bureau_balance: month after application", "SELECT COUNT(*) FROM raw.bureau_balance WHERE MONTHS_BALANCE > 0")
run_check("pos_cash: month after application", "SELECT COUNT(*) FROM raw.pos_cash_balance WHERE MONTHS_BALANCE > 0")
run_check("credit_card: month after application", "SELECT COUNT(*) FROM raw.credit_card_balance WHERE MONTHS_BALANCE > 0")
run_check("installments: paid after application", "SELECT COUNT(*) FROM raw.installments_payments WHERE DAYS_ENTRY_PAYMENT > 0")
info("installments: paid later than due date", "SELECT COUNT(*) FROM raw.installments_payments WHERE DAYS_ENTRY_PAYMENT > DAYS_INSTALMENT")

with open(ROOT / "docs" / "data_quality_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["status", "check", "got", "expected"])
    writer.writerows(results)
print("saved docs/data_quality_results.csv")