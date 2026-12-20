"""
Step 4: re-run the quality checks on the CLEAN tables.
Goal: prove each of the 14 raw failures is now fixed (blanked, merged) or flagged correctly.
Run from the project folder:  python python/data_quality_clean.py
"""
import csv
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
results = []

def run_check(name, sql, expected=0):
    got = con.execute(sql).fetchone()[0]
    status = "PASS" if got == expected else "FAIL"
    results.append((status, name, got, expected))
    print(f"{status}  {name}: got {got:,}, expected {expected:,}")

print("--- 1. Borrowers (was: placeholders, XNA) ---")
run_check("application: duplicate SK_ID_CURR",
          "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM clean.application_current")
run_check("application: DAYS_EMPLOYED = 365243 left",
          "SELECT COUNT(*) FROM clean.application_current WHERE DAYS_EMPLOYED = 365243")
run_check("application: flagged rows that are not blank",
          "SELECT COUNT(*) FROM clean.application_current WHERE days_employed_unknown = 1 AND DAYS_EMPLOYED IS NOT NULL")
run_check("application: CODE_GENDER = XNA left",
          "SELECT COUNT(*) FROM clean.application_current WHERE CODE_GENDER = 'XNA'")
run_check("application: train rows missing TARGET",
          "SELECT COUNT(*) FROM clean.application_current WHERE source_split = 'train' AND TARGET IS NULL")
run_check("application: test rows that have a TARGET",
          "SELECT COUNT(*) FROM clean.application_current WHERE source_split = 'test' AND TARGET IS NOT NULL")

print("--- 2. Instalments (was: split payments, unpaid, odd amounts) ---")
run_check("instalments: extra rows for the same instalment",
          "SELECT COUNT(*) - COUNT(DISTINCT (SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER)) FROM clean.installments_payments")
run_check("instalments: missing payment amount but not flagged unpaid",
          "SELECT COUNT(*) FROM clean.installments_payments WHERE AMT_PAYMENT IS NULL AND is_unpaid = 0")
run_check("instalments: scheduled amount <= 0 but not flagged",
          "SELECT COUNT(*) FROM clean.installments_payments WHERE AMT_INSTALMENT <= 0 AND scheduled_not_positive = 0")
run_check("instalments: borrower ID disagrees with previous_application",
          """SELECT COUNT(*) FROM clean.installments_payments i
             JOIN clean.previous_application p ON p.SK_ID_PREV = i.SK_ID_PREV
             WHERE i.SK_ID_CURR <> p.SK_ID_CURR""")

print("--- 3. Past loans (was: placeholder dates) ---")
run_check("previous_application: 365243 left in any of the 5 date columns",
          """SELECT COUNT(*) FROM clean.previous_application WHERE 365243 IN
             (DAYS_FIRST_DRAWING, DAYS_FIRST_DUE, DAYS_LAST_DUE_1ST_VERSION, DAYS_LAST_DUE, DAYS_TERMINATION)""")
run_check("previous_application: first-drawing flagged but not blank",
          "SELECT COUNT(*) FROM clean.previous_application WHERE days_first_drawing_unknown = 1 AND DAYS_FIRST_DRAWING IS NOT NULL")

print("--- 4. Odd amounts (was: negative balance, negative debt) ---")
run_check("credit_card: negative balance but not flagged",
          "SELECT COUNT(*) FROM clean.credit_card_balance WHERE AMT_BALANCE < 0 AND negative_balance = 0")
run_check("bureau: negative debt but not flagged",
          "SELECT COUNT(*) FROM clean.bureau WHERE AMT_CREDIT_SUM_DEBT < 0 AND negative_debt = 0")

print("--- 5. Orphan links (was: rows with no parent). Flag must match the real join result ---")
run_check("bureau_balance: flag disagrees with join to bureau",
          """SELECT COUNT(*) FROM clean.bureau_balance b
             LEFT JOIN clean.bureau bu ON bu.SK_ID_BUREAU = b.SK_ID_BUREAU
             WHERE (bu.SK_ID_BUREAU IS NULL) <> (b.bureau_account_found = 0)""")
run_check("pos_cash: flag disagrees with join to previous_application",
          """SELECT COUNT(*) FROM clean.pos_cash_balance c
             LEFT JOIN clean.previous_application p ON p.SK_ID_PREV = c.SK_ID_PREV
             WHERE (p.SK_ID_PREV IS NULL) <> (c.previous_loan_found = 0)""")
run_check("credit_card: flag disagrees with join to previous_application",
          """SELECT COUNT(*) FROM clean.credit_card_balance c
             LEFT JOIN clean.previous_application p ON p.SK_ID_PREV = c.SK_ID_PREV
             WHERE (p.SK_ID_PREV IS NULL) <> (c.previous_loan_found = 0)""")
run_check("instalments: flag disagrees with join to previous_application",
          """SELECT COUNT(*) FROM clean.installments_payments i
             LEFT JOIN clean.previous_application p ON p.SK_ID_PREV = i.SK_ID_PREV
             WHERE (p.SK_ID_PREV IS NULL) <> (i.previous_loan_found = 0)""")

print("--- Borrower links (must still be 0 orphans) ---")
for t in ["previous_application", "bureau", "pos_cash_balance", "credit_card_balance", "installments_payments"]:
    run_check(f"{t} -> application: borrowers not found",
              f"""SELECT COUNT(*) FROM clean.{t} x
                  LEFT JOIN clean.application_current a ON a.SK_ID_CURR = x.SK_ID_CURR
                  WHERE a.SK_ID_CURR IS NULL""")

passed = sum(1 for r in results if r[0] == "PASS")
print(f"\n{passed} PASS, {len(results) - passed} FAIL, out of {len(results)} checks")

out = ROOT / "docs" / "data_quality_clean_results.csv"
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["status", "check", "got", "expected"])
    w.writerows(results)
print(f"saved {out.relative_to(ROOT)}")
con.close()