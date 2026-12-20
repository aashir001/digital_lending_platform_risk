"""
Step 5: borrower features. ONE row per borrower (SK_ID_CURR) for each history table.
Block A: instalment behaviour (late, short, unpaid, money paid) over 4 time windows.
Block B: past Home Credit applications (how many, approved, refused, cancelled, loan sizes) over 4 time windows.
Block C: loans from OTHER lenders, as reported by the credit bureau (how many, active, overdue, debt) over 4 time windows.
Block D: monthly late-payment history of those outside loans (bureau_balance), over 4 month windows.
Block E: our own POS and cash loans, monthly days past due (pos_cash_balance), over 4 month windows.
Block F: our own credit cards, monthly balance, limit use and missed minimum payments (credit_card_balance), over 4 month windows.
Block G: ratios and cleaned-up fields from the current application itself (affordability, age, work history, external scores).
Reads the 'clean' tables, writes to the 'analytical' section. Raw and clean are never changed.
Run from the project folder:  python python/feature_engineering.py
"""
import time
from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"))   # read-write
con.execute("CREATE SCHEMA IF NOT EXISTS analytical")

def check(name, sql, expected):
    got = con.execute(sql).fetchone()[0]
    print(("PASS" if got == expected else "FAIL"), f" {name}: got {got:,}, expected {expected:,}")

# Time windows, counted back from the application day (day 0). 3m = 90 days, 6m = 180, 12m = 365.
WINDOWS = {"all": None, "12m": 365, "6m": 180, "3m": 90}

# ---------------- Block A: instalment features ----------------
# 9 measures for every window. The SQL is written once and repeated by this loop.
pieces = []
for w, days in WINDOWS.items():
    cond = "TRUE" if days is None else f"DAYS_INSTALMENT >= -{days}"
    pieces += [
        # counts
        f"COUNT(*) FILTER (WHERE {cond}) AS inst_n_{w}",
        f"COALESCE(SUM(is_late) FILTER (WHERE {cond}), 0) AS inst_n_late_{w}",
        f"COALESCE(SUM(is_short) FILTER (WHERE {cond}), 0) AS inst_n_short_{w}",
        f"COALESCE(SUM(is_unpaid) FILTER (WHERE {cond}), 0) AS inst_n_unpaid_{w}",
        # share of instalments that were late (blank if the borrower has no instalments in the window)
        f"SUM(is_late) FILTER (WHERE {cond}) / NULLIF(COUNT(*) FILTER (WHERE {cond}), 0) AS inst_pct_late_{w}",
        # how late
        f"AVG(days_late) FILTER (WHERE {cond}) AS inst_avg_days_late_{w}",
        f"MAX(days_late) FILTER (WHERE {cond}) AS inst_max_days_late_{w}",
        # money: share of the scheduled amount that was actually paid, and money not in by the due day on late instalments
        f"SUM(paid_amt) FILTER (WHERE {cond}) / NULLIF(SUM(scheduled_amt) FILTER (WHERE {cond}), 0) AS inst_paid_ratio_{w}",
        f"COALESCE(SUM(amt_late) FILTER (WHERE {cond}), 0) AS inst_amt_late_{w}",
    ]
select_list = ",\n       ".join(pieces)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_installments AS
WITH per_instalment AS (
    SELECT SK_ID_CURR, DAYS_INSTALMENT, is_unpaid,
           -- late: some money arrived, but less than the full amount by the due day (gaps under 1 unit ignored)
           CASE WHEN is_unpaid = 0 AND AMT_PAID_ON_TIME < AMT_INSTALMENT - 1 THEN 1 ELSE 0 END AS is_late,
           -- short: even counting late payments, the full amount was never paid
           CASE WHEN is_unpaid = 0 AND AMT_PAYMENT < AMT_INSTALMENT - 1 THEN 1 ELSE 0 END AS is_short,
           -- days late: last payment day minus due day, never below 0; blank if nothing was paid
           CASE WHEN is_unpaid = 0 THEN GREATEST(LAST_PAYMENT_DAY - DAYS_INSTALMENT, 0) END AS days_late,
           -- money columns use only instalments with a positive scheduled amount
           CASE WHEN scheduled_not_positive = 0 THEN AMT_INSTALMENT ELSE 0 END AS scheduled_amt,
           CASE WHEN scheduled_not_positive = 0 THEN COALESCE(AMT_PAYMENT, 0) ELSE 0 END AS paid_amt,
           -- amount late: on a late instalment, the part not in by the due day
           CASE WHEN is_unpaid = 0 AND AMT_PAID_ON_TIME < AMT_INSTALMENT - 1
                THEN AMT_INSTALMENT - AMT_PAID_ON_TIME ELSE 0 END AS amt_late
    FROM clean.installments_payments
)
SELECT SK_ID_CURR,
       {select_list}
FROM per_instalment
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_installments").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_installments LIMIT 0").description) - 1
print(f"built analytical.feat_installments: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

# ---------------- Checks (expected numbers come from a different route) ----------------
print("\n--- Checks ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_installments", 0)
check("borrowers = distinct borrowers in clean instalments",
      "SELECT COUNT(*) FROM analytical.feat_installments",
      con.execute("SELECT COUNT(DISTINCT SK_ID_CURR) FROM clean.installments_payments").fetchone()[0])
check("all instalments counted (sum of inst_n_all = rows in clean table)",
      "SELECT SUM(inst_n_all) FROM analytical.feat_installments",
      con.execute("SELECT COUNT(*) FROM clean.installments_payments").fetchone()[0])
check("unpaid total = 2,905", "SELECT SUM(inst_n_unpaid_all) FROM analytical.feat_installments", 2905)
check("late total = direct count from clean table",
      "SELECT SUM(inst_n_late_all) FROM analytical.feat_installments",
      con.execute("SELECT COUNT(*) FROM clean.installments_payments WHERE is_unpaid = 0 AND AMT_PAID_ON_TIME < AMT_INSTALMENT - 1").fetchone()[0])
check("amount late total = direct sum from clean table (1 = yes)",
      "SELECT (ABS((SELECT SUM(inst_amt_late_all) FROM analytical.feat_installments) - (SELECT SUM(AMT_INSTALMENT - AMT_PAID_ON_TIME) FROM clean.installments_payments WHERE is_unpaid = 0 AND AMT_PAID_ON_TIME < AMT_INSTALMENT - 1)) < 1)::INT", 1)
check("windows nest (3m <= 6m <= 12m <= all), violations",
      "SELECT COUNT(*) FROM analytical.feat_installments WHERE NOT (inst_n_3m <= inst_n_6m AND inst_n_6m <= inst_n_12m AND inst_n_12m <= inst_n_all)", 0)
check("late never above total, violations",
      "SELECT COUNT(*) FROM analytical.feat_installments WHERE inst_n_late_all > inst_n_all", 0)
check("pct_late outside 0..1, violations",
      "SELECT COUNT(*) FROM analytical.feat_installments WHERE inst_pct_late_all < 0 OR inst_pct_late_all > 1", 0)
check("paid ratio or amount late below 0, violations",
      "SELECT COUNT(*) FROM analytical.feat_installments WHERE inst_paid_ratio_all < 0 OR inst_amt_late_all < 0", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_installments f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)

# ---------------- Look at one borrower ----------------
row = con.execute("""
    SELECT SK_ID_CURR, inst_n_all, inst_n_late_all, inst_pct_late_all,
           inst_avg_days_late_all, inst_max_days_late_all, inst_paid_ratio_all, inst_amt_late_all
    FROM analytical.feat_installments
    WHERE inst_n_all BETWEEN 30 AND 60 AND inst_n_late_all BETWEEN 5 AND 15
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, instalments, late, share late, avg days late, max days late, paid ratio, amount late]")
print("   ", row)

# ---------------- Block B: past application features ----------------
# One row per past Home Credit application. Windows use DAYS_DECISION (day the decision was made; -1 = yesterday).
pieces_b = []
for w, days in WINDOWS.items():
    cond = "TRUE" if days is None else f"DAYS_DECISION >= -{days}"
    pieces_b += [
        f"COUNT(*) FILTER (WHERE {cond}) AS prev_n_{w}",
        f"COALESCE(SUM(is_approved) FILTER (WHERE {cond}), 0) AS prev_n_approved_{w}",
        f"COALESCE(SUM(is_refused) FILTER (WHERE {cond}), 0) AS prev_n_refused_{w}",
        f"COALESCE(SUM(is_canceled) FILTER (WHERE {cond}), 0) AS prev_n_canceled_{w}",
        f"SUM(is_refused) FILTER (WHERE {cond}) / NULLIF(COUNT(*) FILTER (WHERE {cond}), 0) AS prev_pct_refused_{w}",
        f"AVG(AMT_CREDIT) FILTER (WHERE {cond} AND is_approved = 1) AS prev_avg_credit_approved_{w}",
        f"MAX(AMT_CREDIT) FILTER (WHERE {cond} AND is_approved = 1) AS prev_max_credit_approved_{w}",
    ]
# A few features that only make sense over the whole history
pieces_b += [
    "-MAX(DAYS_DECISION) AS prev_days_since_last_application",
    "-MAX(DAYS_DECISION) FILTER (WHERE is_refused = 1) AS prev_days_since_last_refusal",
    "COUNT(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Cash loans') AS prev_n_cash_loans",
    "COUNT(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Consumer loans') AS prev_n_consumer_loans",
    "COUNT(*) FILTER (WHERE NAME_CONTRACT_TYPE = 'Revolving loans') AS prev_n_revolving_loans",
]
select_list_b = ",\n       ".join(pieces_b)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_previous_application AS
WITH per_application AS (
    SELECT SK_ID_CURR, DAYS_DECISION, AMT_CREDIT, NAME_CONTRACT_TYPE,
           CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1 ELSE 0 END AS is_approved,
           CASE WHEN NAME_CONTRACT_STATUS = 'Refused' THEN 1 ELSE 0 END AS is_refused,
           CASE WHEN NAME_CONTRACT_STATUS = 'Canceled' THEN 1 ELSE 0 END AS is_canceled
    FROM clean.previous_application
)
SELECT SK_ID_CURR,
       {select_list_b}
FROM per_application
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_previous_application").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_previous_application LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_previous_application: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block B ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_previous_application", 0)
check("borrowers = distinct borrowers in clean previous_application",
      "SELECT COUNT(*) FROM analytical.feat_previous_application",
      con.execute("SELECT COUNT(DISTINCT SK_ID_CURR) FROM clean.previous_application").fetchone()[0])
check("all past applications counted",
      "SELECT SUM(prev_n_all) FROM analytical.feat_previous_application",
      con.execute("SELECT COUNT(*) FROM clean.previous_application").fetchone()[0])
for status, col in [("Approved", "prev_n_approved_all"), ("Refused", "prev_n_refused_all"), ("Canceled", "prev_n_canceled_all")]:
    check(f"{status} total = direct count from clean table",
          f"SELECT SUM({col}) FROM analytical.feat_previous_application",
          con.execute(f"SELECT COUNT(*) FROM clean.previous_application WHERE NAME_CONTRACT_STATUS = '{status}'").fetchone()[0])
check("windows nest (3m <= 6m <= 12m <= all), violations",
      "SELECT COUNT(*) FROM analytical.feat_previous_application WHERE NOT (prev_n_3m <= prev_n_6m AND prev_n_6m <= prev_n_12m AND prev_n_12m <= prev_n_all)", 0)
check("approved + refused + canceled above total, violations",
      "SELECT COUNT(*) FROM analytical.feat_previous_application WHERE prev_n_approved_all + prev_n_refused_all + prev_n_canceled_all > prev_n_all", 0)
check("contract types above total, violations",
      "SELECT COUNT(*) FROM analytical.feat_previous_application WHERE prev_n_cash_loans + prev_n_consumer_loans + prev_n_revolving_loans > prev_n_all", 0)
check("pct_refused outside 0..1, violations",
      "SELECT COUNT(*) FROM analytical.feat_previous_application WHERE prev_pct_refused_all < 0 OR prev_pct_refused_all > 1", 0)
check("days since last application below 1, violations",
      "SELECT COUNT(*) FROM analytical.feat_previous_application WHERE prev_days_since_last_application < 1", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_previous_application f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)

row = con.execute("""
    SELECT SK_ID_CURR, prev_n_all, prev_n_approved_all, prev_n_refused_all, prev_pct_refused_all,
           prev_avg_credit_approved_all, prev_days_since_last_application
    FROM analytical.feat_previous_application
    WHERE prev_n_all BETWEEN 6 AND 12 AND prev_n_refused_all BETWEEN 2 AND 5
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, past applications, approved, refused, share refused, avg approved credit, days since last application]")
print("   ", row)

# ---------------- Block C: credit bureau features (loans from other lenders) ----------------
# One row per outside loan. Windows use DAYS_CREDIT (day the outside loan was taken; 0 = application day).
pieces_c = []
for w, days in WINDOWS.items():
    cond = "TRUE" if days is None else f"DAYS_CREDIT >= -{days}"
    pieces_c += [
        f"COUNT(*) FILTER (WHERE {cond}) AS bureau_n_{w}",
        f"COALESCE(SUM(is_active) FILTER (WHERE {cond}), 0) AS bureau_n_active_{w}",
        f"COALESCE(SUM(is_overdue) FILTER (WHERE {cond}), 0) AS bureau_n_overdue_{w}",
        f"SUM(AMT_CREDIT_SUM) FILTER (WHERE {cond}) AS bureau_sum_credit_{w}",
        f"SUM(debt) FILTER (WHERE {cond} AND is_active = 1) AS bureau_sum_debt_active_{w}",
        f"SUM(debt) FILTER (WHERE {cond} AND is_active = 1) / NULLIF(SUM(AMT_CREDIT_SUM) FILTER (WHERE {cond} AND is_active = 1), 0) AS bureau_debt_ratio_active_{w}",
    ]
# Whole-history features
pieces_c += [
    "COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Bad debt') AS bureau_n_bad_debt",
    "COUNT(*) FILTER (WHERE CREDIT_ACTIVE = 'Sold') AS bureau_n_sold",
    "MAX(AMT_CREDIT_MAX_OVERDUE) AS bureau_max_overdue_amt",
    "COALESCE(SUM(is_prolonged), 0) AS bureau_n_prolonged",
    "-MAX(DAYS_CREDIT) AS bureau_days_since_last_loan",
    "COUNT(DISTINCT CREDIT_TYPE) AS bureau_n_credit_types",
]
select_list_c = ",\n       ".join(pieces_c)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_bureau AS
WITH per_loan AS (
    SELECT SK_ID_CURR, DAYS_CREDIT, CREDIT_ACTIVE, CREDIT_TYPE, AMT_CREDIT_SUM, AMT_CREDIT_MAX_OVERDUE,
           CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END AS is_active,
           -- overdue: some amount is overdue right now
           CASE WHEN AMT_CREDIT_SUM_OVERDUE > 0 THEN 1 ELSE 0 END AS is_overdue,
           -- prolonged: the loan was extended at least once
           CASE WHEN CNT_CREDIT_PROLONG > 0 THEN 1 ELSE 0 END AS is_prolonged,
           -- debt: current debt, left blank where it was negative (flagged in the clean layer)
           CASE WHEN negative_debt = 0 THEN AMT_CREDIT_SUM_DEBT END AS debt
    FROM clean.bureau
)
SELECT SK_ID_CURR,
       {select_list_c}
FROM per_loan
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_bureau").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_bureau LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_bureau: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block C ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_bureau", 0)
check("borrowers = distinct borrowers in clean bureau",
      "SELECT COUNT(*) FROM analytical.feat_bureau",
      con.execute("SELECT COUNT(DISTINCT SK_ID_CURR) FROM clean.bureau").fetchone()[0])
check("all outside loans counted",
      "SELECT SUM(bureau_n_all) FROM analytical.feat_bureau",
      con.execute("SELECT COUNT(*) FROM clean.bureau").fetchone()[0])
check("Active total = direct count from clean table",
      "SELECT SUM(bureau_n_active_all) FROM analytical.feat_bureau",
      con.execute("SELECT COUNT(*) FROM clean.bureau WHERE CREDIT_ACTIVE = 'Active'").fetchone()[0])
check("Bad debt total = direct count from clean table",
      "SELECT SUM(bureau_n_bad_debt) FROM analytical.feat_bureau",
      con.execute("SELECT COUNT(*) FROM clean.bureau WHERE CREDIT_ACTIVE = 'Bad debt'").fetchone()[0])
check("overdue total = direct count from clean table",
      "SELECT SUM(bureau_n_overdue_all) FROM analytical.feat_bureau",
      con.execute("SELECT COUNT(*) FROM clean.bureau WHERE AMT_CREDIT_SUM_OVERDUE > 0").fetchone()[0])
check("windows nest (3m <= 6m <= 12m <= all), violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau WHERE NOT (bureau_n_3m <= bureau_n_6m AND bureau_n_6m <= bureau_n_12m AND bureau_n_12m <= bureau_n_all)", 0)
check("active or overdue above total, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau WHERE bureau_n_active_all > bureau_n_all OR bureau_n_overdue_all > bureau_n_all", 0)
check("debt below 0, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau WHERE bureau_sum_debt_active_all < 0 OR bureau_debt_ratio_active_all < 0", 0)
check("days since last loan below 0, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau WHERE bureau_days_since_last_loan < 0", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_bureau f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)

row = con.execute("""
    SELECT SK_ID_CURR, bureau_n_all, bureau_n_active_all, bureau_n_overdue_all,
           bureau_sum_credit_all, bureau_sum_debt_active_all, bureau_debt_ratio_active_all, bureau_days_since_last_loan
    FROM analytical.feat_bureau
    WHERE bureau_n_all BETWEEN 5 AND 10 AND bureau_n_active_all BETWEEN 2 AND 4 AND bureau_debt_ratio_active_all IS NOT NULL
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, outside loans, active, overdue, total credit, active debt, debt ratio, days since last loan]")
print("   ", row)

# ---------------- Block D: credit bureau monthly history (bureau_balance) ----------------
# bureau_balance has one row per outside loan per month and NO borrower ID, so it reaches the borrower through clean.bureau.
# The INNER JOIN drops the orphan rows (bureau_account_found = 0), which cannot be linked to anyone.
# Windows are in MONTHS here (MONTHS_BALANCE: 0 = application month, -1 = one month before, ...).
# STATUS: 0 = on time, 1 = up to 30 days late, 2 = 31-60, 3 = 61-90, 4 = 91-120, 5 = 120+ or sold/written off, C = closed, X = unknown.
WINDOWS_M = {"all": None, "12m": 12, "6m": 6, "3m": 3}
pieces_d = []
for w, months in WINDOWS_M.items():
    cond = "TRUE" if months is None else f"MONTHS_BALANCE >= -{months}"
    pieces_d += [
        f"COUNT(*) FILTER (WHERE {cond}) AS bbal_n_months_{w}",
        f"COALESCE(SUM(is_late) FILTER (WHERE {cond}), 0) AS bbal_n_late_{w}",
        f"COALESCE(SUM(is_severe) FILTER (WHERE {cond}), 0) AS bbal_n_severe_{w}",
        # share of OPEN, KNOWN months that were late (closed and unknown months are not in the denominator)
        f"SUM(is_late) FILTER (WHERE {cond}) / NULLIF(SUM(is_open_known) FILTER (WHERE {cond}), 0) AS bbal_pct_late_{w}",
        f"MAX(status_num) FILTER (WHERE {cond}) AS bbal_worst_status_{w}",
    ]
# Whole-history features
pieces_d += [
    "COUNT(DISTINCT SK_ID_BUREAU) AS bbal_n_loans",
    "COUNT(DISTINCT SK_ID_BUREAU) FILTER (WHERE is_late = 1) AS bbal_n_loans_ever_late",
    "-MAX(MONTHS_BALANCE) FILTER (WHERE is_late = 1) AS bbal_months_since_last_late",
]
select_list_d = ",\n       ".join(pieces_d)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_bureau_balance AS
WITH per_month AS (
    SELECT b.SK_ID_CURR, bb.SK_ID_BUREAU, bb.MONTHS_BALANCE,
           -- late: status 1 to 5 (at least 1 day past due)
           CASE WHEN bb.STATUS IN ('1','2','3','4','5') THEN 1 ELSE 0 END AS is_late,
           -- severe: status 3 to 5 (more than 60 days past due)
           CASE WHEN bb.STATUS IN ('3','4','5') THEN 1 ELSE 0 END AS is_severe,
           -- open and known: the loan was open and its status is known (0 to 5)
           CASE WHEN bb.STATUS IN ('0','1','2','3','4','5') THEN 1 ELSE 0 END AS is_open_known,
           -- status as a number; 'C' and 'X' become blank
           TRY_CAST(bb.STATUS AS INTEGER) AS status_num
    FROM clean.bureau_balance bb
    JOIN clean.bureau b ON b.SK_ID_BUREAU = bb.SK_ID_BUREAU
)
SELECT SK_ID_CURR,
       {select_list_d}
FROM per_month
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_bureau_balance").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_bureau_balance LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_bureau_balance: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block D ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_bureau_balance", 0)
check("join keeps exactly the rows flagged as found (orphans excluded)",
      "SELECT SUM(bbal_n_months_all) FROM analytical.feat_bureau_balance",
      con.execute("SELECT COUNT(*) FROM clean.bureau_balance WHERE bureau_account_found = 1").fetchone()[0])
check("borrowers = distinct borrowers reachable through bureau",
      "SELECT COUNT(*) FROM analytical.feat_bureau_balance",
      con.execute("""SELECT COUNT(DISTINCT b.SK_ID_CURR) FROM clean.bureau_balance bb
                     JOIN clean.bureau b ON b.SK_ID_BUREAU = bb.SK_ID_BUREAU""").fetchone()[0])
check("late months total = direct count (status 1 to 5, found)",
      "SELECT SUM(bbal_n_late_all) FROM analytical.feat_bureau_balance",
      con.execute("SELECT COUNT(*) FROM clean.bureau_balance WHERE bureau_account_found = 1 AND STATUS IN ('1','2','3','4','5')").fetchone()[0])
check("severe months total = direct count (status 3 to 5, found)",
      "SELECT SUM(bbal_n_severe_all) FROM analytical.feat_bureau_balance",
      con.execute("SELECT COUNT(*) FROM clean.bureau_balance WHERE bureau_account_found = 1 AND STATUS IN ('3','4','5')").fetchone()[0])
check("windows nest (3m <= 6m <= 12m <= all), violations",
      """SELECT COUNT(*) FROM analytical.feat_bureau_balance
         WHERE NOT (bbal_n_months_3m <= bbal_n_months_6m AND bbal_n_months_6m <= bbal_n_months_12m AND bbal_n_months_12m <= bbal_n_months_all
                AND bbal_n_late_3m <= bbal_n_late_6m AND bbal_n_late_6m <= bbal_n_late_12m AND bbal_n_late_12m <= bbal_n_late_all)""", 0)
check("severe above late, or late above months, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau_balance WHERE bbal_n_severe_all > bbal_n_late_all OR bbal_n_late_all > bbal_n_months_all", 0)
check("share late outside 0 to 1, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau_balance WHERE bbal_pct_late_all < 0 OR bbal_pct_late_all > 1", 0)
check("worst status outside 0 to 5, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau_balance WHERE bbal_worst_status_all < 0 OR bbal_worst_status_all > 5", 0)
check("loans ever late above loans with history, violations",
      "SELECT COUNT(*) FROM analytical.feat_bureau_balance WHERE bbal_n_loans_ever_late > bbal_n_loans", 0)
check("months since last late: blank exactly when no late month, violations",
      """SELECT COUNT(*) FROM analytical.feat_bureau_balance
         WHERE (bbal_n_late_all = 0) <> (bbal_months_since_last_late IS NULL) OR bbal_months_since_last_late < 0""", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_bureau_balance f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)

row = con.execute("""
    SELECT SK_ID_CURR, bbal_n_loans, bbal_n_months_all, bbal_n_late_all, bbal_n_severe_all,
           bbal_pct_late_all, bbal_worst_status_all, bbal_months_since_last_late
    FROM analytical.feat_bureau_balance
    WHERE bbal_n_loans BETWEEN 3 AND 6 AND bbal_n_late_all BETWEEN 2 AND 8
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, outside loans with history, months, late months, severe months, share late, worst status, months since last late]")
print("   ", row)

# ---------------- Block E: POS and cash loans, monthly snapshots (pos_cash_balance) ----------------
# One row per past POS/cash loan per month, with days past due. It carries SK_ID_CURR directly, so no join is needed.
# Rows whose loan is missing from previous_application (previous_loan_found = 0) are KEPT: they still belong to a borrower.
# Windows are in months (MONTHS_BALANCE: -1 = the latest monthly snapshot, -2 = the month before, ...).
# SK_DPD = days past due in the month. SK_DPD_DEF = the same, but ignores small overdue amounts (a tolerance set by the data owner).
pieces_e = []
for w, months in WINDOWS_M.items():
    cond = "TRUE" if months is None else f"MONTHS_BALANCE >= -{months}"
    pieces_e += [
        f"COUNT(*) FILTER (WHERE {cond}) AS pos_n_months_{w}",
        f"COALESCE(SUM(is_dpd) FILTER (WHERE {cond}), 0) AS pos_n_dpd_{w}",
        f"COALESCE(SUM(is_dpd_def) FILTER (WHERE {cond}), 0) AS pos_n_dpd_def_{w}",
        # share of loan-months with any days past due (blank if no months in the window)
        f"SUM(is_dpd) FILTER (WHERE {cond}) / NULLIF(COUNT(*) FILTER (WHERE {cond}), 0) AS pos_pct_dpd_{w}",
        f"MAX(SK_DPD) FILTER (WHERE {cond}) AS pos_max_dpd_{w}",
    ]
# Whole-history features
pieces_e += [
    "COUNT(DISTINCT SK_ID_PREV) AS pos_n_loans",
    "COUNT(DISTINCT SK_ID_PREV) FILTER (WHERE is_dpd = 1) AS pos_n_loans_ever_dpd",
    "COUNT(DISTINCT SK_ID_PREV) FILTER (WHERE NAME_CONTRACT_STATUS = 'Completed') AS pos_n_loans_completed",
    "-MAX(MONTHS_BALANCE) FILTER (WHERE is_dpd = 1) AS pos_months_since_last_dpd",
]
select_list_e = ",\n       ".join(pieces_e)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_pos_cash AS
WITH per_month AS (
    SELECT SK_ID_CURR, SK_ID_PREV, MONTHS_BALANCE, SK_DPD, NAME_CONTRACT_STATUS,
           -- dpd: at least one day past due in the month
           CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END AS is_dpd,
           -- dpd_def: past due even after the tolerance for small amounts
           CASE WHEN SK_DPD_DEF > 0 THEN 1 ELSE 0 END AS is_dpd_def
    FROM clean.pos_cash_balance
)
SELECT SK_ID_CURR,
       {select_list_e}
FROM per_month
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_pos_cash").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_pos_cash LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_pos_cash: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block E ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_pos_cash", 0)
check("borrowers = distinct borrowers in clean pos_cash_balance",
      "SELECT COUNT(*) FROM analytical.feat_pos_cash",
      con.execute("SELECT COUNT(DISTINCT SK_ID_CURR) FROM clean.pos_cash_balance").fetchone()[0])
check("all loan-months counted",
      "SELECT SUM(pos_n_months_all) FROM analytical.feat_pos_cash",
      con.execute("SELECT COUNT(*) FROM clean.pos_cash_balance").fetchone()[0])
check("months with days past due = direct count",
      "SELECT SUM(pos_n_dpd_all) FROM analytical.feat_pos_cash",
      con.execute("SELECT COUNT(*) FROM clean.pos_cash_balance WHERE SK_DPD > 0").fetchone()[0])
check("months past due with tolerance = direct count",
      "SELECT SUM(pos_n_dpd_def_all) FROM analytical.feat_pos_cash",
      con.execute("SELECT COUNT(*) FROM clean.pos_cash_balance WHERE SK_DPD_DEF > 0").fetchone()[0])
check("loans counted = distinct loans in clean table",
      "SELECT SUM(pos_n_loans) FROM analytical.feat_pos_cash",
      con.execute("SELECT COUNT(DISTINCT SK_ID_PREV) FROM clean.pos_cash_balance").fetchone()[0])
check("windows nest (3m <= 6m <= 12m <= all), violations",
      """SELECT COUNT(*) FROM analytical.feat_pos_cash
         WHERE NOT (pos_n_months_3m <= pos_n_months_6m AND pos_n_months_6m <= pos_n_months_12m AND pos_n_months_12m <= pos_n_months_all
                AND pos_n_dpd_3m <= pos_n_dpd_6m AND pos_n_dpd_6m <= pos_n_dpd_12m AND pos_n_dpd_12m <= pos_n_dpd_all)""", 0)
check("tolerance months above dpd months, or dpd months above months, violations",
      "SELECT COUNT(*) FROM analytical.feat_pos_cash WHERE pos_n_dpd_def_all > pos_n_dpd_all OR pos_n_dpd_all > pos_n_months_all", 0)
check("share past due outside 0 to 1, violations",
      "SELECT COUNT(*) FROM analytical.feat_pos_cash WHERE pos_pct_dpd_all < 0 OR pos_pct_dpd_all > 1", 0)
check("max days past due below 0, violations",
      "SELECT COUNT(*) FROM analytical.feat_pos_cash WHERE pos_max_dpd_all < 0", 0)
check("loans ever past due above loans, violations",
      "SELECT COUNT(*) FROM analytical.feat_pos_cash WHERE pos_n_loans_ever_dpd > pos_n_loans OR pos_n_loans_completed > pos_n_loans", 0)
check("months since last past due: blank exactly when no past-due month, violations",
      """SELECT COUNT(*) FROM analytical.feat_pos_cash
         WHERE (pos_n_dpd_all = 0) <> (pos_months_since_last_dpd IS NULL) OR pos_months_since_last_dpd < 1""", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_pos_cash f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)

row = con.execute("""
    SELECT SK_ID_CURR, pos_n_loans, pos_n_months_all, pos_n_dpd_all, pos_n_dpd_def_all,
           pos_pct_dpd_all, pos_max_dpd_all, pos_months_since_last_dpd
    FROM analytical.feat_pos_cash
    WHERE pos_n_loans BETWEEN 2 AND 5 AND pos_n_dpd_all BETWEEN 1 AND 6
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, POS/cash loans, loan-months, months past due, months past due (tolerance), share past due, max days past due, months since last past due]")
print("   ", row)

# ---------------- Block F: credit card monthly balances (credit_card_balance) ----------------
# One row per past Home Credit credit card per month. Carries SK_ID_CURR directly, so no join is needed.
# Rows whose card is missing from previous_application are KEPT (they still belong to a borrower), as in Blocks A and E.
# Windows are in months (MONTHS_BALANCE: -1 = latest snapshot).
pieces_f = []
for w, months in WINDOWS_M.items():
    cond = "TRUE" if months is None else f"MONTHS_BALANCE >= -{months}"
    pieces_f += [
        f"COUNT(*) FILTER (WHERE {cond}) AS cc_n_months_{w}",
        f"COALESCE(SUM(is_dpd) FILTER (WHERE {cond}), 0) AS cc_n_dpd_{w}",
        f"COALESCE(SUM(is_min_missed) FILTER (WHERE {cond}), 0) AS cc_n_min_missed_{w}",
        f"COALESCE(SUM(is_over_limit) FILTER (WHERE {cond}), 0) AS cc_n_over_limit_{w}",
        # utilisation = balance / limit, per month; the average and the worst month in the window (blank if no usable month)
        f"AVG(utilisation) FILTER (WHERE {cond}) AS cc_avg_util_{w}",
        f"MAX(utilisation) FILTER (WHERE {cond}) AS cc_max_util_{w}",
    ]
# Whole-history features
pieces_f += [
    "COUNT(DISTINCT SK_ID_PREV) AS cc_n_cards",
    "MAX(SK_DPD) AS cc_max_dpd",
    "-MAX(MONTHS_BALANCE) FILTER (WHERE is_dpd = 1) AS cc_months_since_last_dpd",
    # share of card spending taken out as ATM cash (blank if the borrower never spent anything)
    "SUM(atm_drawn) / NULLIF(SUM(AMT_DRAWINGS_CURRENT), 0) AS cc_atm_share",
]
select_list_f = ",\n       ".join(pieces_f)

t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_credit_card AS
WITH per_month AS (
    SELECT SK_ID_CURR, SK_ID_PREV, MONTHS_BALANCE, SK_DPD, AMT_DRAWINGS_CURRENT,
           CASE WHEN SK_DPD > 0 THEN 1 ELSE 0 END AS is_dpd,
           -- paid less than the minimum due that month (1-unit rounding tolerance, my judgement call); blank payment or minimum counts as 0
           CASE WHEN AMT_PAYMENT_CURRENT < AMT_INST_MIN_REGULARITY - 1 THEN 1 ELSE 0 END AS is_min_missed,
           -- balance above the card limit (only where a limit exists)
           CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 AND AMT_BALANCE > AMT_CREDIT_LIMIT_ACTUAL THEN 1 ELSE 0 END AS is_over_limit,
           -- utilisation: share of the limit in use; blank where there is no limit or the balance was negative (flagged in the clean layer)
           CASE WHEN AMT_CREDIT_LIMIT_ACTUAL > 0 AND negative_balance = 0 THEN AMT_BALANCE / AMT_CREDIT_LIMIT_ACTUAL END AS utilisation,
           -- ATM cash drawn; a blank is treated as 0 (assumption: blank means no ATM drawing)
           COALESCE(AMT_DRAWINGS_ATM_CURRENT, 0) AS atm_drawn
    FROM clean.credit_card_balance
)
SELECT SK_ID_CURR,
       {select_list_f}
FROM per_month
GROUP BY SK_ID_CURR
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_credit_card").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_credit_card LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_credit_card: {n:,} borrowers, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block F ---")
check("one row per borrower",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_credit_card", 0)
check("borrowers = distinct borrowers in clean credit_card_balance",
      "SELECT COUNT(*) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(DISTINCT SK_ID_CURR) FROM clean.credit_card_balance").fetchone()[0])
check("all card-months counted",
      "SELECT SUM(cc_n_months_all) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(*) FROM clean.credit_card_balance").fetchone()[0])
check("months with days past due = direct count",
      "SELECT SUM(cc_n_dpd_all) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(*) FROM clean.credit_card_balance WHERE SK_DPD > 0").fetchone()[0])
check("months below the minimum payment = direct count",
      "SELECT SUM(cc_n_min_missed_all) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(*) FROM clean.credit_card_balance WHERE AMT_PAYMENT_CURRENT < AMT_INST_MIN_REGULARITY - 1").fetchone()[0])
check("months over the limit = direct count",
      "SELECT SUM(cc_n_over_limit_all) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(*) FROM clean.credit_card_balance WHERE AMT_CREDIT_LIMIT_ACTUAL > 0 AND AMT_BALANCE > AMT_CREDIT_LIMIT_ACTUAL").fetchone()[0])
check("cards counted = distinct cards in clean table",
      "SELECT SUM(cc_n_cards) FROM analytical.feat_credit_card",
      con.execute("SELECT COUNT(DISTINCT SK_ID_PREV) FROM clean.credit_card_balance").fetchone()[0])
check("windows nest (3m <= 6m <= 12m <= all), violations",
      """SELECT COUNT(*) FROM analytical.feat_credit_card
         WHERE NOT (cc_n_months_3m <= cc_n_months_6m AND cc_n_months_6m <= cc_n_months_12m AND cc_n_months_12m <= cc_n_months_all
                AND cc_n_dpd_3m <= cc_n_dpd_6m AND cc_n_dpd_6m <= cc_n_dpd_12m AND cc_n_dpd_12m <= cc_n_dpd_all
                AND cc_n_over_limit_3m <= cc_n_over_limit_6m AND cc_n_over_limit_6m <= cc_n_over_limit_12m AND cc_n_over_limit_12m <= cc_n_over_limit_all)""", 0)
check("event months above total months, violations",
      """SELECT COUNT(*) FROM analytical.feat_credit_card
         WHERE cc_n_dpd_all > cc_n_months_all OR cc_n_min_missed_all > cc_n_months_all OR cc_n_over_limit_all > cc_n_months_all""", 0)
check("utilisation below 0, or average above max, violations",
      "SELECT COUNT(*) FROM analytical.feat_credit_card WHERE cc_avg_util_all < 0 OR cc_avg_util_all > cc_max_util_all + 1e-9", 0)
check("max days past due below 0, violations",
      "SELECT COUNT(*) FROM analytical.feat_credit_card WHERE cc_max_dpd < 0", 0)
check("months since last past due: blank exactly when no past-due month, violations",
      """SELECT COUNT(*) FROM analytical.feat_credit_card
         WHERE (cc_n_dpd_all = 0) <> (cc_months_since_last_dpd IS NULL) OR cc_months_since_last_dpd < 1""", 0)
check("borrowers missing from application table",
      """SELECT COUNT(*) FROM analytical.feat_credit_card f
         LEFT JOIN clean.application_current a ON a.SK_ID_CURR = f.SK_ID_CURR
         WHERE a.SK_ID_CURR IS NULL""", 0)
print("   info: ATM share range (not a pass/fail check):",
      con.execute("SELECT MIN(cc_atm_share), MAX(cc_atm_share), COUNT(*) FILTER (WHERE cc_atm_share < 0 OR cc_atm_share > 1) FROM analytical.feat_credit_card").fetchone())

row = con.execute("""
    SELECT SK_ID_CURR, cc_n_cards, cc_n_months_all, cc_n_dpd_all, cc_n_min_missed_all, cc_n_over_limit_all,
           cc_avg_util_all, cc_max_util_all, cc_atm_share
    FROM analytical.feat_credit_card
    WHERE cc_n_cards BETWEEN 1 AND 2 AND cc_n_dpd_all BETWEEN 1 AND 6 AND cc_avg_util_all IS NOT NULL AND cc_atm_share IS NOT NULL
    ORDER BY SK_ID_CURR LIMIT 1
""").fetchone()
print("\nExample borrower: [id, cards, card-months, months past due, months below minimum payment, months over limit, avg utilisation, max utilisation, ATM share of spending]")
print("   ", row)

# ---------------- Block G: ratios from the current application itself ----------------
# No history table here: one row per application already, so these are plain per-row formulas (no GROUP BY).
# TARGET is deliberately NOT copied into this table; the master table adds it later, so no feature can leak the answer.
# Gender is not used. Age is used as a feature, and fairness is checked by age group after modelling.
docs_sum = " + ".join(f"FLAG_DOCUMENT_{i}" for i in range(2, 22))
t0 = time.time()
con.execute(f"""
CREATE OR REPLACE TABLE analytical.feat_application AS
WITH base AS (
    SELECT *,
           -- how many of the 3 external scores are blank
           (EXT_SOURCE_1 IS NULL)::INT + (EXT_SOURCE_2 IS NULL)::INT + (EXT_SOURCE_3 IS NULL)::INT AS n_ext_missing
    FROM clean.application_current
)
SELECT SK_ID_CURR,
       -- affordability
       AMT_CREDIT / NULLIF(AMT_INCOME_TOTAL, 0)               AS app_credit_income_ratio,
       AMT_ANNUITY / NULLIF(AMT_INCOME_TOTAL, 0)              AS app_annuity_income_ratio,
       AMT_CREDIT / NULLIF(AMT_ANNUITY, 0)                    AS app_implied_term,
       AMT_GOODS_PRICE / NULLIF(AMT_CREDIT, 0)                AS app_goods_credit_ratio,
       AMT_INCOME_TOTAL / NULLIF(CNT_FAM_MEMBERS, 0)          AS app_income_per_member,
       -- age and work history (day counts are negative, so the sign is flipped; blank employment stays blank)
       -DAYS_BIRTH / 365.25                                   AS app_age_years,
       -DAYS_EMPLOYED / 365.25                                AS app_years_employed,
       DAYS_EMPLOYED / NULLIF(DAYS_BIRTH, 0)                  AS app_employed_to_age,
       -- external scores: mean and min of the ones that exist, and how many are missing
       (COALESCE(EXT_SOURCE_1, 0) + COALESCE(EXT_SOURCE_2, 0) + COALESCE(EXT_SOURCE_3, 0)) / NULLIF(3 - n_ext_missing, 0) AS app_ext_source_mean,
       LEAST(EXT_SOURCE_1, EXT_SOURCE_2, EXT_SOURCE_3)        AS app_ext_source_min,
       n_ext_missing                                          AS app_ext_source_n_missing,
       -- number of supporting documents provided
       {docs_sum}                                             AS app_n_documents
FROM base
""")
n = con.execute("SELECT COUNT(*) FROM analytical.feat_application").fetchone()[0]
n_cols = len(con.execute("SELECT * FROM analytical.feat_application LIMIT 0").description) - 1
print(f"\nbuilt analytical.feat_application: {n:,} applications, {n_cols} features ({time.time() - t0:.0f}s)")

print("\n--- Checks, block G ---")
check("one row per application",
      "SELECT COUNT(*) - COUNT(DISTINCT SK_ID_CURR) FROM analytical.feat_application", 0)
check("rows = applications in clean table",
      "SELECT COUNT(*) FROM analytical.feat_application",
      con.execute("SELECT COUNT(*) FROM clean.application_current").fetchone()[0])
check("TARGET is not in the feature table (leakage guard)",
      "SELECT COUNT(*) FROM information_schema.columns WHERE table_schema = 'analytical' AND table_name = 'feat_application' AND column_name = 'TARGET'", 0)
check("infinite or NaN ratios, violations",
      """SELECT COUNT(*) FROM analytical.feat_application
         WHERE isinf(app_credit_income_ratio) OR isnan(app_credit_income_ratio) OR isinf(app_annuity_income_ratio) OR isnan(app_annuity_income_ratio)
            OR isinf(app_implied_term) OR isnan(app_implied_term) OR isinf(app_goods_credit_ratio) OR isnan(app_goods_credit_ratio)
            OR isinf(app_income_per_member) OR isnan(app_income_per_member) OR isinf(app_employed_to_age) OR isnan(app_employed_to_age)""", 0)
check("age outside 18 to 100, violations",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_age_years < 18 OR app_age_years > 100", 0)
check("negative years employed, violations",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_years_employed < 0", 0)
check("years employed blank = employment-unknown rows in clean table",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_years_employed IS NULL",
      con.execute("SELECT COUNT(*) FROM clean.application_current WHERE DAYS_EMPLOYED IS NULL").fetchone()[0])
check("external score mean blank = rows with all 3 scores blank",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_ext_source_mean IS NULL",
      con.execute("SELECT COUNT(*) FROM clean.application_current WHERE EXT_SOURCE_1 IS NULL AND EXT_SOURCE_2 IS NULL AND EXT_SOURCE_3 IS NULL").fetchone()[0])
check("external score mean outside 0 to 1, or min above mean, violations",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_ext_source_mean < 0 OR app_ext_source_mean > 1 OR app_ext_source_min > app_ext_source_mean + 1e-9", 0)
check("missing external scores outside 0 to 3, violations",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_ext_source_n_missing < 0 OR app_ext_source_n_missing > 3", 0)
check("documents outside 0 to 20, violations",
      "SELECT COUNT(*) FROM analytical.feat_application WHERE app_n_documents < 0 OR app_n_documents > 20", 0)
check("spot check: credit/income ratio of application 100002 recomputed by hand",
      "SELECT ROUND(app_credit_income_ratio, 6) FROM analytical.feat_application WHERE SK_ID_CURR = 100002",
      con.execute("SELECT ROUND(AMT_CREDIT / AMT_INCOME_TOTAL, 6) FROM clean.application_current WHERE SK_ID_CURR = 100002").fetchone()[0])

row = con.execute("""
    SELECT SK_ID_CURR, ROUND(app_credit_income_ratio, 2), ROUND(app_annuity_income_ratio, 3), ROUND(app_implied_term, 1),
           ROUND(app_age_years, 1), ROUND(app_years_employed, 1), ROUND(app_ext_source_mean, 3), app_ext_source_n_missing, app_n_documents
    FROM analytical.feat_application WHERE SK_ID_CURR = 100002
""").fetchone()
print("\nExample application 100002: [id, credit/income, annuity/income, implied term, age, years employed, external score mean, scores missing, documents]")
print("   ", row)

con.close()
print("\nDone. Tables analytical.feat_installments, feat_previous_application, feat_bureau, feat_bureau_balance, feat_pos_cash, feat_credit_card and feat_application are ready (one row per borrower).")
