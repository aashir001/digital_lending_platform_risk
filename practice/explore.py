"""
PRACTICE: learn what a database looks like before you build on it.   Read-only: this file can never change your data.

Every check below is one plain SQL question with three notes: what it tells you, and what decision it leads to (join, clean, transform or watch).
This is the routine to repeat on ANY new table in an interview or a job: size, grain, keys, links, time, missing values, odd values.

Run from the project folder:
    python practice/explore.py              run every check, print the SQL and the result, write practice/report.md
    python practice/explore.py --list       list the checks with their numbers
    python practice/explore.py C2 D2        run only these checks
    python practice/explore.py --export-sql write each section as a .sql file in practice/sql/ (paste them into the DuckDB UI)
New syntax: a list of dictionaries, one dictionary per check, with the SQL kept as plain text so you can read it, copy it and run it anywhere.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DB = ROOT / "database" / "lending.duckdb"

APP_TABLES = ["application_train", "application_test", "previous_application", "bureau", "bureau_balance",
              "POS_CASH_balance", "credit_card_balance", "installments_payments"]

CHECKS = [
    # ---------------------------------------------------------------- A. size and shape
    dict(id="A1", section="A. Size and shape", title="How many rows does each table have?",
         sql="\n".join(f"{'UNION ALL ' if i else ''}SELECT '{t}' AS table_name, COUNT(*) AS rows FROM raw.{t}" for i, t in enumerate(APP_TABLES)),
         tells="The scale of each table. 27M rows (bureau_balance) means: never join it raw, aggregate first. 300K rows (application_train) is one row per borrower.",
         decision="WATCH size. Plan to collapse the biggest tables before any join.",
         expect={"application_train": 307511, "bureau": 1716428, "bureau_balance": 27299925}),
    dict(id="A2", section="A. Size and shape", title="How many columns does each table have?",
         sql="SELECT table_name, COUNT(*) AS columns FROM information_schema.columns WHERE table_schema = 'raw' GROUP BY 1 ORDER BY 2 DESC",
         tells="How wide each table is. application_train is wide (about 120 columns): most feature work and most cleaning happens there.",
         decision="WATCH width. Wide tables need a missing-value scan (check E1)."),
    dict(id="A3", section="A. Size and shape", title="Follow one borrower (215354) through every table",
         sql="""SELECT 'application_train' AS table_name, COUNT(*) AS rows FROM raw.application_train WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'bureau', COUNT(*) FROM raw.bureau WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'bureau_balance (via bureau)', COUNT(*) FROM raw.bureau_balance WHERE SK_ID_BUREAU IN (SELECT SK_ID_BUREAU FROM raw.bureau WHERE SK_ID_CURR = 215354)
UNION ALL SELECT 'previous_application', COUNT(*) FROM raw.previous_application WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'installments_payments', COUNT(*) FROM raw.installments_payments WHERE SK_ID_CURR = 215354""",
         tells="One borrower is one row in application_train but many rows everywhere else. Seeing a single person across tables makes the grain obvious.",
         decision="JOIN later, but only after each history table is reduced to one row per borrower."),
    # ---------------------------------------------------------------- B. keys and grain
    dict(id="B1", section="B. Keys and grain (what does one row mean?)", title="Is each key really unique?",
         sql="""SELECT 'application_train: SK_ID_CURR' AS key_checked, COUNT(*) AS rows, COUNT(DISTINCT SK_ID_CURR) AS distinct_keys FROM raw.application_train
UNION ALL SELECT 'previous_application: SK_ID_PREV', COUNT(*), COUNT(DISTINCT SK_ID_PREV) FROM raw.previous_application
UNION ALL SELECT 'bureau: SK_ID_BUREAU', COUNT(*), COUNT(DISTINCT SK_ID_BUREAU) FROM raw.bureau
UNION ALL SELECT 'bureau_balance: (SK_ID_BUREAU, MONTHS_BALANCE)', COUNT(*), (SELECT COUNT(*) FROM (SELECT DISTINCT SK_ID_BUREAU, MONTHS_BALANCE FROM raw.bureau_balance)) FROM raw.bureau_balance
UNION ALL SELECT 'installments: (SK_ID_PREV, VERSION, NUMBER)', COUNT(*), (SELECT COUNT(*) FROM (SELECT DISTINCT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER FROM raw.installments_payments)) FROM raw.installments_payments""",
         tells="rows = distinct_keys means the key is unique, so one row is one thing. When rows > distinct_keys, some things appear twice. Installments does: a split payment is several rows for one instalment.",
         decision="CLEAN: add up split payments to one row per instalment before counting late payments (this project does this in build_clean_layer.py)."),
    dict(id="B2", section="B. Keys and grain (what does one row mean?)", title="How many outside loans (bureau rows) does a borrower have?",
         sql="""SELECT MIN(n) AS fewest, MEDIAN(n) AS typical, ROUND(AVG(n), 1) AS average, MAX(n) AS most
FROM (SELECT SK_ID_CURR, COUNT(*) AS n FROM raw.bureau GROUP BY 1)""",
         tells="bureau is one row per outside loan, so a borrower has many rows (typical 4, average 5.6, the most is 116).",
         decision="TRANSFORM: aggregate bureau to ONE row per borrower (counts, sums, maxima) before joining to application."),
    dict(id="B3", section="B. Keys and grain (what does one row mean?)", title="How many monthly rows does an outside loan have in bureau_balance?",
         sql="""SELECT MIN(n) AS fewest, MEDIAN(n) AS typical, ROUND(AVG(n), 1) AS average, MAX(n) AS most
FROM (SELECT SK_ID_BUREAU, COUNT(*) AS n FROM raw.bureau_balance GROUP BY 1)""",
         tells="bureau_balance is one row per outside loan per month (the largest is 97 rows: months 0 to -96).",
         decision="TRANSFORM: collapse to one row per outside loan first (months late, worst status), then to one row per borrower."),
    # ---------------------------------------------------------------- C. links between tables
    dict(id="C1", section="C. Links between tables (where do joins work and where do they not?)", title="How many borrowers have any outside-loan (bureau) record?",
         sql="""SELECT COUNT(*) AS borrowers, SUM((b.SK_ID_CURR IS NOT NULL)::INT) AS with_bureau_record,
       ROUND(100.0 * SUM((b.SK_ID_CURR IS NOT NULL)::INT) / COUNT(*), 1) AS pct_with_bureau
FROM raw.application_train a LEFT JOIN (SELECT DISTINCT SK_ID_CURR FROM raw.bureau) b USING (SK_ID_CURR)""",
         tells="A LEFT JOIN keeps every borrower; the ones with no match get blanks. About 14% have no bureau record at all.",
         decision="TRANSFORM: after joining, turn blanks into 0 for counts and add a 'has_bureau' flag so 'no history' is not confused with 'zero'."),
    dict(id="C2", section="C. Links between tables (where do joins work and where do they not?)", title="How many outside loans have monthly rows in bureau_balance?",
         sql="""SELECT COUNT(*) AS bureau_loans, SUM((x.SK_ID_BUREAU IS NOT NULL)::INT) AS with_monthly_rows,
       ROUND(100.0 * SUM((x.SK_ID_BUREAU IS NOT NULL)::INT) / COUNT(*), 1) AS pct_with_monthly_rows
FROM raw.bureau b LEFT JOIN (SELECT DISTINCT SK_ID_BUREAU FROM raw.bureau_balance) x USING (SK_ID_BUREAU)""",
         tells="Only about 45% of outside loans have a monthly history. The other 55% exist only in bureau.",
         decision="TRANSFORM: month-level features exist for half the loans; leave the rest blank and add a flag, do not fill with zero."),
    dict(id="C3", section="C. Links between tables (where do joins work and where do they not?)", title="Orphans: monthly rows (bureau_balance) whose loan is not in bureau",
         sql="""SELECT COUNT(*) AS orphan_rows FROM raw.bureau_balance bb
WHERE NOT EXISTS (SELECT 1 FROM raw.bureau b WHERE b.SK_ID_BUREAU = bb.SK_ID_BUREAU)""",
         tells="Not zero: about 3.1 million monthly rows (43,041 loans) belong to loans that are missing from bureau. bureau_balance has no borrower ID, so these rows cannot be tied to anyone.",
         decision="CLEAN: keep the rows but flag them (this project's clean layer has bureau_account_found) and build borrower features only from rows that found their loan."),
    dict(id="C4", section="C. Links between tables (where do joins work and where do they not?)", title="Orphans: instalments whose previous loan is not in previous_application",
         sql="""SELECT COUNT(*) AS orphan_rows, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM raw.installments_payments), 1) AS pct_of_installments
FROM raw.installments_payments i WHERE NOT EXISTS (SELECT 1 FROM raw.previous_application p WHERE p.SK_ID_PREV = i.SK_ID_PREV)""",
         tells="About 9% of instalment rows point to a loan that is not in previous_application. An inner join would silently drop them.",
         decision="CLEAN: keep the rows, add a flag (previous_loan_found), and join with LEFT JOIN. Never drop silently.",
         expect={"orphan_rows": 1250826}),
    dict(id="C5", section="C. Links between tables (where do joins work and where do they not?)", title="Orphans: bureau rows whose borrower is in neither application table",
         sql="""SELECT COUNT(*) AS orphan_rows FROM raw.bureau b
WHERE NOT EXISTS (SELECT 1 FROM raw.application_train a WHERE a.SK_ID_CURR = b.SK_ID_CURR)
  AND NOT EXISTS (SELECT 1 FROM raw.application_test t WHERE t.SK_ID_CURR = b.SK_ID_CURR)""",
         tells="0 means every outside loan belongs to a known borrower.",
         decision="JOIN freely in this direction."),
    dict(id="C6", section="C. Links between tables (where do joins work and where do they not?)", title="Join fan-out: what happens if you join bureau straight onto application_train?",
         sql="""SELECT (SELECT COUNT(*) FROM raw.application_train) AS rows_before,
       COUNT(*) AS rows_after_direct_join,
       ROUND(COUNT(*) * 1.0 / (SELECT COUNT(*) FROM raw.application_train), 1) AS multiplier
FROM raw.application_train a LEFT JOIN raw.bureau b USING (SK_ID_CURR)""",
         tells="The row count jumps from one per borrower to several per borrower. Any total or average computed after this join counts borrowers several times.",
         decision="TRANSFORM: this is why every history table is aggregated to one row per borrower BEFORE joining."),
    # ---------------------------------------------------------------- D. time logic
    dict(id="D1", section="D. Time logic (dates in this data are days or months relative to the application)", title="Are the day columns negative, as documented?",
         sql="""SELECT MIN(DAYS_CREDIT) AS earliest_opened, MAX(DAYS_CREDIT) AS latest_opened, SUM((DAYS_CREDIT > 0)::INT) AS opened_after_application,
       MIN(DAYS_CREDIT_ENDDATE) AS min_enddate, MAX(DAYS_CREDIT_ENDDATE) AS max_enddate
FROM raw.bureau""",
         tells="0 is the application day and negative numbers are days before it. Nothing is opened after the application, but end dates run from about -42,060 days (115 years ago, clearly wrong) to +31,199 days (85 years ahead).",
         decision="CLEAN: treat extreme end dates as unreliable (flag or clip). WATCH: there are no calendar dates, so 'growth over time' charts are not possible; use days before application instead."),
    dict(id="D2", section="D. Time logic (dates in this data are days or months relative to the application)", title="Does a loan's age agree with its number of monthly rows? (loans opened within 96 months)",
         sql="""WITH x AS (
  SELECT b.SK_ID_BUREAU, ROUND(ABS(b.DAYS_CREDIT) / 30.4) AS age_months, n
  FROM raw.bureau b JOIN (SELECT SK_ID_BUREAU, COUNT(*) AS n FROM raw.bureau_balance GROUP BY 1) USING (SK_ID_BUREAU)
  WHERE ABS(b.DAYS_CREDIT) <= 2900)
SELECT CASE WHEN n BETWEEN age_months - 1 AND age_months + 2 THEN '1. within about 1-2 months of the loan age'
            WHEN n < age_months - 1 THEN '2. fewer monthly rows than the loan age'
            ELSE '3. more monthly rows than the loan age' END AS agreement,
       COUNT(*) AS loans, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM x GROUP BY 1 ORDER BY 1""",
         tells="About 78% of loans have a monthly history that matches their age. The rest have gaps, which is normal for bureau data.",
         decision="WATCH: do not assume bureau_balance is complete. Features such as 'months late / months observed' must divide by the months that exist."),
    dict(id="D3", section="D. Time logic (dates in this data are days or months relative to the application)", title="Range of MONTHS_BALANCE",
         sql="SELECT MIN(MONTHS_BALANCE) AS oldest_month, MAX(MONTHS_BALANCE) AS newest_month, COUNT(DISTINCT SK_ID_BUREAU) AS loans FROM raw.bureau_balance",
         tells="History reaches back at most 96 months and ends at month 0 (the application month).",
         decision="WATCH: a loan older than 8 years is truncated at 96 rows."),
    dict(id="D4", section="D. Time logic (dates in this data are days or months relative to the application)", title="The 365243 trap in DAYS_EMPLOYED",
         sql="""SELECT COUNT(*) AS borrowers, SUM((DAYS_EMPLOYED = 365243)::INT) AS placeholder_365243,
       ROUND(100.0 * SUM((DAYS_EMPLOYED = 365243)::INT) / COUNT(*), 1) AS pct_placeholder,
       MIN(DAYS_EMPLOYED) FILTER (WHERE DAYS_EMPLOYED <> 365243) AS min_real_value, MAX(DAYS_EMPLOYED) FILTER (WHERE DAYS_EMPLOYED <> 365243) AS max_real_value
FROM raw.application_train""",
         tells="365243 days is 1,000 years: an obvious placeholder, not a real value. About 18% of borrowers have it, and almost all of them are pensioners. Left in, it wrecks every average.",
         decision="CLEAN: replace with blank and add a flag (days_employed_unknown) so the information is kept."),
    dict(id="D5", section="D. Time logic (dates in this data are days or months relative to the application)", title="Borrower age from DAYS_BIRTH",
         sql="SELECT ROUND(MIN(-DAYS_BIRTH / 365.25), 1) AS youngest_years, ROUND(MEDIAN(-DAYS_BIRTH / 365.25), 1) AS median_years, ROUND(MAX(-DAYS_BIRTH / 365.25), 1) AS oldest_years FROM raw.application_train",
         tells="Ages come out in a sensible range (about 20 to 69), so DAYS_BIRTH is clean.",
         decision="TRANSFORM: convert to years for readability and fairness-by-age checks."),
    # ---------------------------------------------------------------- E. missing values
    dict(id="E1", section="E. Missing values", title="Which application_train columns are most empty?",
         sql="SELECT column_name, ROUND(null_percentage, 1) AS pct_empty FROM (SUMMARIZE raw.application_train) ORDER BY null_percentage DESC LIMIT 12",
         tells="Many housing columns are about 50-70% empty. Empty is information here (the borrower's building was not recorded), not an accident.",
         decision="TRANSFORM: keep, add a missing flag, and let the model treat blank as its own category. Drop only columns that are almost entirely empty."),
    dict(id="E2", section="E. Missing values", title="Which bureau columns are most empty?",
         sql="SELECT column_name, ROUND(null_percentage, 1) AS pct_empty FROM (SUMMARIZE raw.bureau) ORDER BY null_percentage DESC LIMIT 8",
         tells="Debt and end-date columns have gaps. Blank debt is not zero debt.",
         decision="CLEAN: never fill blanks with 0 where blank means unknown; sum with care (a sum ignores blanks)."),
    # ---------------------------------------------------------------- F. categories and balance
    dict(id="F1", section="F. Categories and balance", title="Outcome balance: how many borrowers struggled (TARGET = 1)?",
         sql="SELECT TARGET, COUNT(*) AS borrowers, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct FROM raw.application_train GROUP BY 1 ORDER BY 1",
         tells="About 8% struggled, 92% did not. With so few 1s, accuracy is a useless measure (always guessing 0 is 92% right); use AUC, Gini and KS.",
         decision="WATCH: choose metrics that cope with imbalance and split stratified.",
         expect={"borrowers": 282686}),
    dict(id="F2", section="F. Categories and balance", title="What do the bureau_balance STATUS codes look like?",
         sql="SELECT STATUS, COUNT(*) AS rows, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct FROM raw.bureau_balance GROUP BY 1 ORDER BY 2 DESC",
         tells="C = closed, 0 = on time, 1 to 5 = increasingly late, X = unknown. Late statuses are rare (under 1.5%), yet they carry the signal.",
         decision="TRANSFORM: turn into counts per loan (months late, worst status) and then per borrower."),
    dict(id="F3", section="F. Categories and balance", title="Outside loan types and whether they are active",
         sql="SELECT CREDIT_ACTIVE, CREDIT_TYPE, COUNT(*) AS loans FROM raw.bureau GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 10",
         tells="Mostly consumer credit and credit cards. Tiny categories (mortgage, microloan) will be rare in any model.",
         decision="TRANSFORM: group very small categories into 'Other' before one-hot encoding."),
    # ---------------------------------------------------------------- G. odd values
    dict(id="G1", section="G. Odd values", title="Income: how extreme are the extremes?",
         sql="""SELECT MIN(AMT_INCOME_TOTAL) AS lowest, ROUND(MEDIAN(AMT_INCOME_TOTAL)) AS median,
       ROUND(QUANTILE_CONT(AMT_INCOME_TOTAL, 0.999)) AS p99_9, MAX(AMT_INCOME_TOTAL) AS highest
FROM raw.application_train""",
         tells="The maximum is hundreds of times the median: a few extreme rows.",
         decision="TRANSFORM: clip to a percentile (learned on training rows only) or take logs; do not delete the borrowers."),
    dict(id="G2", section="G. Odd values", title="Negative or zero amounts in bureau",
         sql="""SELECT SUM((AMT_CREDIT_SUM <= 0)::INT) AS loan_amount_zero_or_negative, SUM((AMT_CREDIT_SUM_DEBT < 0)::INT) AS negative_debt,
       SUM((AMT_CREDIT_SUM_OVERDUE > AMT_CREDIT_SUM)::INT) AS overdue_more_than_loan
FROM raw.bureau""",
         tells="66,582 loans have a zero or negative amount, 8,418 have a negative debt (overpayments), and 115 have more overdue than the loan itself.",
         decision="CLEAN: flag them rather than delete; decide per feature whether to floor negative debt at 0."),
]

def run(con, c):
    df = con.execute(c["sql"]).df()
    notes = []
    for key, want in (c.get("expect") or {}).items():
        if key in df.columns:
            got = int(df[key].iloc[0])
        elif "table_name" in df.columns and key in set(df["table_name"]):
            got = int(df.loc[df["table_name"] == key, "rows"].iloc[0])
        else:
            continue
        notes.append(f"{'PASS' if got == want else 'CHECK'}  expected {want:,} for {key}, got {got:,}")
    return df, notes

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list" in sys.argv:
        last = ""
        for c in CHECKS:
            if c["section"] != last:
                print(f"\n{c['section']}"); last = c["section"]
            print(f"  {c['id']}  {c['title']}")
        return
    if "--export-sql" in sys.argv:
        (HERE / "sql").mkdir(exist_ok=True)
        secs = {}
        for c in CHECKS:
            secs.setdefault(c["section"][0], []).append(c)
        for k, cs in secs.items():
            name = HERE / "sql" / f"{k}_{cs[0]['section'][3:].split(' (')[0].lower().replace(' ', '_').replace(',', '')}.sql"
            body = "".join(f"-- {c['id']}: {c['title']}\n-- Tells you: {c['tells']}\n-- Decision: {c['decision']}\n{c['sql'].strip()};\n\n" for c in cs)
            name.write_text(body, encoding="utf-8")
            print("wrote", name.relative_to(ROOT))
        return
    chosen = [c for c in CHECKS if not args or c["id"] in args]
    if not chosen:
        print("No such check. Try:  python practice/explore.py --list"); return
    try:
        con = duckdb.connect(str(DB), read_only=True)
    except Exception as e:
        print(f"Cannot open {DB.name}: {str(e)[:120]}\nClose any program that has the database open for writing, then try again."); return
    pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
    report, last = ["# Data exploration report\n\nGenerated by `python practice/explore.py` (read-only). Each check: the question, the SQL, the result, what it tells you, and the decision it leads to.\n"], ""
    for c in chosen:
        if c["section"] != last:
            print(f"\n{'=' * 90}\n{c['section']}\n{'=' * 90}"); report.append(f"\n## {c['section']}\n"); last = c["section"]
        df, notes = run(con, c)
        txt = df.to_string(index=False)
        print(f"\n[{c['id']}] {c['title']}\n{c['sql'].strip()}\n--- result ---\n{txt}\n--- tells you: {c['tells']}\n--- decision:  {c['decision']}")
        for n in notes:
            print("   " + n)
        report.append(f"### {c['id']}: {c['title']}\n\n```sql\n{c['sql'].strip()}\n```\n\nResult:\n\n```\n{txt}\n```\n\n**Tells you:** {c['tells']}\n\n**Decision:** {c['decision']}\n" + "".join(f"\n`{n}`\n" for n in notes))
    con.close()
    if not args:
        (HERE / "report.md").write_text("\n".join(report), encoding="utf-8")
        print("\nWrote practice/report.md")

if __name__ == "__main__":
    main()
