-- D1: Are the day columns negative, as documented?
-- Tells you: 0 is the application day and negative numbers are days before it. Nothing is opened after the application, but end dates run from about -42,060 days (115 years ago, clearly wrong) to +31,199 days (85 years ahead).
-- Decision: CLEAN: treat extreme end dates as unreliable (flag or clip). WATCH: there are no calendar dates, so 'growth over time' charts are not possible; use days before application instead.
SELECT MIN(DAYS_CREDIT) AS earliest_opened, MAX(DAYS_CREDIT) AS latest_opened, SUM((DAYS_CREDIT > 0)::INT) AS opened_after_application,
       MIN(DAYS_CREDIT_ENDDATE) AS min_enddate, MAX(DAYS_CREDIT_ENDDATE) AS max_enddate
FROM raw.bureau;

-- D2: Does a loan's age agree with its number of monthly rows? (loans opened within 96 months)
-- Tells you: About 78% of loans have a monthly history that matches their age. The rest have gaps, which is normal for bureau data.
-- Decision: WATCH: do not assume bureau_balance is complete. Features such as 'months late / months observed' must divide by the months that exist.
WITH x AS (
  SELECT b.SK_ID_BUREAU, ROUND(ABS(b.DAYS_CREDIT) / 30.4) AS age_months, n
  FROM raw.bureau b JOIN (SELECT SK_ID_BUREAU, COUNT(*) AS n FROM raw.bureau_balance GROUP BY 1) USING (SK_ID_BUREAU)
  WHERE ABS(b.DAYS_CREDIT) <= 2900)
SELECT CASE WHEN n BETWEEN age_months - 1 AND age_months + 2 THEN '1. within about 1-2 months of the loan age'
            WHEN n < age_months - 1 THEN '2. fewer monthly rows than the loan age'
            ELSE '3. more monthly rows than the loan age' END AS agreement,
       COUNT(*) AS loans, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct
FROM x GROUP BY 1 ORDER BY 1;

-- D3: Range of MONTHS_BALANCE
-- Tells you: History reaches back at most 96 months and ends at month 0 (the application month).
-- Decision: WATCH: a loan older than 8 years is truncated at 96 rows.
SELECT MIN(MONTHS_BALANCE) AS oldest_month, MAX(MONTHS_BALANCE) AS newest_month, COUNT(DISTINCT SK_ID_BUREAU) AS loans FROM raw.bureau_balance;

-- D4: The 365243 trap in DAYS_EMPLOYED
-- Tells you: 365243 days is 1,000 years: an obvious placeholder, not a real value. About 18% of borrowers have it, and almost all of them are pensioners. Left in, it wrecks every average.
-- Decision: CLEAN: replace with blank and add a flag (days_employed_unknown) so the information is kept.
SELECT COUNT(*) AS borrowers, SUM((DAYS_EMPLOYED = 365243)::INT) AS placeholder_365243,
       ROUND(100.0 * SUM((DAYS_EMPLOYED = 365243)::INT) / COUNT(*), 1) AS pct_placeholder,
       MIN(DAYS_EMPLOYED) FILTER (WHERE DAYS_EMPLOYED <> 365243) AS min_real_value, MAX(DAYS_EMPLOYED) FILTER (WHERE DAYS_EMPLOYED <> 365243) AS max_real_value
FROM raw.application_train;

-- D5: Borrower age from DAYS_BIRTH
-- Tells you: Ages come out in a sensible range (about 20 to 69), so DAYS_BIRTH is clean.
-- Decision: TRANSFORM: convert to years for readability and fairness-by-age checks.
SELECT ROUND(MIN(-DAYS_BIRTH / 365.25), 1) AS youngest_years, ROUND(MEDIAN(-DAYS_BIRTH / 365.25), 1) AS median_years, ROUND(MAX(-DAYS_BIRTH / 365.25), 1) AS oldest_years FROM raw.application_train;

