-- C1: How many borrowers have any outside-loan (bureau) record?
-- Tells you: A LEFT JOIN keeps every borrower; the ones with no match get blanks. About 14% have no bureau record at all.
-- Decision: TRANSFORM: after joining, turn blanks into 0 for counts and add a 'has_bureau' flag so 'no history' is not confused with 'zero'.
SELECT COUNT(*) AS borrowers, SUM((b.SK_ID_CURR IS NOT NULL)::INT) AS with_bureau_record,
       ROUND(100.0 * SUM((b.SK_ID_CURR IS NOT NULL)::INT) / COUNT(*), 1) AS pct_with_bureau
FROM raw.application_train a LEFT JOIN (SELECT DISTINCT SK_ID_CURR FROM raw.bureau) b USING (SK_ID_CURR);

-- C2: How many outside loans have monthly rows in bureau_balance?
-- Tells you: Only about 45% of outside loans have a monthly history. The other 55% exist only in bureau.
-- Decision: TRANSFORM: month-level features exist for half the loans; leave the rest blank and add a flag, do not fill with zero.
SELECT COUNT(*) AS bureau_loans, SUM((x.SK_ID_BUREAU IS NOT NULL)::INT) AS with_monthly_rows,
       ROUND(100.0 * SUM((x.SK_ID_BUREAU IS NOT NULL)::INT) / COUNT(*), 1) AS pct_with_monthly_rows
FROM raw.bureau b LEFT JOIN (SELECT DISTINCT SK_ID_BUREAU FROM raw.bureau_balance) x USING (SK_ID_BUREAU);

-- C3: Orphans: monthly rows (bureau_balance) whose loan is not in bureau
-- Tells you: Not zero: about 3.1 million monthly rows (43,041 loans) belong to loans that are missing from bureau. bureau_balance has no borrower ID, so these rows cannot be tied to anyone.
-- Decision: CLEAN: keep the rows but flag them (this project's clean layer has bureau_account_found) and build borrower features only from rows that found their loan.
SELECT COUNT(*) AS orphan_rows FROM raw.bureau_balance bb
WHERE NOT EXISTS (SELECT 1 FROM raw.bureau b WHERE b.SK_ID_BUREAU = bb.SK_ID_BUREAU);

-- C4: Orphans: instalments whose previous loan is not in previous_application
-- Tells you: About 9% of instalment rows point to a loan that is not in previous_application. An inner join would silently drop them.
-- Decision: CLEAN: keep the rows, add a flag (previous_loan_found), and join with LEFT JOIN. Never drop silently.
SELECT COUNT(*) AS orphan_rows, ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM raw.installments_payments), 1) AS pct_of_installments
FROM raw.installments_payments i WHERE NOT EXISTS (SELECT 1 FROM raw.previous_application p WHERE p.SK_ID_PREV = i.SK_ID_PREV);

-- C5: Orphans: bureau rows whose borrower is in neither application table
-- Tells you: 0 means every outside loan belongs to a known borrower.
-- Decision: JOIN freely in this direction.
SELECT COUNT(*) AS orphan_rows FROM raw.bureau b
WHERE NOT EXISTS (SELECT 1 FROM raw.application_train a WHERE a.SK_ID_CURR = b.SK_ID_CURR)
  AND NOT EXISTS (SELECT 1 FROM raw.application_test t WHERE t.SK_ID_CURR = b.SK_ID_CURR);

-- C6: Join fan-out: what happens if you join bureau straight onto application_train?
-- Tells you: The row count jumps from one per borrower to several per borrower. Any total or average computed after this join counts borrowers several times.
-- Decision: TRANSFORM: this is why every history table is aggregated to one row per borrower BEFORE joining.
SELECT (SELECT COUNT(*) FROM raw.application_train) AS rows_before,
       COUNT(*) AS rows_after_direct_join,
       ROUND(COUNT(*) * 1.0 / (SELECT COUNT(*) FROM raw.application_train), 1) AS multiplier
FROM raw.application_train a LEFT JOIN raw.bureau b USING (SK_ID_CURR);

