-- B1: Is each key really unique?
-- Tells you: rows = distinct_keys means the key is unique, so one row is one thing. When rows > distinct_keys, some things appear twice. Installments does: a split payment is several rows for one instalment.
-- Decision: CLEAN: add up split payments to one row per instalment before counting late payments (this project does this in build_clean_layer.py).
SELECT 'application_train: SK_ID_CURR' AS key_checked, COUNT(*) AS rows, COUNT(DISTINCT SK_ID_CURR) AS distinct_keys FROM raw.application_train
UNION ALL SELECT 'previous_application: SK_ID_PREV', COUNT(*), COUNT(DISTINCT SK_ID_PREV) FROM raw.previous_application
UNION ALL SELECT 'bureau: SK_ID_BUREAU', COUNT(*), COUNT(DISTINCT SK_ID_BUREAU) FROM raw.bureau
UNION ALL SELECT 'bureau_balance: (SK_ID_BUREAU, MONTHS_BALANCE)', COUNT(*), (SELECT COUNT(*) FROM (SELECT DISTINCT SK_ID_BUREAU, MONTHS_BALANCE FROM raw.bureau_balance)) FROM raw.bureau_balance
UNION ALL SELECT 'installments: (SK_ID_PREV, VERSION, NUMBER)', COUNT(*), (SELECT COUNT(*) FROM (SELECT DISTINCT SK_ID_PREV, NUM_INSTALMENT_VERSION, NUM_INSTALMENT_NUMBER FROM raw.installments_payments)) FROM raw.installments_payments;

-- B2: How many outside loans (bureau rows) does a borrower have?
-- Tells you: bureau is one row per outside loan, so a borrower has many rows (typical 4, average 5.6, the most is 116).
-- Decision: TRANSFORM: aggregate bureau to ONE row per borrower (counts, sums, maxima) before joining to application.
SELECT MIN(n) AS fewest, MEDIAN(n) AS typical, ROUND(AVG(n), 1) AS average, MAX(n) AS most
FROM (SELECT SK_ID_CURR, COUNT(*) AS n FROM raw.bureau GROUP BY 1);

-- B3: How many monthly rows does an outside loan have in bureau_balance?
-- Tells you: bureau_balance is one row per outside loan per month (the largest is 97 rows: months 0 to -96).
-- Decision: TRANSFORM: collapse to one row per outside loan first (months late, worst status), then to one row per borrower.
SELECT MIN(n) AS fewest, MEDIAN(n) AS typical, ROUND(AVG(n), 1) AS average, MAX(n) AS most
FROM (SELECT SK_ID_BUREAU, COUNT(*) AS n FROM raw.bureau_balance GROUP BY 1);

