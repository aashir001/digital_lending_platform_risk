-- A1: How many rows does each table have?
-- Tells you: The scale of each table. 27M rows (bureau_balance) means: never join it raw, aggregate first. 300K rows (application_train) is one row per borrower.
-- Decision: WATCH size. Plan to collapse the biggest tables before any join.
SELECT 'application_train' AS table_name, COUNT(*) AS rows FROM raw.application_train
UNION ALL SELECT 'application_test' AS table_name, COUNT(*) AS rows FROM raw.application_test
UNION ALL SELECT 'previous_application' AS table_name, COUNT(*) AS rows FROM raw.previous_application
UNION ALL SELECT 'bureau' AS table_name, COUNT(*) AS rows FROM raw.bureau
UNION ALL SELECT 'bureau_balance' AS table_name, COUNT(*) AS rows FROM raw.bureau_balance
UNION ALL SELECT 'POS_CASH_balance' AS table_name, COUNT(*) AS rows FROM raw.POS_CASH_balance
UNION ALL SELECT 'credit_card_balance' AS table_name, COUNT(*) AS rows FROM raw.credit_card_balance
UNION ALL SELECT 'installments_payments' AS table_name, COUNT(*) AS rows FROM raw.installments_payments;

-- A2: How many columns does each table have?
-- Tells you: How wide each table is. application_train is wide (about 120 columns): most feature work and most cleaning happens there.
-- Decision: WATCH width. Wide tables need a missing-value scan (check E1).
SELECT table_name, COUNT(*) AS columns FROM information_schema.columns WHERE table_schema = 'raw' GROUP BY 1 ORDER BY 2 DESC;

-- A3: Follow one borrower (215354) through every table
-- Tells you: One borrower is one row in application_train but many rows everywhere else. Seeing a single person across tables makes the grain obvious.
-- Decision: JOIN later, but only after each history table is reduced to one row per borrower.
SELECT 'application_train' AS table_name, COUNT(*) AS rows FROM raw.application_train WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'bureau', COUNT(*) FROM raw.bureau WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'bureau_balance (via bureau)', COUNT(*) FROM raw.bureau_balance WHERE SK_ID_BUREAU IN (SELECT SK_ID_BUREAU FROM raw.bureau WHERE SK_ID_CURR = 215354)
UNION ALL SELECT 'previous_application', COUNT(*) FROM raw.previous_application WHERE SK_ID_CURR = 215354
UNION ALL SELECT 'installments_payments', COUNT(*) FROM raw.installments_payments WHERE SK_ID_CURR = 215354;

