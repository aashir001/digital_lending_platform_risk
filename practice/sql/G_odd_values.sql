-- G1: Income: how extreme are the extremes?
-- Tells you: The maximum is hundreds of times the median: a few extreme rows.
-- Decision: TRANSFORM: clip to a percentile (learned on training rows only) or take logs; do not delete the borrowers.
SELECT MIN(AMT_INCOME_TOTAL) AS lowest, ROUND(MEDIAN(AMT_INCOME_TOTAL)) AS median,
       ROUND(QUANTILE_CONT(AMT_INCOME_TOTAL, 0.999)) AS p99_9, MAX(AMT_INCOME_TOTAL) AS highest
FROM raw.application_train;

-- G2: Negative or zero amounts in bureau
-- Tells you: 66,582 loans have a zero or negative amount, 8,418 have a negative debt (overpayments), and 115 have more overdue than the loan itself.
-- Decision: CLEAN: flag them rather than delete; decide per feature whether to floor negative debt at 0.
SELECT SUM((AMT_CREDIT_SUM <= 0)::INT) AS loan_amount_zero_or_negative, SUM((AMT_CREDIT_SUM_DEBT < 0)::INT) AS negative_debt,
       SUM((AMT_CREDIT_SUM_OVERDUE > AMT_CREDIT_SUM)::INT) AS overdue_more_than_loan
FROM raw.bureau;

