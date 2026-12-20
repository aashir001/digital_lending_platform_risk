-- F1: Outcome balance: how many borrowers struggled (TARGET = 1)?
-- Tells you: About 8% struggled, 92% did not. With so few 1s, accuracy is a useless measure (always guessing 0 is 92% right); use AUC, Gini and KS.
-- Decision: WATCH: choose metrics that cope with imbalance and split stratified.
SELECT TARGET, COUNT(*) AS borrowers, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS pct FROM raw.application_train GROUP BY 1 ORDER BY 1;

-- F2: What do the bureau_balance STATUS codes look like?
-- Tells you: C = closed, 0 = on time, 1 to 5 = increasingly late, X = unknown. Late statuses are rare (under 1.5%), yet they carry the signal.
-- Decision: TRANSFORM: turn into counts per loan (months late, worst status) and then per borrower.
SELECT STATUS, COUNT(*) AS rows, ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct FROM raw.bureau_balance GROUP BY 1 ORDER BY 2 DESC;

-- F3: Outside loan types and whether they are active
-- Tells you: Mostly consumer credit and credit cards. Tiny categories (mortgage, microloan) will be rare in any model.
-- Decision: TRANSFORM: group very small categories into 'Other' before one-hot encoding.
SELECT CREDIT_ACTIVE, CREDIT_TYPE, COUNT(*) AS loans FROM raw.bureau GROUP BY 1, 2 ORDER BY 3 DESC LIMIT 10;

