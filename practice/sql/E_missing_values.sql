-- E1: Which application_train columns are most empty?
-- Tells you: Many housing columns are about 50-70% empty. Empty is information here (the borrower's building was not recorded), not an accident.
-- Decision: TRANSFORM: keep, add a missing flag, and let the model treat blank as its own category. Drop only columns that are almost entirely empty.
SELECT column_name, ROUND(null_percentage, 1) AS pct_empty FROM (SUMMARIZE raw.application_train) ORDER BY null_percentage DESC LIMIT 12;

-- E2: Which bureau columns are most empty?
-- Tells you: Debt and end-date columns have gaps. Blank debt is not zero debt.
-- Decision: CLEAN: never fill blanks with 0 where blank means unknown; sum with care (a sum ignores blanks).
SELECT column_name, ROUND(null_percentage, 1) AS pct_empty FROM (SUMMARIZE raw.bureau) ORDER BY null_percentage DESC LIMIT 8;

