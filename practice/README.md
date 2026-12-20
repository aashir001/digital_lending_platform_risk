# practice/ - learn a database before you build on it

Read-only. Nothing here can change your data.

| File | What it is |
|---|---|
| explore.py | 24 SQL checks in 7 groups (A size, B keys, C links, D time, E blanks, F balance, G odd values). Each prints the SQL, the result, what it tells you, and the decision it leads to (JOIN / CLEAN / TRANSFORM / WATCH). |
| pandas_demo.py | The same questions in pandas, printed next to the SQL answer so you can see both agree. |
| report.md | Created by explore.py: the full printed output, to read like a document. |
| sql/ | Created by `--export-sql`: the same checks as .sql files to paste into the DuckDB UI. |

## Run (from the project folder)
    python practice/explore.py --list        list all checks
    python practice/explore.py               run all, write report.md
    python practice/explore.py C2 D2         run only these
    python practice/explore.py --export-sql  write .sql files
    python practice/pandas_demo.py           pandas version (needs about 1 GB memory)

## The routine (works on any new table, in an interview too)
1. Size: how many rows and columns? (A)
2. Grain: what does ONE row mean, and is the key unique? (B)
3. Links: which keys join, what share matches, what is orphaned, what multiplies rows? (C)
4. Time: what do the date columns mean, what are their ranges, any placeholders? (D)
5. Blanks: which columns are empty, and is empty a story or an accident? (E)
6. Balance: how rare is the outcome, how are categories spread? (F)
7. Odd values: extremes, negatives, impossible combinations. (G)
