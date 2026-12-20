"""
Run any SQL on the project database and print the result as a table. Read-only, so it can't change anything.
Usage (from the project folder):
    python python/sql.py "SELECT * FROM analytical.feat_installments LIMIT 5"
"""
import sys
from pathlib import Path
import duckdb

if len(sys.argv) < 2:
    print('Give a query in quotes, e.g.  python python/sql.py "SELECT * FROM clean.bureau LIMIT 5"')
    sys.exit(1)

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
con.sql(sys.argv[1]).show(max_width=200)
