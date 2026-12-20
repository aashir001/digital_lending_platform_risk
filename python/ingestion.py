"""
Step 1: load the 8 raw Home Credit CSVs into DuckDB (schema 'raw') and
write a profile report. Raw CSVs are only read, never modified.

Run from the project root:
    python python/ingestion.py                 # load all tables
    python python/ingestion.py bureau          # load only the named table(s)
    python python/ingestion.py --report        # only rebuild the report
"""
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "home_credit"
DB_PATH = Path(os.environ.get("LENDING_DB", ROOT / "database" / "lending.duckdb"))
REPORT_PATH = ROOT / "docs" / "schema_report.md"

# file name -> raw table name
FILES = {
    "application_train.csv": "application_train",
    "application_test.csv": "application_test",
    "previous_application.csv": "previous_application",
    "bureau.csv": "bureau",
    "bureau_balance.csv": "bureau_balance",
    "POS_CASH_balance.csv": "pos_cash_balance",
    "credit_card_balance.csv": "credit_card_balance",
    "installments_payments.csv": "installments_payments",
}


def load(con, tables):
    for fname, table in FILES.items():
        if table not in tables:
            continue
        t0 = time.time()
        path = (RAW_DIR / fname).as_posix()
        # sample_size=-1: scan the whole file to infer types (safer than a small sample)
        con.execute(
            f"CREATE OR REPLACE TABLE raw.{table} AS "
            f"SELECT * FROM read_csv('{path}', header=true, sample_size=-1)"
        )
        n = con.execute(f"SELECT COUNT(*) FROM raw.{table}").fetchone()[0]
        print(f"{table}: {n:,} rows ({time.time()-t0:.0f}s)", flush=True)


def report(con):
    present = {r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema='raw'").fetchall()}
    lines = ["# Raw schema report",
             f"Generated {datetime.now():%Y-%m-%d %H:%M}. Source: {RAW_DIR}", "",
             "| table | rows | columns |", "|---|---|---|"]
    detail = []
    for table in FILES.values():
        if table not in present:
            lines.append(f"| {table} | NOT LOADED | |")
            continue
        n = con.execute(f"SELECT COUNT(*) FROM raw.{table}").fetchone()[0]
        cols = con.execute(f"DESCRIBE raw.{table}").fetchall()
        lines.append(f"| {table} | {n:,} | {len(cols)} |")
        exprs = ", ".join(f'SUM(CASE WHEN "{c[0]}" IS NULL THEN 1 ELSE 0 END)' for c in cols)
        nulls = con.execute(f"SELECT {exprs} FROM raw.{table}").fetchone()
        detail += ["", f"## raw.{table}", f"{n:,} rows, {len(cols)} columns", "",
                   "| column | type | null % |", "|---|---|---|"]
        for c, nn in zip(cols, nulls):
            detail.append(f"| {c[0]} | {c[1]} | {100*(nn or 0)/n if n else 0:.1f} |")
    REPORT_PATH.write_text("\n".join(lines + detail) + "\n", encoding="utf-8")
    print(f"Report: {REPORT_PATH}")


def main() -> int:
    args = sys.argv[1:]
    missing = [f for f in FILES if not (RAW_DIR / f).exists()]
    if missing and "--report" not in args:
        print("Missing files in", RAW_DIR, ":", *missing)
        return 1
    con = duckdb.connect(str(DB_PATH))
    con.execute("CREATE SCHEMA IF NOT EXISTS raw")
    if "--report" not in args:
        load(con, set(args) or set(FILES.values()))
    report(con)
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
