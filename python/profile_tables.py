from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "profiles"
OUT.mkdir(exist_ok=True)
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)

tables = ["application_train", "application_test", "previous_application", "bureau",
          "bureau_balance", "pos_cash_balance", "credit_card_balance", "installments_payments"]

for t in tables:
    out_file = (OUT / f"profile_{t}.csv").as_posix()
    con.execute(f"COPY (SELECT * FROM (SUMMARIZE raw.{t})) TO '{out_file}' (HEADER, DELIMITER ',')")
    print("saved", out_file)