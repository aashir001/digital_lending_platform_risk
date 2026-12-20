from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
db = ROOT / "database" / "lending.duckdb"

con = duckdb.connect()                                   # empty session
con.execute(f"ATTACH '{db}' AS lending (READ_ONLY)")     # your database, look-only
con.execute("CALL start_ui()")                           # opens the DuckDB UI in your browser
input("DuckDB UI is open in your browser. Press Enter here to close it...")

