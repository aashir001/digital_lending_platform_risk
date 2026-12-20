from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)

print("1) Most common DAYS_EMPLOYED values:")
print(con.execute("""
    SELECT DAYS_EMPLOYED, COUNT(*) AS borrowers
    FROM raw.application_train
    GROUP BY DAYS_EMPLOYED
    ORDER BY borrowers DESC
    LIMIT 5
""").fetchall())

print("\n2) Default rate: placeholder group vs everyone else:")
print(con.execute("""
    SELECT DAYS_EMPLOYED = 365243 AS is_placeholder,
           COUNT(*) AS borrowers,
           ROUND(AVG(TARGET) * 100, 2) AS default_rate_pct
    FROM raw.application_train
    GROUP BY is_placeholder
""").fetchall())