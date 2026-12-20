"""
PRACTICE: the same checks as explore.py, done in pandas (the way you would do them in a notebook or an interview).
Each block prints the pandas answer and compares it with the SQL answer, so you can see both give the same number.

Run from the project folder:   python practice/pandas_demo.py      (read-only; needs about 1 GB of memory because bureau_balance has 27 million rows)

New pandas syntax used here (what it does, and where you will use it every day):
  df.shape               (rows, columns) of a table.
  df["col"].nunique()    number of distinct values in a column; compare with len(df) to test whether a key is unique.
  df.duplicated(subset)  True for every row that repeats an earlier row on these columns.
  df.groupby("k").size() number of rows per value of k (rows per borrower).
  a["k"].isin(b["k"])    True where a's key exists in b: the way to count coverage and orphans.
  a.merge(b, how="left") a join; how="left" keeps every row of a. Joining a table with many rows per key multiplies the rows (fan-out).
  df.isna().mean()       share of blanks in each column.
  s.describe()           count, mean, min, quartiles and max in one go.
"""
from pathlib import Path

import duckdb
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
app = con.execute("SELECT SK_ID_CURR, TARGET, DAYS_EMPLOYED, DAYS_BIRTH FROM raw.application_train").df()
bur = con.execute("SELECT SK_ID_CURR, SK_ID_BUREAU, DAYS_CREDIT, AMT_CREDIT_SUM_DEBT FROM raw.bureau").df()
bal = con.execute("SELECT SK_ID_BUREAU, MONTHS_BALANCE FROM raw.bureau_balance").df()

def show(title, got, sql_says):
    print(f"{title:<62} pandas: {got!s:<14} SQL (explore.py): {sql_says}")

print("--- A: size ---")
show("A1 rows in bureau_balance, bureau, application_train", f"{bal.shape[0]:,} / {bur.shape[0]:,} / {app.shape[0]:,}", "27,299,925 / 1,716,428 / 307,511")

print("--- B: keys and grain ---")
show("B1 application_train: SK_ID_CURR unique?", app["SK_ID_CURR"].nunique() == len(app), "True")
show("B1 bureau_balance: duplicate (loan, month) rows", int(bal.duplicated(["SK_ID_BUREAU", "MONTHS_BALANCE"]).sum()), "0")
per_borrower = bur.groupby("SK_ID_CURR").size()
show("B2 outside loans per borrower: median / mean / max", f"{per_borrower.median():.0f} / {per_borrower.mean():.1f} / {per_borrower.max()}", "4 / 5.6 / 116")

print("--- C: links ---")
with_bureau = app["SK_ID_CURR"].isin(bur["SK_ID_CURR"])
show("C1 share of borrowers with a bureau record", f"{100 * with_bureau.mean():.1f}%", "85.7%")
has_monthly = bur["SK_ID_BUREAU"].isin(bal["SK_ID_BUREAU"])
show("C2 outside loans with monthly rows", f"{int(has_monthly.sum()):,} ({100 * has_monthly.mean():.1f}%)", "774,354 (45.1%)")
orphan = ~bal["SK_ID_BUREAU"].isin(bur["SK_ID_BUREAU"])
show("C3 bureau_balance rows whose loan is not in bureau", f"{int(orphan.sum()):,}", "3,120,184")
joined = app[["SK_ID_CURR"]].merge(bur[["SK_ID_CURR", "SK_ID_BUREAU"]], on="SK_ID_CURR", how="left")
show("C6 rows after joining bureau straight onto application", f"{len(joined):,} ({len(joined) / len(app):.1f}x)", "1,509,345 (4.9x)")

print("--- D: time logic ---")
show("D1 earliest / latest DAYS_CREDIT", f"{bur['DAYS_CREDIT'].min()} / {bur['DAYS_CREDIT'].max()}", "-2922 / 0")
show("D3 MONTHS_BALANCE oldest / newest", f"{bal['MONTHS_BALANCE'].min()} / {bal['MONTHS_BALANCE'].max()}", "-96 / 0")
show("D4 borrowers with DAYS_EMPLOYED = 365243", f"{int((app['DAYS_EMPLOYED'] == 365243).sum()):,}", "55,374")

print("--- E and F: blanks and balance ---")
blank = bur.isna().mean().sort_values(ascending=False)
show("E2 emptiest bureau column in this extract", f"{blank.index[0]} {100 * blank.iloc[0]:.1f}%", "AMT_CREDIT_SUM_DEBT 15.0% (among these 4 columns)")
show("F1 share of borrowers with TARGET = 1", f"{100 * app['TARGET'].mean():.2f}%", "8.07%")
