"""
Exports the warehouse to three Excel workbooks, one per layer (raw, clean, analytical), one tab per table, plus a README tab.
Excel allows at most 1,048,576 rows per tab and the big tables have millions (bureau_balance has 27 million), so every workbook holds
the SAME sample of borrowers: N_BORROWERS borrowers picked by a fixed hash (seed 42) from clean.application_current, and every table keeps
only the rows that belong to them. Child tables follow the borrower (bureau_balance follows through bureau), so one borrower can be traced
across all tabs and all three workbooks with INDEX/MATCH or SUMIFS. The sample is for looking, not for modelling.
Reads the database read-only. Writes excel/raw_layer_sample.xlsx, excel/clean_layer_sample.xlsx, excel/analytical_layer_sample.xlsx.
Run from the project folder:  python python/export_excel.py        (needs: pip install xlsxwriter openpyxl)
One layer only:               python python/export_excel.py raw     (or clean, or analytical)
"""
import sys
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import xlsxwriter
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "excel"
N_BORROWERS, SEED, XL_MAX_ROWS = 10_000, 42, 1_048_576
ORDER_COLS = ["SK_ID_CURR", "SK_ID_PREV", "SK_ID_BUREAU", "MONTHS_BALANCE", "NUM_INSTALMENT_NUMBER"]
LAYERS = {
    "raw": ("raw_layer_sample.xlsx", ["application_train", "application_test", "bureau", "bureau_balance", "credit_card_balance",
                                       "installments_payments", "pos_cash_balance", "previous_application"]),
    "clean": ("clean_layer_sample.xlsx", ["application_current", "bureau", "bureau_balance", "credit_card_balance",
                                           "installments_payments", "pos_cash_balance", "previous_application"]),
    "analytical": ("analytical_layer_sample.xlsx", ["application_analytics", "feat_application", "feat_bureau", "feat_bureau_balance",
                                                     "feat_credit_card", "feat_installments", "feat_pos_cash", "feat_previous_application", "split_assignment"])}
LAYER_NOTE = {"raw": "Raw layer: the 8 Kaggle files exactly as loaded, nothing changed.",
              "clean": "Clean layer: placeholders and impossible values fixed or flagged. application_current holds the train and test applications together (column source_split).",
              "analytical": "Analytical layer: engineered features, one row per borrower, plus the master modelling table and the train/validation/test split. "
                            "application_analytics holds only the labelled (train-file) borrowers, so the borrowers who came from Kaggle's unlabelled test file appear in the feat_ tabs but not there."}

def ok(name, condition, detail=""):
    print(("PASS" if condition else "FAIL"), f" {name}" + (f": {detail}" if detail else ""))
    return bool(condition)

con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
ids = con.execute(f"SELECT SK_ID_CURR FROM clean.application_current ORDER BY hash(SK_ID_CURR, {SEED}) LIMIT {N_BORROWERS}").df()
FRAME_N = con.execute("SELECT COUNT(*) FROM clean.application_current").fetchone()[0]
con.register("sample_ids", ids)
print(f"sample: {len(ids):,} borrowers (hash seed {SEED})")

def columns_of(schema, table):
    return con.execute("SELECT column_name FROM information_schema.columns WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position", [schema, table]).df()["column_name"].tolist()

def sample_where(schema, cols):
    if "SK_ID_CURR" in cols:
        return "SK_ID_CURR IN (SELECT SK_ID_CURR FROM sample_ids)"
    if "SK_ID_BUREAU" in cols:
        return f"SK_ID_BUREAU IN (SELECT SK_ID_BUREAU FROM {schema}.bureau WHERE SK_ID_CURR IN (SELECT SK_ID_CURR FROM sample_ids))"
    raise ValueError("table has neither SK_ID_CURR nor SK_ID_BUREAU")

results = []
selected = sys.argv[1:] or list(LAYERS)
for layer, (fname, tables) in LAYERS.items():
    if layer not in selected:
        continue
    path = OUT / fname
    wb = xlsxwriter.Workbook(str(path), {"constant_memory": True})
    bold, wrap = wb.add_format({"bold": True}), wb.add_format({"text_wrap": True, "valign": "top"})
    readme = wb.add_worksheet("README")
    info = []
    for t in tables:
        cols = columns_of(layer, t)
        where = sample_where(layer, cols)
        order = ", ".join(c for c in ORDER_COLS if c in cols)
        full = con.execute(f"SELECT COUNT(*) FROM {layer}.{t}").fetchone()[0]
        df = con.execute(f"SELECT * FROM {layer}.{t} WHERE {where} ORDER BY {order}").df()
        assert len(df) + 1 <= XL_MAX_ROWS, f"{layer}.{t} still too long for Excel"
        df = df.replace([np.inf, -np.inf], np.nan)
        rows = df.astype(object).where(df.notna(), None)
        ws = wb.add_worksheet(t)
        ws.write_row(0, 0, list(df.columns), bold)
        for i, r in enumerate(rows.itertuples(index=False, name=None), start=1):
            ws.write_row(i, 0, r)
        ws.freeze_panes(1, 0)
        ws.set_column(0, max(len(cols) - 1, 0), 15)
        ws.autofilter(0, 0, len(df), len(cols) - 1)
        info.append({"tab": t, "full_rows": int(full), "sheet_rows": len(df), "columns": len(cols), "first_row": rows.iloc[0].tolist() if len(df) else []})
        print(f"  {layer}.{t}: {len(df):,} of {full:,} rows, {len(cols)} columns")
    lines = [f"{layer.capitalize()} layer sample", LAYER_NOTE[layer], "",
             f"Why a sample: Excel holds at most {XL_MAX_ROWS:,} rows per tab and the full tables are much larger, so every tab keeps only the rows of the same {N_BORROWERS:,} borrowers "
             f"(picked by a fixed hash, seed {SEED}, from all {FRAME_N:,} borrowers in clean.application_current). The same borrowers are in the raw, clean and analytical workbooks.",
             "How to follow a borrower: SK_ID_CURR is the borrower; SK_ID_PREV is a past Home Credit loan; SK_ID_BUREAU is an outside-lender loan (bureau_balance reaches the borrower through bureau).",
             "This is for looking at the data, not for modelling or for quoting totals: use the DuckDB database for full-size numbers."]
    for i, line in enumerate(lines):
        readme.write(i, 0, line, bold if i == 0 else wrap)
    readme.set_column(0, 0, 110)
    hr = len(lines) + 1
    readme.write_row(hr, 0, ["Tab", "Rows in the full table", "Rows in this workbook", "Columns"], bold)
    for j, d in enumerate(info, start=1):
        readme.write_row(hr + j, 0, [d["tab"], d["full_rows"], d["sheet_rows"], d["columns"]])
    readme.set_column(1, 3, 22)
    wb.close()
    results.append((layer, path, info))
con.close()

print("\n--- Checks, Excel export ---")
ck = []
con = duckdb.connect(str(ROOT / "database" / "lending.duckdb"), read_only=True)
con.register("sample_ids", ids)
for layer, path, info in results:
    wbk = load_workbook(path, read_only=True)
    ck.append(ok(f"{path.name}: README plus one tab per table", wbk.sheetnames == ["README"] + [d["tab"] for d in info], f"{len(info)} tabs"))
    bad_rows, bad_cols, bad_first = [], [], []
    for d in info:
        ws = wbk[d["tab"]]
        head = next(ws.iter_rows(min_row=1, max_row=2, values_only=True))
        got_rows = ws.max_row - 1
        if got_rows != d["sheet_rows"]:
            bad_rows.append((d["tab"], got_rows, d["sheet_rows"]))
        if list(head) != columns_of(layer, d["tab"]):
            bad_cols.append(d["tab"])
        first = list(list(ws.iter_rows(min_row=2, max_row=2, values_only=True))[0]) if d["sheet_rows"] else []
        exp = d["first_row"]
        same = len(first) == len(exp) and all((a is None and b is None) or (a is not None and b is not None and (a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-9 * max(1, abs(b))))) for a, b in zip(first, exp))
        if not same:
            bad_first.append(d["tab"])
    ck.append(ok(f"{path.name}: row count in each tab matches the database sample", not bad_rows, str(bad_rows) if bad_rows else ""))
    ck.append(ok(f"{path.name}: column headers match the database", not bad_cols, str(bad_cols) if bad_cols else ""))
    ck.append(ok(f"{path.name}: first data row of each tab matches the database", not bad_first, str(bad_first) if bad_first else ""))
    wbk.close()
    cols_ok = []
    for d in info:
        cols = columns_of(layer, d["tab"])
        n_bad = con.execute(f"SELECT COUNT(*) FROM (SELECT * FROM {layer}.{d['tab']} WHERE {sample_where(layer, cols)}) ").fetchone()[0]
        cols_ok.append(n_bad == d["sheet_rows"])
    ck.append(ok(f"{path.name}: every tab holds exactly the rows of the sampled borrowers", all(cols_ok)))
    ck.append(ok(f"{path.name}: no tab is over Excel's row limit", all(d["sheet_rows"] + 1 <= XL_MAX_ROWS for d in info)))
con.close()
print(f"\n{sum(ck)} of {len(ck)} checks passed.")
print("Done. Wrote " + ", ".join(f"excel/{p.name}" for _, p, _ in results))
