"""
ONE COMMAND FOR THE WHOLE PROJECT.   Run from the project folder:

    /usr/local/bin/python3 run_all.py                 market evidence -> assumptions -> scenarios -> policy simulator -> scorecard -> memo -> dashboard
    /usr/local/bin/python3 run_all.py --no-dashboard  same, without opening the dashboard at the end
    /usr/local/bin/python3 run_all.py --fetch         also re-download the 26 source pages first
    /usr/local/bin/python3 run_all.py --reviews       also re-scrape the app reviews first (needs internet and google-play-scraper)
    /usr/local/bin/python3 run_all.py --from=4        run only numbered steps 4 and later (resume after a failure); --to=5 stops after step 5
    /usr/local/bin/python3 run_all.py --full          rebuild EVERYTHING from the raw CSVs (warehouse, features, models), then the steps above.
                                                      Takes a long time (the models take several minutes). Not tested end to end from an empty database.

What it does, in order (each step is an existing script that checks itself):
  market/extract_facts.py --selftest      the extraction rules test themselves on example sentences
  market/extract_facts.py                 read the saved pages, write extracted_facts.csv, score against the hand labels
  market/load_market.py                   load the market tables into DuckDB and check them
  python/build_assumptions.py             earn % and loss % per scenario from the extracted facts, with a trace
  python/scenario_loss.py                 price the outcomes of the test borrowers under each scenario
  python/policy_simulator.py              find the best cut-off per scenario (chosen on validation, reported on test)
  market/build_scorecard.py               lender scorecard and service gaps
  python/build_memo.py                    docs/executive_memo.md, every number filled in by code
It stops at the first step that fails, and prints a summary of every step at the end.
Close the DuckDB UI first: some steps write to the database.
New syntax: subprocess.Popen starts another Python script and lets us read its output line by line while it runs.
"""
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
args = set(sys.argv[1:])

FULL = [("rebuild: load raw CSVs into DuckDB", ["python/ingestion.py"]),
        ("rebuild: raw data-quality checks", ["python/data_quality.py"]),
        ("rebuild: clean layer", ["python/build_clean_layer.py"]),
        ("rebuild: clean data-quality checks", ["python/data_quality_clean.py"]),
        ("rebuild: borrower features", ["python/feature_engineering.py"]),
        ("rebuild: master table", ["python/build_master.py"]),
        ("rebuild: leakage checks", ["python/leakage_checks.py"]),
        ("rebuild: train/validation/test split", ["python/make_split.py"]),
        ("rebuild: statistical analysis", ["python/statistical_analysis.py"]),
        ("rebuild: train models", ["python/train_model.py"]),
        ("rebuild: explain models and fairness", ["python/explain_model.py"])]
REVIEWS = [("re-scrape app reviews", ["market/scrape_reviews.py"])]
FETCH = [("re-download source pages", ["market/fetch_sources.py"])]
MAIN = [("1. extraction self-test", ["market/extract_facts.py", "--selftest"]),
        ("2. extract facts and score against hand labels", ["market/extract_facts.py"]),
        ("3. load market tables into DuckDB", ["market/load_market.py"]),
        ("4. build scenario assumptions from the facts", ["python/build_assumptions.py"]),
        ("5. scenario profit and loss", ["python/scenario_loss.py"]),
        ("6. policy simulator", ["python/policy_simulator.py"]),
        ("7. lender scorecard", ["market/build_scorecard.py"]),
        ("8. executive memo", ["python/build_memo.py"])]

def opt(name, default):
    for x in sys.argv[1:]:
        if x.startswith(name + "="):
            return int(x.split("=", 1)[1])
    return default

FROM, TO = opt("--from", 1), opt("--to", 99)         # run only steps FROM..TO of the numbered list (useful to resume after a failure)
MAIN = [s for s in MAIN if FROM <= int(s[0].split(".")[0]) <= TO]
steps = (FULL if "--full" in args else []) + (REVIEWS if "--reviews" in args else []) + (FETCH if "--fetch" in args else []) + MAIN

# the database must be free to write to
try:
    import duckdb
    duckdb.connect(str(ROOT / "database" / "lending.duckdb")).close()
except Exception as e:
    print(f"STOPPED: cannot open database/lending.duckdb for writing ({str(e)[:150]}).\nClose the DuckDB UI (and any other program using the file), then run again.")
    sys.exit(1)

PASS_LINE = re.compile(r"(\d+) of (\d+) (?:checks|self-tests) passed")
summary, t_all = [], time.time()
for label, cmd in steps:
    print(f"\n{'=' * 78}\n{label}   ({' '.join(cmd)})\n{'=' * 78}", flush=True)
    t0 = time.time()
    p = subprocess.Popen([PY] + cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    passed, failed_line = "", False
    for line in p.stdout:
        print(line, end="", flush=True)
        m = PASS_LINE.search(line)
        if m:
            passed = f"{m.group(1)} of {m.group(2)} checks"
            failed_line = failed_line or int(m.group(1)) < int(m.group(2))
        if line.startswith("FAIL"):
            failed_line = True
    code = p.wait()
    bad = code != 0 or failed_line
    summary.append((label, "FAILED" if bad else "OK", passed, time.time() - t0))
    if bad:
        print(f"\nSTOPPED at '{label}' (exit code {code}). Later steps were not run. Fix this step, then run again.")
        break

print(f"\n{'=' * 78}\nSUMMARY ({time.time() - t_all:.0f} s)\n{'=' * 78}")
for label, status, passed, secs in summary:
    print(f"{status:<7} {label:<52} {passed:<18} {secs:>5.0f} s")
ok_all = all(s[1] == "OK" for s in summary) and len(summary) == len(steps)
if not ok_all:
    sys.exit(1)
print("\nEverything finished. Outputs: docs/executive_memo.md, docs/scenario_assumptions.csv, docs/assumption_trace.csv, docs/policy_results.csv, docs/lender_scorecard.csv, DuckDB market.* tables.")
if "--no-dashboard" in args:
    print("Open the dashboard with:  /usr/local/bin/python3 -m streamlit run dashboard/app.py")
else:
    print("Opening the dashboard (press Ctrl+C in this window to stop it)...")
    subprocess.call([PY, "-m", "streamlit", "run", "dashboard/app.py"], cwd=ROOT)
