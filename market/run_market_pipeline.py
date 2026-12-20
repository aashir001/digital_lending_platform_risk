"""One command for the whole market pipeline.

Run from the project folder:
    /usr/local/bin/python3 market/run_market_pipeline.py            (extract + load)
    /usr/local/bin/python3 market/run_market_pipeline.py --fetch    (also re-download sources first)
    /usr/local/bin/python3 market/run_market_pipeline.py --no-load  (skip the DuckDB write)

Steps run in order and the run stops at the first failure.
Close the DuckDB UI before running (the load step needs the write lock).
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def step(label, args):
    print(f"\n=== {label} ===", flush=True)
    code = subprocess.call([sys.executable] + args, cwd=ROOT)
    if code != 0:
        print(f"\nSTOPPED: '{label}' failed (exit code {code}). Later steps were not run.")
        sys.exit(code)


def main():
    fetch = "--fetch" in sys.argv
    load = "--no-load" not in sys.argv
    if fetch:
        step("1. fetch sources", ["market/fetch_sources.py"])
    step("2. extractor self-test", ["market/extract_facts.py", "--selftest"])
    step("3. extract facts and score against hand labels", ["market/extract_facts.py"])
    if load:
        step("4. load into DuckDB and run checks", ["market/load_market.py"])
    print("\nPipeline finished.")


if __name__ == "__main__":
    main()
