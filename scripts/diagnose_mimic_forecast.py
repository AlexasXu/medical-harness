#!/usr/bin/env python3
"""Generate validation-only error analysis without opening test predictions."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.diagnostics import diagnose_run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose_run(args.run_dir)
    print(f"[diagnostics] validation patients={result['patients']}; saved {args.run_dir/'diagnostic_report.json'}")
