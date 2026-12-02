#!/usr/bin/env python3
"""Compare already-audited 1/2/3-layer GRU runs on an identical dataset."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forecasting.depth_study import summarize_depth_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=ROOT/"simulation_data/mimic_forecast_depths/depth_report.json")
    args = parser.parse_args()
    result = summarize_depth_runs(args.run_dir, args.output)
    print(json.dumps({"layers": [r["num_layers"] for r in result["runs"]],
                      "selected_by_validation": {k: v["num_layers"] for k,v in result["selected_by_validation"].items()},
                      "output": str(args.output)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
