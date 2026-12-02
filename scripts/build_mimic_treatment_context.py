#!/usr/bin/env python3
"""Extract administered-dose/route and completed-fluid sidecar for a fixed cohort."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forecasting.treatment import build_treatment_context


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=Path("data/open_ehr/mimic-iv-3.1"))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_treatment_context(args.dataset_dir, args.source_dir, args.output_dir),
                     ensure_ascii=False, indent=2))
