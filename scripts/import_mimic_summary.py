#!/usr/bin/env python3
"""Import a MIMIC-derived text/summary CSV into Harness benchmark cases."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.mimic_summary import import_mimic_summary_csv  # noqa: E402


DEFAULT_INPUT = (
    "data/open_ehr/kaggle/datasets/mehrnooshazizi/mimic-iv-dataset/versions/1/"
    "mimic_iv_summarization_test_dataset_shortened.csv"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default="data/mimic_summary_import")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--reference-date", default="2023-01-31",
        help="仅作技术锚点；源CSV没有独立可靠的事件日期",
    )
    args = parser.parse_args()

    cases, report = import_mimic_summary_csv(
        args.input, limit=args.limit, reference_date=args.reference_date)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, case in enumerate(cases, 1):
        path = output_dir / f"{index:04d}_{case['patient']['id']}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({
            "case_id": case["patient"]["id"],
            "source_row": case["source"]["source_row"],
            "input_chars": len(case["events"][0]["raw"]),
            "reference_chars": len(case["benchmark_target"]["reference_summary"]),
            "file": path.name,
        })
    report["manifest"] = manifest
    report_path = output_dir / "import_report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset": report["dataset"],
        "source_rows_scanned": report["source_rows_scanned"],
        "cases_exported": report["cases_exported"],
        "skipped": report["skipped"],
        "output_dir": str(output_dir),
        "report": str(report_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
