#!/usr/bin/env python3
"""Import FHIR R4 Bundle/Bulk NDJSON into Harness canonical EHR files."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from adapters.fhir_r4 import import_fhir_source  # noqa: E402


def _safe_id(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", value)[:120]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="FHIR Bulk NDJSON目录、NDJSON文件、FHIR JSON或Bundle")
    parser.add_argument("--output-dir", default="data/fhir_import")
    parser.add_argument("--min-age", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--as-of", default=None, help="年龄和时间轴参考日期 YYYY-MM-DD；默认各患者最新事件")
    args = parser.parse_args()

    cases, report = import_fhir_source(
        args.input, min_age=args.min_age, limit=args.limit, as_of=args.as_of)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, case in enumerate(cases, 1):
        patient_id = str(case["patient"]["id"])
        path = output_dir / f"{index:03d}_{_safe_id(patient_id)}.json"
        path.write_text(json.dumps(case, ensure_ascii=False, indent=2), encoding="utf-8")
        manifest.append({
            "patient_id": patient_id,
            "age": case["patient"]["age"],
            "reference_date": case["reference_date"],
            "events": len(case["events"]),
            "file": path.name,
        })
    report["manifest"] = manifest
    (output_dir / "import_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
