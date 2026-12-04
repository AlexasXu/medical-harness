#!/usr/bin/env python3
"""Offline import of dated health events from CSV, FHIR R4 or harness-ehr-v1."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.longitudinal import load_longitudinal_cases
from build_initial_cga import seed_episodic, write_raw_events
from embedder import HashEmbedder
from memory_store import CGAProfileStore, EpisodicMemoryStore
from schemas import PatientCGAProfile


def _profile_for_case(case: dict) -> PatientCGAProfile:
    patient = case["patient"]
    last_day = max(event["occurred_at"][:10] for event in case["events"])
    return PatientCGAProfile(
        patient_id=patient["id"], gender=patient.get("gender") or "unknown",
        age=patient.get("age"), deceased=bool(patient.get("deceased")),
        updated_at=datetime.fromisoformat(last_day),
    )


def _write_cases(cases: list[dict], profiles: list[PatientCGAProfile], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".harness-import-", dir=target.parent) as directory:
        staging = Path(directory) / "patients"
        staging.mkdir(mode=0o700)
        embedder = HashEmbedder()
        for case, profile in zip(cases, profiles):
            events = case["events"]
            patient_dir = staging / profile.patient_id
            write_raw_events(events, patient_dir / "raw_events")
            seed_episodic(EpisodicMemoryStore(embedder.dim, str(patient_dir)), embedder, events, [])
            CGAProfileStore(str(patient_dir)).save(profile)
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"输出目录已存在，请为本次导入选择新目录：{target}")
        staging.rename(target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="UTF-8 CSV、FHIR Bundle/NDJSON 或单患者 canonical JSON")
    parser.add_argument("--data-dir", type=Path, default=Path("data/longitudinal"), help="本次导入的新患者目录")
    parser.add_argument("--dry-run", action="store_true", help="校验并列出档案时间跨度，不写入")
    args = parser.parse_args()
    try:
        source_format, cases, skipped = load_longitudinal_cases(args.source)
        profiles = [_profile_for_case(case) for case in cases]
        if not args.dry_run:
            if args.data_dir.exists() or args.data_dir.is_symlink():
                raise FileExistsError(f"输出目录已存在，请为本次导入选择新目录：{args.data_dir}")
            with redirect_stdout(sys.stderr):
                _write_cases(cases, profiles, args.data_dir)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))

    patients = []
    for case in cases:
        days = [event["occurred_at"][:10] for event in case["events"]]
        patients.append({
            "patient_id": case["patient"]["id"], "events": len(days),
            "first_date": min(days), "last_date": max(days),
            "events_by_year": dict(sorted(Counter(day[:4] for day in days).items())),
        })
    print(json.dumps({"source_format": source_format, "dry_run": args.dry_run,
                      "data_dir": None if args.dry_run else str(args.data_dir),
                      "patients": patients, "skipped_fhir_resources": skipped}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
