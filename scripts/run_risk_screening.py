#!/usr/bin/env python3
"""Run versioned deterministic risk-screening tools for one patient."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from memory_store import (CGAProfileStore, LifestyleProfileStore,  # noqa: E402
                          RiskAssessmentStore)
from schemas import LifestyleProfile  # noqa: E402
from screening_tools import (CALCULATORS, prior_reported_overrides,  # noqa: E402
                             resolve_patient_facts, run_screenings)
from trajectory import record_event, start_episode  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="确定性临床风险筛查")
    parser.add_argument("--patient", required=True)
    parser.add_argument("--data-dir", default="patient_data")
    parser.add_argument("--as-of", default=date.today().isoformat())
    parser.add_argument("--tool", action="append", choices=sorted(CALCULATORS),
                        help="可重复；不填则运行全部")
    parser.add_argument("--answers", help="补录问卷JSON对象；不会把未知项默认为否")
    parser.add_argument("--persist", action="store_true")
    args = parser.parse_args()

    pdir = Path(args.data_dir) / args.patient
    profile = CGAProfileStore(str(pdir)).load()
    if profile is None:
        raise SystemExit(f"未找到患者画像：{pdir / 'cga_profile.json'}")
    lifestyle = (LifestyleProfileStore(str(pdir)).load() or
                 LifestyleProfile(patient_id=args.patient))
    store = RiskAssessmentStore(str(pdir))
    answers = prior_reported_overrides(store.load())
    if args.answers:
        payload = json.loads(Path(args.answers).read_text())
        if not isinstance(payload, dict):
            raise SystemExit("--answers 必须是JSON对象")
        answers.update(payload)

    with start_episode(args.patient, "risk_screening", data_dir=args.data_dir,
                       metadata={"channel": "cli", "as_of": args.as_of}) as trace:
        facts = resolve_patient_facts(pdir, profile, lifestyle, args.as_of, answers)
        record_event("risk_inputs_resolved", {
            "available_fields": sorted(k for k, v in facts.items()
                                       if not k.startswith("_") and v is not None),
            "tools": args.tool or list(CALCULATORS),
        })
        results = run_screenings(args.patient, facts, args.as_of, args.tool)
        for result in results:
            record_event("risk_assessment_completed", result.model_dump(mode="json"))
        if args.persist:
            store.append(results)
            record_event("risk_assessments_persisted", {
                "path": str(store.path), "assessment_ids": [r.assessment_id for r in results]})

    print(json.dumps({
        "patient_id": args.patient, "as_of": args.as_of,
        "persisted": args.persist, "trajectory_episode": trace["episode_id"],
        "results": [r.model_dump(mode="json") for r in results],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
