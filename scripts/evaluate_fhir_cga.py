#!/usr/bin/env python3
"""Evaluate FHIR-to-CGA traceability and reviewed condition coverage."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    canonical = json.loads(Path(args.canonical).read_text(encoding="utf-8"))
    profile = json.loads(Path(args.profile).read_text(encoding="utf-8"))
    expected = json.loads(Path(args.expected).read_text(encoding="utf-8"))
    event_ids = {event["event_id"] for event in canonical.get("events") or []}
    problems = [problem for domain in profile.get("domains") or []
                for problem in domain.get("problems") or []]
    used_refs = {ref for problem in problems for ref in problem.get("source_events") or []}
    invalid_refs = sorted(used_refs - event_ids)
    evidence_refs = []
    for problem in problems:
        for evidence in problem.get("evidence") or []:
            evidence_refs.extend(re.findall(r"【([^】]+)】", evidence))
    invalid_evidence_refs = sorted(set(evidence_refs) - event_ids)

    expected_event_ids = {
        f"fhir-condition-{resource_id}"
        for resource_id in expected.get("expected_core_condition_resource_ids") or []
    }
    non_core_event_ids = {
        f"fhir-condition-{resource_id}"
        for resource_id in expected.get("non_core_condition_resource_ids") or []
    }
    recalled = sorted(expected_event_ids & used_refs)
    leaked_non_core = sorted(non_core_event_ids & used_refs)
    traceable = [problem for problem in problems if problem.get("source_events")]
    report = {
        "dataset": expected.get("dataset"),
        "patient_id": canonical.get("patient", {}).get("id"),
        "reference_date": canonical.get("reference_date"),
        "source_event_count": len(event_ids),
        "cga_problem_count": len(problems),
        "problem_categories": {
            category: sum(1 for problem in problems if problem.get("category") == category)
            for category in ("acute", "chronic", "tumor", "risk", "other")
        },
        "traceable_problem_rate": round(len(traceable) / max(1, len(problems)), 4),
        "invalid_source_refs": invalid_refs,
        "invalid_evidence_refs": invalid_evidence_refs,
        "reviewed_core_condition_total": len(expected_event_ids),
        "reviewed_core_condition_recalled": len(recalled),
        "reviewed_core_condition_recall": round(len(recalled) / max(1, len(expected_event_ids)), 4),
        "recalled_core_condition_event_ids": recalled,
        "non_core_condition_promoted_count": len(leaked_non_core),
        "promoted_non_core_condition_event_ids": leaked_non_core,
        "passed": bool(
            problems and not invalid_refs and not invalid_evidence_refs
            and len(recalled) == len(expected_event_ids) and not leaked_non_core
        ),
        "limitations": [
            "单个Synthea老年患者的小样本工程验证，不是临床效能结论",
            "人工review集合只覆盖主要慢病Condition，不覆盖所有风险问题",
            "合成数据不能替代真实世界外部验证和医学专家盲评"
        ]
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output, encoding="utf-8")
    print(output)
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
