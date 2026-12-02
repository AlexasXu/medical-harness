#!/usr/bin/env python3
"""Restore the latest pre-consolidation CGA problem list from its trajectory."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory_store import CGAProfileStore, PlanVersionStore  # noqa: E402
from schemas import HealthProblem  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--data-dir", default="simulation_data/annotation_trial")
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    events_path = pdir / "trajectory" / "events.jsonl"
    rows = [json.loads(x) for x in events_path.read_text(encoding="utf-8").splitlines()]
    runs = [x for x in rows if x.get("event_type") == "model_run" and
            x.get("payload", {}).get("task_type") == "cga_problem_consolidation"]
    if not runs:
        raise SystemExit("没有可恢复的归并轨迹")
    prompt_text = runs[-1]["payload"]["prompt"].get("content")
    messages = json.loads(prompt_text)
    user_message = next(m["content"] for m in reversed(messages) if m.get("role") == "user")
    before = json.loads(user_message).get("problems")
    if not isinstance(before, list) or not before:
        raise RuntimeError("归并轨迹中没有有效的原问题清单")
    problems = [HealthProblem.model_validate(x) for x in before]

    cga_store = CGAProfileStore(str(pdir))
    profile = cga_store.load()
    if profile is None:
        raise SystemExit("CGA 文件不存在")
    current_domain = {p.problem_id: s.domain for s in profile.domains for p in s.problems}
    # Consolidation kept one representative ID per synonym group. For restored IDs,
    # infer the domain from category; cognitive names stay in cognitive.
    by_domain = defaultdict(list)
    for problem in problems:
        domain = current_domain.get(problem.problem_id)
        if domain is None:
            domain = "cognitive" if "认知" in problem.name else "medical"
        by_domain[domain].append(problem)

    with start_episode(args.patient, "cga_consolidation_rollback", data_dir=args.data_dir,
                       metadata={"restored_problem_count": len(problems)}):
        for snapshot in profile.domains:
            snapshot.problems = by_domain.get(snapshot.domain, [])
        cga_store.save(profile)

        superseded = []
        plan_store = PlanVersionStore(str(pdir))
        plan_set = plan_store.load()
        if plan_set:
            for version in plan_set.versions:
                if version.status == "draft":
                    version.status = "superseded"
                    version.superseded_at = datetime.now()
                    version.superseded_by = "cga-consolidation-rollback"
                    superseded.append(f"{version.plan_id}-v{version.version}")
            plan_store.save(plan_set)
        record_event("cga_consolidation_rolled_back", {
            "restored": [{"problem_id": p.problem_id, "name": p.name} for p in problems],
            "superseded_drafts": superseded,
        })

    print(json.dumps({
        "patient": args.patient,
        "restored_problem_count": len(problems),
        "problems": [p.name for p in problems],
        "superseded_drafts": superseded,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
