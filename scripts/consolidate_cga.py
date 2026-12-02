#!/usr/bin/env python3
"""Consolidate synonymous health problems produced by chunked CGA extraction."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import LLMClient, extract_json  # noqa: E402
from memory_store import CGAProfileStore  # noqa: E402
from schemas import HealthProblem  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402


PROMPT = """你是老年健康问题清单的数据治理器。请合并输入中语义相同或上下位关系明显重叠的问题。
要求：
- 只能合并，不得新增输入中不存在的疾病、诊断、证据、药物或行动。
- 如“糖尿病/2型糖尿病”“血压升高/血压偏高”应合为一个规范问题。
- 合并后保留全部不重复 evidence、source_events、keywords、action_plan。
- category 只能是 acute/chronic/tumor/risk/other；confidence 取有证据支持的合理值，不得超过输入最大值。
- problem_id 使用输入中最具体问题的 ID；priority 从1开始按临床重要性重新排序。
- 只输出 JSON：{"problems": [{"problem_id":"...","name":"...","category":"chronic","control_status":"...","evidence":[],"medication_note":null,"key_focus":"...","action_plan":[],"confidence":0.8,"derived_from_llm":true,"source_events":[],"priority":1,"keywords":[]}]}
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--data-dir", default="simulation_data/annotation_trial")
    ap.add_argument("--llm", default="remote", choices=["auto", "remote"])
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    store = CGAProfileStore(str(pdir))
    profile = store.load()
    if profile is None:
        raise SystemExit(f"未找到 {pdir / 'cga_profile.json'}")

    unique = {}
    for snap in profile.domains:
        for problem in snap.problems:
            unique.setdefault(problem.problem_id, problem.model_dump(mode="json"))
    before = list(unique.values())
    if not before:
        raise SystemExit("当前 CGA 没有健康问题")

    llm = LLMClient(mode=args.llm, mock_on_error=False)
    with start_episode(args.patient, "cga_consolidation", data_dir=args.data_dir,
                       metadata={"problem_count_before": len(before)}):
        result = llm.chat(
            [{"role": "system", "content": PROMPT},
             {"role": "user", "content": json.dumps({"problems": before}, ensure_ascii=False)}],
            temperature=0.0, max_tokens=5000, json_mode=True,
            task_type="cga_problem_consolidation",
            prompt_version="cga_problem_consolidation_v1",
        )
        data = extract_json(result.text)
        rows = data.get("problems") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows:
            raise RuntimeError("模型未返回有效 problems 数组")
        consolidated = [HealthProblem.model_validate(x) for x in rows]

        valid_sources = {s for p in before for s in p.get("source_events", [])}
        for problem in consolidated:
            if not set(problem.source_events).issubset(valid_sources):
                raise RuntimeError(f"问题 {problem.name} 含输入中不存在的来源事件")
        if len(consolidated) > len(before):
            raise RuntimeError("归并后问题数量反而增加，拒绝写入")

        by_domain = defaultdict(list)
        old_domain = {p.problem_id: snap.domain for snap in profile.domains for p in snap.problems}
        for problem in consolidated:
            domain = old_domain.get(problem.problem_id, "medical")
            by_domain[domain].append(problem)
        for snap in profile.domains:
            snap.problems = by_domain.get(snap.domain, [])
        store.save(profile)
        record_event("cga_consolidated", {
            "before": [{"problem_id": x["problem_id"], "name": x["name"]} for x in before],
            "after": [{"problem_id": x.problem_id, "name": x.name} for x in consolidated],
            "run_id": result.run_id,
        })

    print(json.dumps({
        "patient": args.patient,
        "before": len(before),
        "after": len(consolidated),
        "problems": [{"priority": x.priority, "category": x.category,
                      "name": x.name, "sources": x.source_events} for x in consolidated],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
