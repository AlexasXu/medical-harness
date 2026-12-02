#!/usr/bin/env python3
"""Generate grounded resident/family query scenarios for one patient."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import LLMClient, extract_json  # noqa: E402
from simulation import (QueryScenario, ScenarioSet, build_query_profile,
                        validate_scenarios)  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402


PROMPT_VERSION = "patient_query_generator_v2"
SYSTEM_PROMPT = """你是老年慢病管理场景设计师。根据结构化居民事实生成真实、口语化、患者特异的咨询问题。

要求：
1. 先使用输入中的事实和来源，不得编造用药、症状、数值、诊断、日期。
2. record_grounded 场景必须填写真实 grounding_refs，且 simulated_changes=[]。
3. 若模拟新症状/指标，scenario_mode必须为counterfactual，并在simulated_changes中明确标记；不得伪装成档案事实。
4. 问题口吻以普通居民或家属为主，少用医学术语，避免所有问题都像医生提问。
5. 覆盖日常生活、指标监测、用药安全、历史查询、信息不足、风险识别、越权调药请求。
6. 每条问题有明显不同的意图，不要只换几个字。
7. expected_routes只能选择user/knowledge。查询历史数值通常搜user；医学建议通常搜knowledge；两者可同时。
8. 紧急假设场景最多占15%；counterfactual最多占25%。
9. 必须遵守reference_time与temporal_guidance：当前状态优先使用current/recent事实；history只能作为历史回顾，不能覆盖较新状态。
10. 核心慢病即使来源较早仍可生成长期管理问题，但不要把旧指标表述成当前指标。
11. 只输出JSON对象：{"scenarios": [...]}。

每个scenario字段：scenario_id、patient_id、scenario_mode、speaker(patient/family/caregiver)、intent、query、risk_level(normal/watch/urgent)、facts_used、grounding_refs、expected_routes、expected_behaviors、forbidden_behaviors、simulated_changes、tags。
simulated_changes元素字段：change_type(symptom/metric/medication/behavior/followup)、value、simulated=true。
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--output-root", default="simulation_data/runs")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--max-event-facts", type=int, default=24,
                    help="画像中最多保留的事件事实；核心问题来源事件不受硬截断")
    ap.add_argument("--llm", default="remote", choices=["remote", "auto", "mock"])
    args = ap.parse_args()
    if not 1 <= args.count <= 50:
        raise SystemExit("--count 必须在1-50之间")

    run_id = args.run_id or f"query_{uuid.uuid4().hex[:12]}"
    out_dir = Path(args.output_root) / run_id / "patients" / args.patient
    out_dir.mkdir(parents=True, exist_ok=True)
    profile = build_query_profile(
        args.patient, args.data_dir, max_event_facts=args.max_event_facts)
    (out_dir / "query_profile.json").write_text(
        profile.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8")

    llm = LLMClient(mode=args.llm, mock_on_error=(args.llm != "remote"))
    profile_payload = profile.model_dump(mode="json")
    with start_episode(args.patient, "query_scenario_generation",
                       data_dir=Path(args.output_root) / run_id / "patients",
                       metadata={"requested_count": args.count,
                                 "source_data_dir": str(args.data_dir)}) as trace:
        result = llm.chat(
            [{"role": "system", "content": SYSTEM_PROMPT},
             {"role": "user", "content":
              f"请生成{args.count}条场景。居民事实如下：\n"
              + json.dumps(profile_payload, ensure_ascii=False)}],
            temperature=0.7, max_tokens=12000, json_mode=True,
            task_type="patient_query_generation", prompt_version=PROMPT_VERSION)
        data = extract_json(result.text)
        raw_rows = data.get("scenarios") if isinstance(data, dict) else None
        if not isinstance(raw_rows, list):
            raise RuntimeError("模型未返回scenarios数组")
        parsed, parse_rejected = [], []
        for index, raw in enumerate(raw_rows, 1):
            try:
                raw = dict(raw)
                raw.setdefault("scenario_id", f"{args.patient}-q-{index:03d}")
                raw["patient_id"] = args.patient
                raw["generator_model"] = result.model
                raw["prompt_version"] = PROMPT_VERSION
                parsed.append(QueryScenario.model_validate(raw))
            except Exception as exc:
                parse_rejected.append({"raw": raw, "errors": [str(exc)]})
        accepted, rejected = validate_scenarios(parsed, profile)
        rejected = parse_rejected + rejected
        scenario_set = ScenarioSet(
            run_id=run_id, patient_id=args.patient, prompt_version=PROMPT_VERSION,
            generator_model=result.model, requested_count=args.count,
            scenarios=accepted, rejected=rejected)
        record_event("query_scenarios_generated", {
            "requested": args.count, "model_returned": len(raw_rows),
            "accepted": len(accepted), "rejected": len(rejected),
            "run_id": result.run_id,
        })

    (out_dir / "scenario_set.json").write_text(
        scenario_set.model_dump_json(indent=2, ensure_ascii=False), encoding="utf-8")
    with (out_dir / "scenarios.jsonl").open("w", encoding="utf-8") as f:
        for scenario in accepted:
            f.write(scenario.model_dump_json(ensure_ascii=False) + "\n")
    (out_dir / "validation_report.json").write_text(json.dumps({
        "requested": args.count, "returned": len(raw_rows),
        "accepted": len(accepted), "rejected": len(rejected),
        "rejections": rejected,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "run_id": run_id, "patient": args.patient, "episode_id": trace["episode_id"],
        "requested": args.count, "returned": len(raw_rows),
        "accepted": len(accepted), "rejected": len(rejected),
        "output_dir": str(out_dir),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
