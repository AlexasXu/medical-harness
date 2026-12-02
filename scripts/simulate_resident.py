#!/usr/bin/env python3
"""居民仿真：档案+种子生成问题，或居民与现有Harness自适应多轮对话。"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.resident_pipeline import (DEFAULT_SEEDS, load_seeds, run_patient,
                                          safe_component, write_json)


def print_live(event: dict) -> None:
    kind = event["event"]
    if kind == "questions_generating":
        print("正在结合居民信息，从种子生成开场问题…", flush=True)
    elif kind == "questions_ready":
        print(f"开场问题已就绪：{event['count']} 条。", flush=True)
        if not event["confirmed_plan_available"]:
            print("提示：没有已确认方案，不会把草稿当作医生已确认的安排。", flush=True)
    elif kind == "dialogue_start":
        print(f"\n开始模拟 · {event['scenario_id']}（种子：{event['seed_id']}）", flush=True)
    elif kind == "resident_generating":
        print(f"\n[第{event['round']}轮] 居民正在接着上一条回复想怎么问…", flush=True)
    elif kind == "agent_generating":
        print("[Agent 正在检索/回答…]", flush=True)
    elif kind == "message":
        label = "居民" if event["role"] == "user" else "Agent"
        is_mock = event.get("mode") == "mock" or event.get("simulator", {}).get("mode") == "mock"
        is_mock = is_mock or event.get("simulator", {}).get("model", "").startswith("mock:")
        print(f"\n[第{event['round']}轮 · {label}{' / Mock' if is_mock else ''}]\n{event['content']}", flush=True)
    elif kind == "dialogue_end":
        print(f"\n本段结束：{event['status']}，{event['completed_rounds']}轮，"
              f"原因：{event['stop_reason']}", flush=True)


def confirm_round(number: int) -> bool:
    if number == 1:
        return True
    try:
        response = input("\n回车继续下一轮，输入 q 暂停并保存：").strip().lower()
    except EOFError:
        return False
    return response not in ("q", "quit", "exit")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["questions", "dialogue"], required=True)
    parser.add_argument("--patient", action="append", required=True,
                        help="居民目录ID，可重复传入以处理多人；默认不自动扩大人数")
    parser.add_argument("--data-dir", default=os.environ.get("HARNESS_DATA_DIR", "patient_data"))
    parser.add_argument("--seeds", default=str(DEFAULT_SEEDS))
    parser.add_argument("--seed-id", action="append", help="只使用指定种子，可重复，例如 diet_pork / plan_diet")
    parser.add_argument("--count", type=int, default=12, help="每人问题数上限，不足时报告实际数量")
    parser.add_argument("--max-turns", type=int, default=12,
                        help="每段最多几轮居民+Agent对话，默认12；模型可提前结束，不要求聊满")
    parser.add_argument("--max-event-facts", type=int, default=0, help="0保留全部事件；正数优先近期及核心来源")
    parser.add_argument("--llm", choices=["remote", "mock"], default="remote")
    parser.add_argument("--model", default=None, help="同一个型号供两个独立角色使用；与角色模型参数互斥")
    parser.add_argument("--user-model", default=None, help="居民模拟模型：生成开场及所有后续用户发言")
    parser.add_argument("--agent-model", default=None, help="被测Harness Agent的模型：检索决策及回答")
    parser.add_argument("--embedder", choices=["hash", "compatible", "openai"], default="hash")
    parser.add_argument("--knowledge-dir", default=os.environ.get("HARNESS_KNOWLEDGE_DIR", "knowledge_base"))
    parser.add_argument("--output-root", default="simulation_data/resident_runs")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--resume", action="store_true", help="仅跳过配置和源档案一致且已完成的任务")
    parser.add_argument("--workers", type=int, default=1, help="居民级并行数，1-5；每人内部顺序对话")
    parser.add_argument("--online-tools", action="store_true", help="显式启用已配置的只读原始数据接口")
    parser.add_argument("--live", action="store_true", help="逐条实时显示居民和Agent消息（不是逐token流式输出）")
    parser.add_argument("--step", action="store_true", help="逐轮回车继续，q保存暂停；隐含--live")
    args = parser.parse_args()
    if args.model and (args.user_model or args.agent_model):
        parser.error("--model是两个角色的共同配置，不能与--user-model/--agent-model混用")
    if not 1 <= args.count <= 50:
        parser.error("--count必须为1-50")
    if not 1 <= args.max_turns <= 20 or not 1 <= args.workers <= 5:
        parser.error("--max-turns必须为1-20，--workers必须为1-5")
    if args.max_event_facts < 0:
        parser.error("--max-event-facts不能为负数")
    if args.resume and not args.run_id:
        parser.error("--resume需要指定原来的--run-id")
    args.live = args.live or args.step
    if args.live and (args.mode != "dialogue" or len(set(args.patient)) != 1 or args.workers != 1):
        parser.error("--live/--step用于单居民对话：--mode dialogue，--workers 1")
    os.environ["LLM_MAX_CONCURRENCY"] = str(min(5, max(1, int(os.environ.get("LLM_MAX_CONCURRENCY", "5")))))
    if not os.environ.get("LLM_REASONING_EFFORT", "").strip():
        os.environ["LLM_REASONING_EFFORT"] = "low"
    patients = list(dict.fromkeys(safe_component(p) for p in args.patient))
    run_id = safe_component(args.run_id or f"resident_{uuid.uuid4().hex[:12]}")
    run_root = Path(args.output_root) / run_id
    for patient in patients:
        source = (Path(args.data_dir) / patient).resolve()
        target = run_root.resolve()
        if target == source or source in target.parents:
            parser.error("模拟输出根目录不能放在真实居民目录内")
    seed_pack = load_seeds(args.seeds)
    if args.seed_id:
        ids = set(args.seed_id)
        unknown = ids - {seed["id"] for seed in seed_pack["seeds"]}
        if unknown:
            parser.error("未知seed-id：" + ", ".join(sorted(unknown)))
        seed_pack = {**seed_pack, "seeds": [seed for seed in seed_pack["seeds"] if seed["id"] in ids]}
    reports, failed = [], False
    if args.live:
        print("实时居民仿真（逐条消息显示，不是逐token流式输出）。", flush=True)
        if args.llm == "mock":
            print("注意：当前为Mock，开场/追问是离线样例，不是真实模型的自适应对话。", flush=True)

    def execute(patient):
        return run_patient(
            patient_id=patient, data_dir=Path(args.data_dir),
            output_dir=run_root / "patients" / patient, mode=args.mode,
            count=args.count, max_turns=args.max_turns, seed_pack=seed_pack,
            llm_mode=args.llm, model=args.model, embedder_kind=args.embedder,
            knowledge_dir=args.knowledge_dir, max_event_facts=args.max_event_facts,
            resume=args.resume, online_tools=args.online_tools,
            observer=print_live if args.live else None,
            before_round=confirm_round if args.step else None,
            user_model=args.user_model, agent_model=args.agent_model)

    def collect(patient, operation):
        nonlocal failed
        try:
            report = operation()
            if not report["accepted_questions"] or any(
                    d["status"] == "failed" for d in report["dialogues"]):
                failed = True
        except Exception as exc:
            # Do not print remote response bodies or credentials into batch logs.
            report = {"patient_id": patient, "status": "failed", "error_type": type(exc).__name__,
                      "error": str(exc) if isinstance(exc, (ValueError, FileNotFoundError, FileExistsError))
                      else "执行失败，请检查隔离目录中的轨迹；远程调用错误不会降级为mock"}
            failed = True
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)

    if args.live:
        # Run on the main thread so input() and Ctrl+C control the actual dialogue.
        collect(patients[0], lambda: execute(patients[0]))
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            tasks = {pool.submit(execute, patient): patient for patient in patients}
            for task in as_completed(tasks):
                collect(tasks[task], task.result)
    write_json(run_root / "summary.json", {
        "run_id": run_id, "mode": args.mode, "llm_mode": args.llm,
        "status": "failed" if failed else "paused" if any(
            r.get("status") == "paused" for r in reports) else "complete", "patients": reports})
    print(f"汇总：{run_root / 'summary.json'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
