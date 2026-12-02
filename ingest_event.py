#!/usr/bin/env python3
"""增量事件录入：新发生的事件 → LLM 分层摘要（层①）→ raw_events + episodic memory（+ 可选 CGA 增量）。

支持"后面新增的事件也可以做摘要"的场景：随访/评估/就诊等新记录随时进来，当场摘要入库。

用法：
    # 方式一：直接传文本
    .venv/bin/python ingest_event.py --patient p001 \
        --occurred-at "2026-07-20 10:00:00" --event-type followup \
        --raw "今日查房：长辈精神可，血压128/78mmHg，血氧96%，进食软食半碗，无不适。"

    # 方式二：传 JSON 文件
    .venv/bin/python ingest_event.py --patient p001 \
        --file 新随访.json
    # 新随访.json: {"occurred_at": "...", "event_type": "followup",
    #               "category": "随访", "raw": "..."}

选项：
    --no-cga-update   跳过 CGA 增量快照（快速录入，只进 episodic）
    --dry-run         只打印摘要与将要写入的内容，不落盘
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import get_args

sys.path.insert(0, str(Path(__file__).parent))

from build_initial_cga import first_sentence, problem_match_terms  # noqa: E402
from embedder import get_embedder  # noqa: E402
from lifestyle_profile_update import apply_followup  # noqa: E402
from llm_client import LLMClient, summarize_events  # noqa: E402
from memory_store import CGAProfileStore, EpisodicMemoryStore, LifestyleProfileStore  # noqa: E402
from schemas import EpisodicMemoryEntry, LifestyleProfile  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402

# event_type 单一事实源：从 schema Literal 派生（不再双份维护）
EVENT_TYPES = get_args(EpisodicMemoryEntry.model_fields["event_type"].annotation)
# ingest 面向真实世界事件；chat/plan 是会话内部类型、lifestyle_signal 由 harness 写入、
# plan_review_feedback 由 plan_review.py 写入，CLI 不暴露
INGEST_EVENT_TYPES = [t for t in EVENT_TYPES
                      if t not in {"chat", "plan", "lifestyle_signal", "plan_review_feedback"}]


def load_input(args) -> dict:
    if args.file:
        data = json.loads(Path(args.file).read_text())
        if not isinstance(data, dict):
            raise ValueError("JSON 文件需为对象：{\"occurred_at\", \"event_type\", \"raw\", ...}")
        return data
    if not args.raw:
        raise SystemExit("需要 --raw 文本或 --file JSON 之一")
    return dict(occurred_at=args.occurred_at, event_type=args.event_type,
                category=args.category or "随访", raw=args.raw)


def next_seq(raw_dir: Path) -> int:
    existing = [int(p.stem.split("_")[1]) for p in raw_dir.glob("event_*.json")]
    return (max(existing) + 1) if existing else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="增量事件录入（LLM 摘要 + 入记忆）")
    ap.add_argument("--patient", default="demo-resident")
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--embedder", default="auto", choices=["auto", "compatible", "openai", "hash"])
    ap.add_argument("--llm", default="auto", choices=["auto", "remote", "mock"])
    ap.add_argument("--today", default="2026-07-10")
    ap.add_argument("--occurred-at", default=None, help="事件发生时间（YYYY-MM-DD HH:MM:SS）")
    ap.add_argument("--event-type", default="followup", choices=INGEST_EVENT_TYPES)
    ap.add_argument("--category", default=None)
    ap.add_argument("--raw", default=None, help="事件原始文本")
    ap.add_argument("--file", default=None, help="事件 JSON 文件")
    ap.add_argument("--no-cga-update", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    cga_store = CGAProfileStore(str(pdir))
    profile = cga_store.load()
    if profile is None:
        sys.exit(f"未找到画像 {pdir / 'cga_profile.json'}，请先运行 build_initial_cga.py")

    inp = load_input(args)
    occurred_at = (inp.get("occurred_at") or args.occurred_at or
                   f"{args.today} 00:00:00").strip()
    event_type = (inp.get("event_type") or args.event_type).strip()
    if event_type not in EVENT_TYPES:  # 堵住 --file 路径绕过 choices 校验
        sys.exit(f"非法 event_type：{event_type!r}（可选：{'、'.join(INGEST_EVENT_TYPES)}）")
    raw = (inp.get("raw") or "").strip()
    if not raw:
        sys.exit("缺少 raw 内容")
    event = dict(event_id=f"evt-new-{next_seq(pdir / 'raw_events'):03d}",
                 occurred_at=occurred_at, event_type=event_type,
                 category=(inp.get("category") or args.category or "随访"),
                 summary=first_sentence(raw), raw=raw, confidence=0.7)

    episode_cm = start_episode(args.patient, "followup_ingestion", data_dir=args.data_dir,
                               metadata={"channel": "cli", "dry_run": args.dry_run})
    trace = episode_cm.__enter__()
    record_event("followup_submitted", event)

    # ① 层①事件摘要（LLM；不可达回退首句）
    llm = LLMClient(mode=args.llm)
    s = summarize_events(llm, [event]).get(event["event_id"])
    if s:
        event["summary"] = s["summary"] or event["summary"]
        if s["category"]:
            event["category"] = s["category"]
        event["key_points"] = s["key_points"]
        print(f"[summarize] LLM 摘要：{event['summary']}")
        print(f"           要点：{'；'.join(event['key_points'])}")
    else:
        print("[summarize] LLM 不可达，回退原文首句")

    # ② 问题关联（按画像问题的 keywords/名称匹配）
    problems = [p.model_dump() for p in profile.latest_problems()]
    text = raw + event["summary"]
    linked = [p["problem_id"] for p in problems
              if any(c in text for c in problem_match_terms(p))]

    if args.dry_run:
        print(f"[dry-run] 将写入 event_id={event['event_id']} category={event['category']} "
              f"关联问题={linked}")
        record_event("ingestion_dry_run", {"linked_problem_ids": linked})
        episode_cm.__exit__(None, None, None)
        return

    # ③ 落盘 raw_events + episodic
    seq = next_seq(pdir / "raw_events")
    doc = {"event_id": event["event_id"], "occurred_at": occurred_at,
           "event_type": event_type, "category": event["category"],
           "summary": event["summary"], "raw_text": raw, "confidence": 0.7}
    if event.get("key_points"):
        doc["key_points"] = event["key_points"]
    (pdir / "raw_events" / f"event_{seq:04d}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2))

    embedder = get_embedder(args.embedder)
    store = EpisodicMemoryStore(embedder.dim, str(pdir))
    entry = EpisodicMemoryEntry(
        entry_id=f"ep-{seq:04d}", occurred_at=occurred_at, event_type=event_type,
        category=event["category"], summary=event["summary"], detail=raw[:500],
        linked_problem_ids=linked,
        embedding_text=f"{event['category']} | {event['summary']} | {raw[:200]} | "
                       f"关联问题：{'、'.join(by_name(problems, i) for i in linked)}",
        source_ref=f"raw_events/event_{seq:04d}.json",
        confidence=0.7, derived_from_llm=False).model_dump()
    vec = embedder.embed([entry["embedding_text"]])[0]
    store.add(entry, vec.tolist())
    record_event("event_persisted", {"event": doc, "episodic_entry_id": entry["entry_id"],
                                      "linked_problem_ids": linked})
    print(f"[memory] 已写入 episodic（{entry['entry_id']}，共 {store.count} 条）"
          f"｜关联问题：{linked}")

    # ④ CGA + 生活画像增量（路径 B：一次 LLM 调用双路由；--no-cga-update 一并跳过）
    if args.no_cga_update:
        print("[cga]    跳过增量快照（--no-cga-update）")
        record_event("profile_update_skipped", {"reason": "no_cga_update"})
        episode_cm.__exit__(None, None, None)
        return
    if llm.mode == "mock":
        print("[cga]    LLM 不可达（mock 模式），跳过 CGA/lifestyle 增量")
        record_event("profile_update_skipped", {"reason": "llm_mock"})
        episode_cm.__exit__(None, None, None)
        return
    lifestyle_store = LifestyleProfileStore(str(pdir))
    lifestyle = lifestyle_store.load() or LifestyleProfile(patient_id=args.patient)
    n_cga, n_life = apply_followup(llm, event, profile, cga_store, lifestyle, lifestyle_store)
    print(f"[cga]    CGA 增量 {n_cga} 个领域、生活画像 {n_life} 个领域已写入"
          f"（as_of={occurred_at}）")
    record_event("profile_updated", {"cga_domains": n_cga, "lifestyle_domains": n_life})
    episode_cm.__exit__(None, None, None)
    print(f"[trajectory] episode={trace['episode_id']}")


def by_name(problems: list[dict], pid: str) -> str:
    return next((p["name"] for p in problems if p["problem_id"] == pid), pid)


if __name__ == "__main__":
    main()
