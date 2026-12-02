#!/usr/bin/env python3
"""Harness 交互主循环：CGA 画像 → 记忆检索 → Policy LLM → Guardrail → 写回。

用法：
    .venv/bin/python harness_loop.py --patient p001
    .venv/bin/python harness_loop.py --patient p001 --embedder openai --llm remote

交互命令：
    /end    结束会话（触发写回：会话条目入 episodic memory + CGA 增量快照）
    /save   立即写回（不结束）
    /debug  显示本轮检索召回明细
    /history 查看当前会话消息
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent))

from embedder import get_embedder  # noqa: E402
from llm_client import (  # noqa: E402
    LLMClient, check_diagnosis_statements, extract_json, guardrail_system_note,
    soften_output,
)
from lifestyle_profile_update import (  # noqa: E402
    extract_lifestyle_signals, maybe_aggregate, write_signals_to_episodic,
)
from memory_store import (  # noqa: E402
    CGAProfileStore, EpisodicMemoryStore, LifestyleProfileStore, PlanVersionStore,
    RiskAssessmentStore,
)
from schemas import (  # noqa: E402
    CGADomainSnapshot, EpisodicMemoryEntry, LifestyleProfile, PatientCGAProfile,
    PlanVersionSet,
)
from search_agent import (  # noqa: E402
    _dedupe, answer_with_search_tools, plan_searches, results_block,
)
from search_tool import SearchEngine  # noqa: E402
from screening_tools import risk_context  # noqa: E402
from medical_api_tools import load_medical_tools  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402


def profile_context(profile: PatientCGAProfile, today: str) -> str:
    """CGA 画像 → prompt 上下文（最新快照 + 低置信度问题单独标注）。"""
    lines = [f"# 患者状态\n患者 {profile.patient_id}｜{'女' if profile.gender == '女' else profile.gender}"
             f"｜{profile.age or '?'}岁｜参考日期 {today}"]
    if profile.deceased:
        lines.append("状态：患者已故。以下内容均为病史回顾；若用户要求生成'当前照护计划'，"
                     "应说明病史截止并转为回顾性分析。\n")
    else:
        lines.append("状态：在册（现症照护）。\n")
    low_conf = []
    for domain in ["medical", "functional", "cognitive", "nutrition", "medication", "psychosocial"]:
        snap = profile.latest_snapshot(domain)
        if not snap:
            continue
        lines.append(f"## CGA 领域：{domain}（{snap.as_of.date()}，置信度 {snap.confidence:.2f}）")
        lines.append(snap.summary)
        for p in profile.effective_problems(domain):
            ev = "；".join(p.evidence[:3])
            if p.confidence < 0.6:
                low_conf.append(p)
                continue  # 不作为决策依据，最后单独列出
            lines.append(f"- [{p.category}] {p.name}｜{p.control_status}｜priority={p.priority}")
            if ev:
                lines.append(f"  证据：{ev}")
            if p.source_events:
                lines.append(f"  来源事件：{'、'.join(p.source_events[:5])}")
            lines.append(f"  重点：{p.key_focus}｜建议：{'；'.join(p.action_plan[:2])}")
            if p.medication_note:
                lines.append(f"  用药：{p.medication_note}")
    if low_conf:
        lines.append("\n## 低置信度信息（不得作为决策依据，仅备注存在）")
        for p in low_conf:
            lines.append(f"- {p.name}：{p.control_status}")
    return "\n".join(lines)


# 生活画像 → prompt 上下文（§3.2.2：当前有效值由代码层按 authority 规则算好，
# 直接注入不走 agentic search —— 决策必需的核心状态不能是可选的）
SOURCE_LABELS = {
    "family_doctor_followup": "医生随访",
    "inferred_chat": "对话推断",
    "user_self_report": "用户自述",
    "device_data": "设备数据",
}


def lifestyle_context(lifestyle: LifestyleProfile, today: str) -> str:
    """生活画像当前有效值（全局权威优先；低置信度单独标注）。"""
    lines = [f"# 生活画像（当前有效值，权威度优先）｜参考日期 {today}"]
    any_ = False
    for d, snap in lifestyle.all_effective_values().items():
        if snap is None:
            continue
        any_ = True
        fields = snap.fields.get("summary", "") or str(snap.fields)[:80]
        label = SOURCE_LABELS.get(snap.source, snap.source)
        line = f"- {d}（{label} {snap.as_of.date()}，conf {snap.confidence:.2f}）：{fields}"
        if snap.confidence < 0.6:
            line += " ⚠️低置信度，仅供参考"
        lines.append(line)
    if not any_:
        lines.append("  （暂无生活画像记录）")
    return "\n".join(lines)


def plan_context(plans: PlanVersionSet) -> str:
    """当前生效计划 → prompt 上下文。

    ★ 硬 Guardrail：只读 plans.current_confirmed()（数据层已过滤 draft/superseded），
    此处没有任何模型自觉可言。无确认方案时不给任何草稿线索（提了反而诱导模型引用）。"""
    cur = plans.current_confirmed()
    if cur is None:
        return "# 当前生效计划\n（无。不得以任何未确认/历史方案作为执行依据。）"
    return (f"# 当前生效计划（已确认 v{cur.version}，确认于 {cur.confirmed_at.date()}）\n"
            f"## {cur.title}\n{cur.content}")


def build_system_prompt(profile: PatientCGAProfile, lifestyle: LifestyleProfile,
                        today: str, plans: Optional[PlanVersionSet] = None,
                        risk_assessments=None) -> str:
    return (
        "你是一位面向居民和家属的日常健康助手。你可以参考患者画像、既往记录和已确认方案，但要像可靠、亲切的生活健康顾问一样交流，不要把每个问题都回答成医生会诊或正式病历。\n"
        "回答要求：先直接回答用户眼前的问题，再给少量、简单、可执行的建议；结合患者情况时只提最相关的 1-2 个背景，不要罗列全部疾病。日常饮食、作息、运动问题优先使用通俗表达和弹性建议（如少量、少油少盐、搭配蔬菜），除非用户明确要求或检索结果有依据，不要主动堆砌精确克数、化验项目、指南年份和复杂术语。\n"
        "引用要求：只有确实使用了检索到的患者记录或医学知识时才引用；引用用简短的“根据7月6日血压记录”或“参考相关指南”即可，禁止编造文献名称、年份、数字或来源。当前已确认方案只在与问题直接相关时简要提醒，不要整段复述。\n"
        "语气和分级：普通问题保持温和、自然、简洁（通常 2-5 段或要点）；用户问‘能不能吃/怎么做’时先给可行做法，不要先说‘不建议’或连续警告。只有出现明确急症信号、用户询问用药/检查/方案，或风险确实较高时，才增加医疗提醒、就医建议和必要的依据。不要用确定性诊断口吻，也不要制造焦虑。\n\n"
        + profile_context(profile, today) + "\n\n"
        + lifestyle_context(lifestyle, today) + "\n\n"
        + risk_context(risk_assessments) + "\n\n"
        + plan_context(plans or PlanVersionSet(patient_id="")) + "\n\n"
        + guardrail_system_note() + "\n"
        "# 输出风格\n普通日常问题没有固定栏目或固定句式，按问题自然组织即可：可以用一两句话、短段落或要点回答，重点是亲切、清楚、不过度医疗化。只有在随访总结、健康计划、用药/检查建议等正式任务中，才使用更结构化的格式。"
    )


def run_writeback(profile: PatientCGAProfile, cga_store: CGAProfileStore,
                  lifestyle: LifestyleProfile, lifestyle_store: LifestyleProfileStore,
                  store: EpisodicMemoryStore, embedder, llm: LLMClient,
                  working_memory: list[dict], focus: str, retrieved: list[dict],
                  today: str) -> None:
    """会话结束写回：① 会话条目入 episodic；② CGA 增量；③ 生活信号入 episodic；④ 窗口聚合。"""
    print("\n[writeback] 正在写回…")
    # ① 会话条目（本地即可完成，不需要 LLM）
    seq = len(store.all_entries()) + 1
    entry = EpisodicMemoryEntry(
        entry_id=f"ep-ws-{datetime.now():%Y%m%d%H%M%S}",
        occurred_at=f"{today} {datetime.now():%H:%M:%S}",
        event_type="chat",
        category=focus.split(" ")[0][:12] if focus else "会话",
        summary=f"管理方案讨论：{focus[:50]}",
        detail=f"用户：{focus[:200]}\n方案：{working_memory[-1]['content'][:300] if working_memory else ''}",
        linked_problem_ids=list(dict.fromkeys(pid for m in retrieved
                                              for pid in m.get("linked_problem_ids", []))),
        embedding_text=f"管理方案讨论 | {focus} | "
                       f"{working_memory[-1]['content'][:200] if working_memory else ''}",
        source_ref="(session)",
        confidence=0.5, derived_from_llm=True,
    ).model_dump()
    vec = embedder.embed([entry["embedding_text"]])[0]
    store.add(entry, vec.tolist())
    print(f"  ✔ 会话条目已写入 episodic memory（{entry['entry_id']}，共 {store.count} 条）")

    # ② CGA 增量快照（LLM 结构化输出）③ 生活信号入 episodic ④ 窗口聚合 —— 三者都要 LLM
    if llm.mode == "mock":
        print("  – LLM 不可达（mock 模式），跳过 CGA 增量 / 生活信号抽取 / 聚合（仅记录会话条目）")
        return
    sys_prompt = (
        "你是老年病个案管理师。基于以下对话内容与既有 CGA 画像，输出本次会话带来的画像增量，仅 JSON：\n"
        '{"domains": [{"domain": "<domain>", "summary": "<一句话更新>", '
        '"confidence": 0.0-1.0}], "session_note": "<一句话总结本会话>"}'
    )
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"既有画像：\n{profile_context(profile, today)}\n\n"
                                    f"本次对话：\n{json.dumps(working_memory[:6], ensure_ascii=False)}"},
    ]
    res = llm.chat(msgs, temperature=0.1, json_mode=True, max_tokens=800,
                   task_type="session_cga_update",
                   prompt_version="session_cga_update_v1")
    data = extract_json(res.text)
    if data and isinstance(data.get("domains"), list):
        added = 0
        for d in data["domains"]:
            if d.get("domain") not in ("medical", "functional", "cognitive",
                                       "nutrition", "medication", "psychosocial"):
                continue
            profile.add_snapshot(CGADomainSnapshot(
                domain=d["domain"], as_of=datetime.fromisoformat(f"{today}T00:00:00"),
                summary=d.get("summary", ""), problems=[],
                confidence=float(d.get("confidence", 0.5)), derived_from_llm=True))
            added += 1
        cga_store.save(profile)
        print(f"  ✔ CGA 增量快照 {added} 个领域已写入（{res.mode}）")
    else:
        print(f"  – CGA 结构化输出解析失败（{res.mode}），仅保留会话条目；原始返回：{res.text[:200]}")

    # ③ 生活信号：从会话抽取生活方式弱信号 → episodic（路径 A 的数据源）
    signals = extract_lifestyle_signals(llm, working_memory)
    if signals:
        ids = write_signals_to_episodic(store, embedder, signals, today)
        print(f"  ✔ 生活信号 {len(ids)} 条已写入 episodic（"
              f"{'、'.join(s['domain'] for s in signals)}）")
    else:
        print("  – 本轮会话未检出生活信号（饮食/运动/睡眠/依从/情绪/交互）")

    # ④ 窗口聚合：14 天同域 ≥3 条信号 → LLM 聚合出 inferred_chat 快照
    agg = maybe_aggregate(store, lifestyle_store, lifestyle, llm, today)
    if agg:
        print(f"  ✔ 生活画像聚合快照已写入：{'、'.join(agg)}（inferred_chat，authority=1）")
    else:
        print("  – 生活信号未达聚合阈值（14 天同域 ≥3 条），画像暂不更新")


def main() -> None:
    ap = argparse.ArgumentParser(description="慢病管理 harness 交互主循环")
    ap.add_argument("--patient", default="demo-resident")
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--embedder", default="auto", choices=["auto", "compatible", "openai", "hash"])
    ap.add_argument("--llm", default="auto", choices=["auto", "remote", "mock"],
                    help="auto=远端优先，失败降级 mock")
    ap.add_argument("--model", default=None, help="LLM 模型名（默认用 llm_client.DEFAULT_LLM）")
    ap.add_argument("--today", default="2026-07-10", help="参考日期（YYYY-MM-DD）")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--search-n", type=int, default=50, help="宽候选数（向量检索 top-N，默认 50）")
    ap.add_argument("--no-writeback", action="store_true",
                    help="跳过会话结束时的写回（快速验证用，避免等第二次 LLM 调用）")
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    cga_store = CGAProfileStore(str(pdir))
    profile = cga_store.load()
    if profile is None:
        sys.exit(f"未找到画像 {pdir / 'cga_profile.json'}，请先运行："
                 f"python build_initial_cga.py <case.json> --patient {args.patient}")

    embedder = get_embedder(args.embedder)
    store = EpisodicMemoryStore(embedder.dim, str(pdir))
    lifestyle_store = LifestyleProfileStore(str(pdir))
    lifestyle = lifestyle_store.load() or LifestyleProfile(patient_id=args.patient)
    plan_store = PlanVersionStore(str(pdir))
    risk_store = RiskAssessmentStore(str(pdir))
    llm = LLMClient(model=args.model, mode=args.llm, mock_on_error=(args.llm != "remote"))
    print(f"[harness] patient={args.patient} | 记忆 {store.count} 条 | "
          f"embedder={embedder.name} | llm={llm.model}（远端优先，失败降级 mock）| "
          f"生活画像 {len(lifestyle.domains)} 条快照")

    working_memory: list[dict] = []  # 进程内会话消息，会话结束即丢弃（demo 不持久化）
    focus = ""
    engine = SearchEngine(store, profile, embedder, str(pdir),
                          knowledge_dirs=[os.environ.get("HARNESS_KNOWLEDGE_DIR", "knowledge_base")], top_k=args.top_k,
                          search_n=args.search_n)
    medical_tools = None if args.llm == "mock" else load_medical_tools(args.patient, pdir, as_of=args.today)
    if medical_tools:
        print(f"[medical-api] 已注册{len(medical_tools.definitions)}个当前居民原始数据查询工具")
    retrieved: list[dict] = []
    round_plans: list[list[dict]] = []   # 本轮搜索计划（单次决策：模型要么列计划、要么直接回答）
    user_results, knowledge_results = [], []
    print("—" * 60)
    print("慢病管理 Harness（demo）｜输入问题开始，/end 结束，/debug 看检索明细")
    print("—" * 60)
    episode_cm = start_episode(args.patient, "resident_chat", data_dir=args.data_dir,
                               metadata={"channel": "cli"})
    trace = episode_cm.__enter__()

    while True:
        try:
            query = input("\n👴 您（/end 结束）> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            query = "/end"
        if not query:
            continue

        if query in ("/end", "/exit", "/quit"):
            if working_memory and not args.no_writeback:
                run_writeback(profile, cga_store, lifestyle, lifestyle_store,
                              store, embedder, llm, working_memory, focus,
                              retrieved, args.today)
            elif not working_memory:
                print("\n[writeback] 本次会话无内容，不写回")
            else:
                print("\n[writeback] 已按 --no-writeback 跳过")
            print("会话结束。")
            break

        if query == "/save":
            if working_memory and not args.no_writeback:
                run_writeback(profile, cga_store, lifestyle, lifestyle_store,
                              store, embedder, llm, working_memory, focus,
                              retrieved, args.today)
                working_memory = []
            elif working_memory:
                print("[writeback] 已按 --no-writeback 跳过")
            continue

        if query == "/debug":
            if not round_plans:
                print("  尚无本轮搜索计划，先问一个问题")
            else:
                for i, plans in enumerate(round_plans, 1):
                    print(f"  第 {i} 轮搜索计划（{len(plans)} 次）：")
                    for p in plans:
                        print(f"    - domain={p['domain']} keywords={p['keywords']}")
                if not any(round_plans):
                    print("  （模型判定无需搜索，直接回答）")
            for r in user_results + knowledge_results:
                print(f"  [{r.domain}/{r.kind}] {r.title}｜conf={r.confidence:.2f}｜{r.source}")
            continue

        if query == "/history":
            for m in working_memory[-6:]:
                print(f"  [{m['role']}] {m['content'][:80]}")
            continue

        # ---------- 一轮主流程：原生 tool calling → 搜索执行 → tool 结果回传 → 最终回答 ----------
        focus = query
        record_event("user_message", {"content": query})
        # 每轮重建：写回后画像变化可生效；plan_versions.json 极小，每轮 reload——
        # plan_review.py 在 harness 运行期间确认的方案下一轮即生效，无需重启
        plan_versions = plan_store.load() or PlanVersionSet(patient_id=args.patient)
        system_prompt = build_system_prompt(
            profile, lifestyle, args.today, plan_versions, risk_store.load())
        round_plans = []
        turn = answer_with_search_tools(
            llm, engine, system_prompt, working_memory, query,
            [p.name for p in profile.latest_problems()], max_tokens=2400,
            medical_tools=medical_tools)
        res = turn.result
        user_results, knowledge_results = turn.user_results, turn.knowledge_results
        round_plans.append(turn.searches)
        for item in turn.tool_results:
            result = item["result"]
            state = "成功" if result.get("ok") else "失败"
            print(f"[medical-api] {item['name']}：{state}，返回{len(result.get('records', []))}条")
        record_event("search_plan", {
            "searches": turn.searches,
            "mode": "native_tool_calling" if turn.native_tools else "json_compatibility",
            "fallback_reason": turn.fallback_reason,
        })
        retrieved = [r.__dict__ for r in user_results if r.kind == "episodic"]
        answer = res.text
        hits = check_diagnosis_statements(answer)
        answer = soften_output(answer, hits)
        print(f"\n💊 管理师（{res.mode}）> {answer}")
        working_memory.append({"role": "user", "content": query})
        working_memory.append({"role": "assistant", "content": res.text})
        record_event("assistant_message", {"content": answer, "run_id": res.run_id,
                                            "guardrail_hits": hits})
        if hits:
            print(f"  ⚠️ guardrail：检出 {len(hits)} 处确定性诊断表述，已标记待复核")

    cga_store.save(profile)
    episode_cm.__exit__(None, None, None)
    print(f"[trajectory] episode={trace['episode_id']}")
    print(f"[harness] 退出。画像已保存（{len(profile.domains)} 个领域快照）。")


if __name__ == "__main__":
    main()
