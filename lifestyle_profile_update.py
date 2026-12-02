#!/usr/bin/env python3
"""生活画像双轨更新（设计文档 §3.2 + §9 step5）。

- 路径 A（高频被动）：会话中的生活方式弱信号 → episodic(lifestyle_signal) → 滑动窗口聚合
  （14 天、同域 ≥3 条）→ inferred_chat 快照（authority_level=1）
- 路径 B（低频权威）：随访/评估等外部输入 → 一次 LLM 调用双路由 → CGA 增量 +
  lifestyle 快照（source=family_doctor_followup，authority_level=3）
- 初始画像：build_initial_cga 从历史随访记录抽取 6 域（同样 authority_level=3）

覆盖语义（§3.2.2）：全局权威优先 —— 取 authority 最高、as_of 最新者为当前有效值；
旧快照保留不删除，被更高权威盖过只是"不生效"。取值规则在代码层做掉（§8 Guardrail），
不交给 LLM 自行判断信任哪条。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from build_initial_cga import _fuzzy_key, build_event_listing  # noqa: E402
from llm_client import extract_json  # noqa: E402
from memory_store import LifestyleProfileStore  # noqa: E402
from schemas import CGADomainSnapshot, EpisodicMemoryEntry, LifestyleDomainSnapshot, LifestyleProfile  # noqa: E402

# 生活画像六大域
LIFESTYLE_DOMAINS = ["diet", "activity", "sleep", "adherence", "motivation", "interaction_pref"]

# 权威度（§3.2.2）：医生随访最高，可覆盖/修正之前的推断；对话推断最弱
AUTHORITY = {
    "inferred_chat": 1,
    "user_self_report": 2,
    "device_data": 2,
    "family_doctor_followup": 3,
}

# 域中文标签（prompt 与展示共用）
DOMAIN_LABELS = {
    "diet": "饮食", "activity": "运动活动", "sleep": "睡眠",
    "adherence": "用药依从性", "motivation": "情绪动机", "interaction_pref": "交互偏好",
}

# 滑动窗口：最近 N 天内同域信号 ≥ 阈值 才触发聚合（防单句噪声带偏画像）
AGGREGATE_WINDOW_DAYS = 14
AGGREGATE_MIN_SIGNALS = 3

_EVENT_ID_RE = re.compile(r"【([A-Za-z0-9_-]+)】")


def parse_dt(s: str) -> datetime:
    """宽容解析 'YYYY-MM-DD HH:MM:SS' / ISO 时间；失败抛 ValueError。"""
    return datetime.fromisoformat(str(s).strip().replace(" ", "T"))


# ==================== 路径 A：会话弱信号 → 抽取 / 入库 / 窗口聚合 ====================

SIGNAL_EXTRACT_PROMPT = (
    "你是老年慢病助手的生活信号提取器。从本轮对话中识别关于患者或照护者的生活方式表述。\n"
    "生活域六选一：\n"
    '- diet(饮食) / activity(运动活动) / sleep(睡眠) / adherence(用药依从性) /\n'
    '  motivation(情绪动机) / interaction_pref(交互偏好)\n'
    "要求：\n"
    "- 只提取对话中明确出现的表述（含家属/照护者转述），禁止推断补全\n"
    "- 一条表述一个信号；evidence 用一句话概括（保留时间/数值），最多 6 条\n"
    "- 无生活信号时 signals 输出空数组\n"
    '只输出一个 JSON 对象：{"signals": [{"domain": "sleep", "evidence": "家属提到昨晚睡眠约4小时，易醒"}]}'
)


def extract_lifestyle_signals(llm, session_messages: list[dict]) -> list[dict]:
    """路径 A 信号检测：从会话抽取生活域信号。mock/失败返回 []（调用方跳过）。"""
    if llm.mode == "mock":
        return []
    convo = json.dumps(session_messages[-8:], ensure_ascii=False)[:6000]
    msgs = [
        {"role": "system", "content": SIGNAL_EXTRACT_PROMPT},
        {"role": "user", "content": f"本轮对话：\n{convo}"},
    ]
    res = llm.chat(msgs, temperature=0.0, max_tokens=600, json_mode=True,
                   task_type="lifestyle_signal_extraction",
                   prompt_version="lifestyle_signal_v1")
    if res.mode == "mock":
        return []
    data = extract_json(res.text)
    if not isinstance(data, dict):
        return []
    out = []
    cn2en = {v: k for k, v in DOMAIN_LABELS.items()}
    for s in (data.get("signals") or [])[:6]:
        if not isinstance(s, dict):
            continue
        dom = str(s.get("domain") or "").strip()
        if dom not in LIFESTYLE_DOMAINS:  # 容错：模型输出中文域标签 → 映射英文
            dom = cn2en.get(dom, "")
        ev = str(s.get("evidence") or "").strip()
        if dom in LIFESTYLE_DOMAINS and ev:
            out.append({"domain": dom, "evidence": ev[:200]})
    return out


def write_signals_to_episodic(store, embedder, signals: list[dict], today: str) -> list[str]:
    """每条生活信号 → episodic(lifestyle_signal)。返回写入的 entry_id 列表。"""
    written = []
    now = datetime.now()
    for i, sig in enumerate(signals):
        dom = sig["domain"]
        entry = EpisodicMemoryEntry(
            entry_id=f"ep-ls-{now:%Y%m%d%H%M%S%f}{i}",
            occurred_at=f"{today} {now:%H:%M:%S}",
            event_type="lifestyle_signal",
            category=DOMAIN_LABELS.get(dom, dom),
            summary=f"{DOMAIN_LABELS.get(dom, dom)}信号：{sig['evidence'][:60]}",
            detail=sig["evidence"],
            embedding_text=f"生活信号 | {DOMAIN_LABELS.get(dom, dom)} | {sig['evidence']}",
            source_ref="(session)",
            confidence=0.6, derived_from_llm=True,
            lifestyle_domain=dom,
        ).model_dump()
        vec = embedder.embed([entry["embedding_text"]])[0]
        store.add(entry, vec.tolist())
        written.append(entry["entry_id"])
    return written


def maybe_aggregate(store, lifestyle_store: LifestyleProfileStore,
                    lifestyle: LifestyleProfile, llm, today: str) -> list[str]:
    """路径 A 聚合：窗口 14 天、同域 ≥3 条未被引用过的 lifestyle_signal → LLM 聚合 →
    inferred_chat 快照（幂等：entry_id 已被现有快照 source_event_ids 引用则跳过）。
    返回新增快照的域列表。mock/失败返回 []。"""
    if llm.mode == "mock":
        return []
    referenced = {eid for s in lifestyle.domains for eid in s.source_event_ids}
    cutoff = (parse_dt(f"{today} 00:00:00") - timedelta(days=AGGREGATE_WINDOW_DAYS)).isoformat()
    by_domain: dict[str, list[dict]] = {}
    for m in store.all_entries():
        if m.get("event_type") != "lifestyle_signal" or m["entry_id"] in referenced:
            continue
        if m["occurred_at"] < cutoff:
            continue
        dom = m.get("lifestyle_domain")
        if dom not in LIFESTYLE_DOMAINS:
            continue
        by_domain.setdefault(dom, []).append(m)

    added = []
    for dom, entries in sorted(by_domain.items()):
        if len(entries) < AGGREGATE_MIN_SIGNALS:
            continue
        listing = "\n".join(
            f"[{m['entry_id']} {m['occurred_at']}] {m['detail']}" for m in entries)
        msgs = [
            {"role": "system", "content":
                "你是生活画像聚合器。以下是同一生活域、最近14天内的 N 条生活信号。\n"
                "聚合出该域当前状态：fields 为自由键值字典（惯例必须含 summary 一句话，"
                "以及该域常见键，如 sleep 域：睡眠时长/入睡困难/夜间觉醒/药物依赖）；"
                "confidence 表示可信度。\n"
                '只输出一个 JSON 对象：{"fields": {"summary": "...", "睡眠时长": "约5小时"}, '
                '"confidence": 0.0-1.0}'},
            {"role": "user",
             "content": f"生活域：{DOMAIN_LABELS.get(dom, dom)}\n\n信号（{len(entries)} 条）：\n{listing}"},
        ]
        res = llm.chat(msgs, temperature=0.1, max_tokens=800, json_mode=True,
                       task_type="lifestyle_aggregation",
                       prompt_version="lifestyle_aggregation_v1")
        if res.mode == "mock":
            break
        data = extract_json(res.text)
        if not isinstance(data, dict) or not isinstance(data.get("fields"), dict):
            print(f"  – 聚合解析失败（{dom}）：{res.text[:120]}")
            continue
        lifestyle.add_snapshot(LifestyleDomainSnapshot(
            domain=dom, as_of=parse_dt(f"{today} 00:00:00"),
            fields=data["fields"],
            source="inferred_chat", authority_level=AUTHORITY["inferred_chat"],
            source_event_ids=[m["entry_id"] for m in entries],
            confidence=float(data.get("confidence", 0.5))))
        added.append(dom)
    if added:
        lifestyle_store.save(lifestyle)
    return added


# ==================== 路径 B：随访强信号 → 一次调用双路由（CGA + lifestyle） ====================

FOLLOWUP_DUAL_PROMPT = (
    "你是老年病个案管理师。基于新事件与既有画像，输出两类增量，仅 JSON：\n"
    '- cga：临床事实增量（6 域：medical/functional/cognitive/nutrition/medication/psychosocial，'
    '每项 {"domain", "summary", "confidence"}）\n'
    '- lifestyle：生活方式评估增量（6 域：diet(饮食)/activity(运动活动)/sleep(睡眠)/'
    'adherence(用药依从性)/motivation(情绪动机)/interaction_pref(交互偏好)，每项 '
    '{"domain", "fields", "confidence", "evidence"}；fields 为自由键值字典，惯例含 summary；'
    'evidence 用【事件id】格式回链原文）\n'
    '- session_note：一句话总结该事件的影响\n'
    "无相关增量可省略对应项。\n"
    '格式：{"cga": {"domains": [...]}, "lifestyle": {"domains": [...]}, "session_note": "..."}'
)


def apply_followup(llm, event: dict, cga_profile, cga_store,
                   lifestyle: LifestyleProfile, lifestyle_store: LifestyleProfileStore) -> tuple[int, int]:
    """路径 B：随访强信号即时覆盖 —— 一次 LLM 调用同时产出 CGA 增量与 lifestyle 快照
    （authority_level=3，as_of=事件发生时间）。返回 (cga 快照数, lifestyle 快照数)。"""
    if llm.mode == "mock":
        print("  – LLM 不可达（mock 模式），跳过 CGA/lifestyle 增量")
        return 0, 0
    as_of = parse_dt(event["occurred_at"])
    cga_snaps = {s.domain: s.summary for s in cga_profile.domains}
    life_vals = {d: (s.fields.get("summary", "") if s else "") for d, s in
                 lifestyle.all_effective_values().items()}
    msgs = [
        {"role": "system", "content": FOLLOWUP_DUAL_PROMPT},
        {"role": "user", "content":
            f"新事件：{event.get('summary', '')}\n原文：{(event.get('raw') or '')[:400]}\n\n"
            f"既有 CGA 画像：\n{json.dumps(cga_snaps, ensure_ascii=False)}\n\n"
            f"既有生活画像（当前有效值）：\n{json.dumps(life_vals, ensure_ascii=False)}"},
    ]
    res = llm.chat(msgs, temperature=0.1, max_tokens=1000, json_mode=True,
                   task_type="followup_profile_update",
                   prompt_version="followup_profile_update_v1")
    if res.mode == "mock":
        return 0, 0
    data = extract_json(res.text)
    if not isinstance(data, dict):
        print(f"  – 双路由结构化输出解析失败：{res.text[:200]}")
        return 0, 0

    # ---- CGA 部分（临床事实）----
    n_cga = 0
    cga_domains = (data.get("cga") or {}).get("domains") or []
    if not isinstance(cga_domains, list):
        cga_domains = []
    for d in cga_domains:
        if not isinstance(d, dict):
            continue
        dom = d.get(_fuzzy_key(d, "domain") or "domain") or ""
        if dom not in ("medical", "functional", "cognitive", "nutrition", "medication", "psychosocial"):
            continue
        cga_profile.add_snapshot(CGADomainSnapshot(
            domain=dom, as_of=as_of, summary=str(d.get("summary", "")),
            problems=[], confidence=float(d.get("confidence", 0.5)),
            derived_from_llm=True))
        n_cga += 1
    if n_cga:
        cga_store.save(cga_profile)

    # ---- lifestyle 部分（生活方式评估，权威=医生随访）----
    n_life = 0
    life_domains = (data.get("lifestyle") or {}).get("domains") or []
    if not isinstance(life_domains, list):
        life_domains = []
    for d in life_domains:
        if not isinstance(d, dict):
            continue
        dom = d.get(_fuzzy_key(d, "domain") or "domain") or ""
        if dom not in LIFESTYLE_DOMAINS:
            continue
        fields = d.get("fields") or {}
        if isinstance(fields, str):  # 容错：模型只给了一句 summary
            fields = {"summary": fields}
        if not isinstance(fields, dict) or not fields:
            continue
        ids = [m for m in _EVENT_ID_RE.findall(str(d.get("evidence") or ""))]
        ids.append(event["event_id"])
        lifestyle.add_snapshot(LifestyleDomainSnapshot(
            domain=dom, as_of=as_of, fields=fields,
            source="family_doctor_followup", authority_level=AUTHORITY["family_doctor_followup"],
            source_event_ids=list(dict.fromkeys(ids)),
            confidence=float(d.get("confidence", 0.7))))
        n_life += 1
    if n_life:
        lifestyle_store.save(lifestyle)
    return n_cga, n_life


# ==================== 初始画像：从历史随访抽取（build_initial_cga 用） ====================

INITIAL_LIFESTYLE_PROMPT = (
    "你是老年个案管理师。以下 N 条为医生随访记录（权威来源）。提取患者生活方式画像：\n"
    "- 6 域：diet(饮食)/activity(运动活动)/sleep(睡眠)/adherence(用药依从性)/"
    "motivation(情绪动机)/interaction_pref(交互偏好)\n"
    "- 每域输出：fields 自由键值字典（惯例含 summary 一句话及该域常见键，如 sleep 域："
    "睡眠时长/入睡困难/夜间觉醒/药物依赖）、confidence(0-1)、source_event_ids（用【事件id】格式）\n"
    "- 只提取记录中明确出现的内容，无信息可提取的域不输出\n"
    '只输出一个 JSON 对象：{"domains": [{"domain": "sleep", "fields": {"summary": "..."}, '
    '"confidence": 0.8, "source_event_ids": ["【evt-fl_001】"]}]}'
)


def extract_lifestyle_initial(llm, events: list[dict], patient_id: str) -> LifestyleProfile:
    """从随访类事件抽取初始生活画像（authority_level=3）。失败/mock 返回空画像（不中断主流程）。"""
    profile = LifestyleProfile(patient_id=patient_id)
    if llm.mode == "mock" or not events:
        return profile
    msgs = [
        {"role": "system", "content": INITIAL_LIFESTYLE_PROMPT},
        {"role": "user", "content": f"随访记录（{len(events)} 条）：\n{build_event_listing(events)}"},
    ]
    res = llm.chat(msgs, temperature=0.1, max_tokens=2000, json_mode=True,
                   task_type="initial_lifestyle_extraction",
                   prompt_version="initial_lifestyle_v1")
    if res.mode == "mock":
        return profile
    data = extract_json(res.text)
    if not isinstance(data, dict):
        return profile
    valid_ids = {e["event_id"] for e in events}
    for d in (data.get("domains") or []):
        if not isinstance(d, dict):
            continue
        dom = d.get("domain")
        if dom not in LIFESTYLE_DOMAINS:
            continue
        fields = d.get("fields") or {}
        if isinstance(fields, str):
            fields = {"summary": fields}
        if not isinstance(fields, dict) or not fields:
            continue
        ids = [eid for eid in _EVENT_ID_RE.findall(str(d.get("source_event_ids") or ""))
               if eid in valid_ids]
        latest = max(parse_dt(e["occurred_at"]) for e in events)
        as_of = max((parse_dt(e["occurred_at"]) for e in events if e["event_id"] in ids),
                    default=latest)
        profile.add_snapshot(LifestyleDomainSnapshot(
            domain=dom, as_of=as_of, fields=fields,
            source="family_doctor_followup", authority_level=AUTHORITY["family_doctor_followup"],
            source_event_ids=ids, confidence=float(d.get("confidence", 0.7))))
    return profile
