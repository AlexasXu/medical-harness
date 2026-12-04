#!/usr/bin/env python3
"""从纵向病历提取 CGA 画像、原始事件和带来源的情景记忆。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from embedder import get_embedder  # noqa: E402
from memory_store import CGAProfileStore, EpisodicMemoryStore  # noqa: E402
from schemas import (  # noqa: E402
    CGADomainSnapshot, EpisodicMemoryEntry, HealthProblem, PatientCGAProfile, RECORD_EVENT_TYPES,
)


# ============================================================ 1. 解析病例历史

def parse_sections(text: str) -> dict[str, str]:
    """按 `## ` 一级标题切成 {header: body}。"""
    parts = re.split(r"\n(?=## )", text.strip())
    out = {}
    for p in parts:
        lines = p.split("\n")
        header = lines[0].removeprefix("## ").strip()
        out[header] = "\n".join(lines[1:]).strip()
    return out


def parse_kv_lines(text: str) -> dict[str, str]:
    """解析 `**key**：value` 键值块（value 可跨行，直到下一个键或空行）。"""
    kv: dict[str, str] = {}
    cur_key = None
    for line in text.split("\n"):
        m = re.match(r"^\*\*(.+?)\*\*[：:]\s*(.*)$", line)
        if m:
            cur_key = m.group(1).strip()
            kv.setdefault(cur_key, "")
            kv[cur_key] += m.group(2)
        elif cur_key and line.strip():
            kv[cur_key] += "\n" + line.strip()
    return kv


def parse_assessments(section: str) -> list[dict]:
    rows = []
    for line in section.split("\n"):
        line = line.strip()
        if not line.startswith("•"):
            continue
        m = re.search(
            r"评估ID[:：]\s*(\S+)\s*\|\s*([\d\- :.]+)\s*\|\s*([^*]+?)\*\*[:：]\s*(.+)$",
            line)
        if m:
            rows.append(dict(aid=m.group(1), at=m.group(2).strip(), kind=m.group(3).strip(),
                             result=m.group(4).strip()))
    return rows


def parse_followups(section: str) -> list[dict]:
    fups = []
    lines = section.split("\n")
    i = 0
    while i < len(lines):
        m = re.match(
            r"\*\*\s*随访ID\s*\*\*[:：]\s*(\S+)\s*\|\s*\*\*\s*日期\s*\*\*[:：]\s*([\d\- :.]+)"
            r"\s*\|\s*\*\*\s*类型\s*\*\*[:：]\s*(\S+)", lines[i].strip())
        if m:
            content = []
            j = i + 1
            while j < len(lines) and lines[j].strip().startswith(">"):
                content.append(lines[j].strip().lstrip(">").strip())
                j += 1
            fups.append(dict(fid=m.group(1), date=m.group(2).strip(), kind=m.group(3).strip(),
                             content=" ".join(content)))
            i = j
        else:
            i += 1
    return fups


def parse_visit(section: str) -> dict:
    visit: dict = {"header": {}, "kv": {}, "diagnoses": [], "meds": []}
    m = re.search(
        r"就诊ID\*\*[:：]\s*(\S+)\s*\|\s*\*\*\s*就诊时间\s*\*\*[:：]\s*([\d\- :.]+)"
        r"\s*\|\s*\*\*\s*科室\s*\*\*[:：]\s*([^\]]+)", section)
    if m:
        visit["header"] = dict(vid=m.group(1), vtime=m.group(2).strip(), dept=m.group(3).strip())
    for line in section.split("\n"):
        s = line.strip()
        dm = re.match(r"^\-\s*(.+?)\s*\(编码[:：]\s*(\S+)\)$", s)
        if dm:
            visit["diagnoses"].append(dict(name=dm.group(1), code=dm.group(2)))
            continue
        mm = re.match(r"^\-\s*药品名称[:：](.+)$", s)
        if mm:
            visit["meds"].append(mm.group(1).strip())
    visit["kv"] = parse_kv_lines(section)
    return visit


def parse_vitals(section: str) -> dict[str, list[tuple[str, str]]]:
    vitals: dict[str, list[tuple[str, str]]] = {}
    for line in section.split("\n"):
        m = re.match(r"^\*\*\s*(.+?)\s*\*\*[：:]\s*(.+)$", line.strip())
        if not m:
            continue
        metric, values = m.group(1).strip(), m.group(2)
        items = []
        for item in values.split("###"):
            item = item.strip()
            if not item:
                continue
            vm = re.match(r"^([\d\- :.]+)\s*[:：]\s*([^#]+)$", item)
            if vm:
                items.append((vm.group(1).strip(), vm.group(2).strip()))
        if items:
            vitals[metric] = items
    return vitals


def find_section(sections: dict[str, str], prefix: str) -> str:
    """按前缀找 section（部分标题带 `| **可信度**：x` 后缀，不能精确匹配）。"""
    for k, v in sections.items():
        if k.startswith(prefix):
            return v
    return ""


def first_sentence(text: str, limit: int = 60) -> str:
    s = re.split(r"[。；\n]", text)[0].strip()
    return s if len(s) <= limit else s[:limit] + "…"


# ============================================================ 2b. LLM 提示词抽取（默认路径）

# ai_label 分类 → 枚举
CATEGORY_MAP = {
    "急症": "acute", "急性": "acute", "紧急": "acute",
    "核心慢病": "chronic", "慢病": "chronic", "慢性": "chronic",
    "肿瘤": "tumor",
    "风险": "risk",
    "其它": "other", "其他": "other",
}

# 风险/其它类问题按名称关键词归属 CGA 领域（先命中先得）
RISK_DOMAIN_RULES = [
    ("functional", ["跌倒", "坠床", "摔倒", "行走", "下肢", "肌力", "肌少", "压疮",
                    "日常生活", "自理", "吞咽", "活动能力"]),
    ("cognitive", ["认知", "幻觉", "痴呆", "意识障碍"]),
    ("nutrition", ["消瘦", "营养", "体重", "进食", "食欲", "BMI"]),
    ("psychosocial", ["焦虑", "抑郁", "社会支持", "情绪", "心理", "文娱"]),
    ("medication", ["用药", "药物"]),
]
OTHER_DOMAIN_RULES = [
    ("medication", ["药", "用药", "药物"]),
]

# 名称关键词 → 分类兜底纠正（LLM 偶发错分类，如把肿瘤归到"慢性"）
NAME_CATEGORY_OVERRIDE = [
    ("tumor", ["癌", "肿瘤", "结节"]),
    ("acute", ["衰竭", "肺性脑病", "感染", "积液", "昏睡", "意识障碍", "低氧", "血氧",
               "昏迷", "癫痫", "酮症"]),
]


def map_category(cat: str, name: str = "") -> str:
    c = CATEGORY_MAP.get((cat or "").strip(), "other")
    for target, kws in NAME_CATEGORY_OVERRIDE:
        if name and any(k in name for k in kws):
            return target
    return c


def map_domain(category: str, name: str) -> str:
    if category == "risk":
        for dom, kws in RISK_DOMAIN_RULES:
            if any(k in name for k in kws):
                return dom
        return "medical"
    if category == "other":
        for dom, kws in OTHER_DOMAIN_RULES:
            if any(k in name for k in kws):
                return dom
        return "medical"
    return "medical"  # acute / chronic / tumor


def _fuzzy_key(item: dict, expected: str) -> str | None:
    """容错取键：精确命中优先，否则取编辑距离 <=2 的键（LLM 偶发键名拼写错误）。"""
    if expected in item:
        return expected
    best, best_d = None, 3
    for k in item:
        d = sum(a != b for a, b in zip(k, expected)) + abs(len(k) - len(expected))
        if d < best_d:
            best, best_d = k, d
    return best


def normalize_problem(item: dict, seen: set[str]) -> dict:
    """LLM 输出条目 → HealthProblem 字段（含来源事件回链、id 稳定化、键名容错）。"""
    name = str(item.get(_fuzzy_key(item, "name") or "name") or "").strip()
    if not name or name in seen:
        raise ValueError("缺少 name 或与已提取问题重名")
    seen.add(name)
    cat = map_category(str(item.get(_fuzzy_key(item, "category") or "category", "")), name)
    conf = max(0.0, min(1.0, float(item.get(_fuzzy_key(item, "confidence") or "confidence", 0.5))))
    evidence = [e.strip() for e in (item.get(_fuzzy_key(item, "evidence") or "evidence") or [])
                if e and e.strip()]
    src = list(dict.fromkeys(
        m.group(1) for e in evidence
        if (m := re.search(r"【([A-Za-z0-9_-]+)】", e))))
    pid = "prb-" + hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]
    return dict(
        problem_id=pid, name=name, category=cat,
        control_status=str(item.get(_fuzzy_key(item, "control_status") or "control_status", "") or "").strip(),
        evidence=evidence,
        medication_note=item.get(_fuzzy_key(item, "medication_note") or "medication_note") or None,
        key_focus=str(item.get(_fuzzy_key(item, "key_focus") or "key_focus", "") or "").strip(),
        action_plan=[a.strip() for a in (item.get(_fuzzy_key(item, "action_plan") or "action_plan") or [])
                     if a and a.strip()],
        keywords=[k.strip() for k in (item.get(_fuzzy_key(item, "keywords") or "keywords") or [])
                  if k and k.strip()][:10],  # 契约限制 ≤10
        confidence=conf, derived_from_llm=True,
        source_events=src,
        priority=int(item.get(_fuzzy_key(item, "priority") or "priority", 0) or 0),
    )


def build_event_listing(events: list[dict]) -> str:
    """事件列表 → 给 LLM 的输入（带事件id，便于证据回链）。"""
    lines = ["【事件列表】（每行格式：[事件id 时间 分类] 摘要；详情）"]
    for e in events:
        detail = (e["raw"] or "").replace("\n", " ").strip()
        detail_limit = max(220, min(int(e.get("prompt_detail_limit", 220)), 50000))
        if len(detail) > detail_limit:
            detail = detail[:detail_limit] + "…"
        lines.append(f"[{e['event_id']} {e['occurred_at'][:10]} {e['category']}] "
                     f"摘要：{e['summary']}｜详情：{detail}")
    return "\n".join(lines)


# 附加在 ai_label 提示词之后的 JSON 输出契约（注意：不是 f-string，含 JSON 花括号）
JSON_CONTRACT = """
# 输出要求（本次为结构化输出，与上面所有规则完全一致）
只输出一个 JSON 对象，不要输出任何其它文字：
{
  "problems": [
    {
      "name": "问题名称",
      "category": "急症|核心慢病|肿瘤|风险|其它",
      "control_status": "控制状态（客观描述，避免极差/极高风险等表述）",
      "evidence": ["【事件id】证据1（带时间）", "【事件id】证据2"],
      "medication_note": "用药关联/老年用药风险；无则填 null",
      "key_focus": "重点关注：当前核心矛盾或潜在风险，一句话",
      "action_plan": ["行动建议1（立即/短期）", "行动建议2"],
      "keywords": ["关键词1", "关键词2"],
      "confidence": 0.0-1.0,
      "priority": 1
    }
  ],
  "domain_summaries": {
    "medical": "一句话", "functional": "一句话", "cognitive": "一句话",
    "nutrition": "一句话", "medication": "一句话", "psychosocial": "一句话"
  }
}
约束：
- evidence 每条必须以【事件id】开头（如【event_0001】），事件id 只能来自输入的事件列表
- 问题按 priority 升序排列（越小越重要）；problems 不足时输出空数组
- 只陈述输入中的客观事实，禁止推断、禁止确定性诊断
- 没有输入信息或提取不出问题时，problems 输出空数组，但 domain_summaries 仍要给出
- 逐条覆盖输入有明确证据的急症、核心慢病、肿瘤和评估或随访记录中的风险标签
- keywords 字段：每个问题不超过 10 个关键词（覆盖病名/症状/用药/评估项，用于事件关联与检索过滤）
"""


def extract_problems_llm(events: list[dict], llm, system_prompt: str,
                         today: str, chunk_size: int = 0) -> tuple[list[dict], dict]:
    """用 ai_label 风格提示词 + JSON 契约让 LLM 抽取问题（默认路径）。
    返回 (problems, domain_summaries)；chunk_size>0 时按事件分块多次调用。"""
    from llm_client import extract_json

    chunks = ([events[i:i + chunk_size] for i in range(0, len(events), chunk_size)]
              if chunk_size > 0 else [events])
    problems: list[dict] = []
    summaries: dict = {}
    for ci, chunk in enumerate(chunks):
        msgs = [
            {"role": "system", "content": system_prompt + "\n\n" + JSON_CONTRACT},
            {"role": "user", "content":
                f"以下为用户的相关健康信息事件列表（今天日期：{today}）。"
                f"请严格按提示词规则提取健康问题并输出 JSON：\n\n{build_event_listing(chunk)}"},
        ]
        print(f"[extract] LLM 抽取中（第 {ci + 1}/{len(chunks)} 批，{len(chunk)} 个事件）…")
        res = llm.chat(msgs, temperature=0.1, max_tokens=12000, json_mode=True,
                       task_type="cga_problem_extraction",
                       prompt_version="cga_problem_extraction_v1")
        if res.mode == "mock":
            raise RuntimeError("LLM 不可达（mock），无法进行提示词抽取")
        data = extract_json(res.text)
        if not data or not isinstance(data.get("problems"), list):
            raise RuntimeError(f"LLM 输出不是合法 JSON（前300字符：{res.text[:300]}）")
        seen = {p["name"] for p in problems}
        for item in data["problems"]:
            try:
                problems.append(normalize_problem(item, seen))
            except ValueError as e:
                print(f"  [llm-extract] 跳过无效条目：{e}；原文：{str(item)[:100]}")
        for k, v in (data.get("domain_summaries") or {}).items():
            if isinstance(v, str) and v.strip():
                summaries.setdefault(k, v.strip())
    return problems, summaries


def generic_domain_summary(domain: str, probs: list[dict]) -> str:
    if not probs:
        return {"medical": "暂无相关健康问题记录", "functional": "暂无功能域问题记录",
                "cognitive": "暂无认知域问题记录", "nutrition": "暂无营养域问题记录",
                "medication": "暂无用药域问题记录", "psychosocial": "暂无心理社会域问题记录"}[domain]
    return "；".join(f"{p['name']}（{p['control_status'][:40]}）" for p in probs[:4])


# ============================================================ 3. 主流程

def build_events(user_info: str, parsed) -> list[dict]:
    """病例历史 → 事件列表（按时间排序），每个事件同时是 raw_event 与种子记忆的来源。"""
    events: list[dict] = []

    # 基本信息 + 疾病标签事件（raw 只放标签/评分摘要，避免把整份档案塞进证据收集语料）
    # 注意：性别/年龄/健康评分全部来自解析结果，不得写死任何具体患者的数据
    base_labels = "、".join(parsed["labels"]) if parsed["labels"] else "无"
    score = (parsed.get("health_score") or "").strip()[:120]
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", score)
    first_date = min(dates) if dates else "2026-01-01"  # 健康评分最早日期（或中性默认）
    events.append(dict(
        event_id="evt-basic", occurred_at=f"{first_date} 00:00:00", event_type="assessment",
        category="基本信息",
        summary=f"首次拜访/健康概览：{parsed['gender']}{parsed['age'] or '年龄未知'}；"
                f"健康评分：{score}；疾病史标签：{base_labels}",
        raw=f"首次拜访疾病史：{parsed.get('first_visit_labels', '')}\n"
            f"健康概览疾病史：{parsed.get('overview_labels', '')}\n"
            f"健康评分：{parsed.get('health_score', '')[:200]}",
        confidence=0.8))

    # 评估事件（按评估ID分组）
    for aid, group in parsed["assessments"].items():
        date = group[0]["at"][:10]
        detail = "\n".join(f"{g['kind']}：{g['result']}" for g in group)
        conf = 0.8
        if "2026-06" in date:  # 死亡后记录，疑数据回填
            conf = 0.3
        summary = f"评估 {aid}（{date}）：{detail[:120]}"
        if len(detail) > 120:
            summary += "…"
        events.append(dict(
            event_id=f"evt-{aid.lower()}", occurred_at=date, event_type="assessment",
            category="评估汇总",
            summary=summary.replace("\n", "；"),
            raw=detail, confidence=conf))

    # 随访事件
    for f in parsed["followups"]:
        events.append(dict(
            event_id=f"evt-{f['fid'].lower()}", occurred_at=f["date"], event_type="followup",
            category="随访",  # 不做关键词推断，统一随访类型
            summary=first_sentence(f["content"]), raw=f["content"], confidence=0.7))

    # 就诊（死亡小结）事件
    v = parsed["visit"]
    if v["kv"].get("死亡原因"):
        died = v["kv"]["死亡时间"].strip()
        events.append(dict(
            event_id="evt-ma-001",
            occurred_at=v["header"].get("vtime") or f"{today} 00:00:00",
            event_type="hospitalization", category="终末期/死亡",
            summary=f"临终关怀科住院（{v['header'].get('vtime', '')[:10]}）：恶性肿瘤终末期维持治疗，"
                    f"{died} 临床死亡，死亡原因：{v['kv']['死亡原因'].strip()}",
            raw=f"入院诊断：{v['kv'].get('入院诊断', '')}\n死亡诊断：{v['kv'].get('死亡诊断', '')}\n"
                f"诊疗经过：{v['kv'].get('诊疗及抢救经过', '')[:300]}",
            confidence=0.9))

    # 体征指标事件（summary 同样动态生成，与 raw 同源；不得写死具体患者的数值）
    if parsed["vitals"]:
        lines = []
        all_dates = []
        for metric, items in parsed["vitals"].items():
            all_dates += [d for d, _ in items]
            shown = "；".join(f"{d[:10]}:{val}" for d, val in items[:6])
            lines.append(f"{metric}：{shown}" + ("…" if len(items) > 6 else ""))
        first = min(all_dates)[:10] if all_dates else "2026-01-01"
        events.append(dict(
            event_id="evt-vitals", occurred_at=f"{first} 00:00:00", event_type="vital",
            category="生命体征",
            summary="；".join(lines)[:200],
            raw="\n".join(lines), confidence=0.9))

    events.sort(key=lambda e: e["occurred_at"])
    for i, e in enumerate(events):
        e["seq"] = i + 1
    return events


DOMAINS = ["medical", "functional", "cognitive", "nutrition", "medication", "psychosocial"]


def build_profile(patient_id: str, domain_problems: dict[str, list[dict]],
                  events: list[dict], parsed, today: str,
                  summaries: dict | None = None,
                  snapshot_from_llm: bool = False) -> PatientCGAProfile:
    summaries = summaries or {}
    p = PatientCGAProfile(patient_id=patient_id, gender=parsed["gender"], age=parsed["age"],
                          deceased=bool(parsed.get("deceased")
                                        or parsed["visit"]["kv"].get("死亡原因")),
                          updated_at=datetime.fromisoformat(today))
    # 数据边界：死亡日期；死亡后的异常记录不再作为最新快照依据
    death_date = (parsed.get("death_date")
                  or parsed["visit"]["kv"].get("死亡时间", "")[:10] or today)
    for domain in DOMAINS:
        snaps_problems = sorted(domain_problems.get(domain, []), key=lambda pr: pr.get("priority", 0))
        # 快照 as_of = 该领域支撑事件中 <= 死亡日期 的最新时间（死亡后的异常记录不作数）
        as_of = max([e["occurred_at"][:10] for pr in snaps_problems
                     for e in events if e["event_id"] in pr["source_events"]
                     and e["occurred_at"] <= death_date] or [today])
        # 领域置信度 = 领域内最低的问题置信度（LLM 自评或证据表赋值）
        conf = min([pr["confidence"] for pr in snaps_problems]) if snaps_problems else 0.5
        p.add_snapshot(CGADomainSnapshot(
            domain=domain, as_of=datetime.fromisoformat(as_of),
            summary=summaries.get(domain) or generic_domain_summary(domain, snaps_problems),
            problems=[HealthProblem(**pr) for pr in snaps_problems],
            confidence=conf, derived_from_llm=snapshot_from_llm))
    # add_snapshot 会把 updated_at 置为 now()；这里显式用参考日期收口，保证 demo 可复现
    p.updated_at = datetime.fromisoformat(today)
    return p


def problem_name_chunks(problem: dict) -> list[str]:
    """问题名 → 匹配用的文本片段（拆括号、斜杠、顿号）。"""
    chunks = [problem["name"], problem["name"].split("（")[0]]
    for sep in ("/", "、"):
        for c in chunks[-1].split(sep):
            c = c.strip()
            if len(c) >= 3 and c not in chunks:
                chunks.append(c)
    return chunks


def problem_match_terms(problem: dict) -> list[str]:
    """问题 → 事件文本匹配词：优先 LLM 给出的 keywords（≤10），否则拆问题名。"""
    kws = [k for k in problem.get("keywords", []) if k and k.strip()]
    return kws if kws else problem_name_chunks(problem)


def seed_episodic(store: EpisodicMemoryStore, embedder, events: list[dict],
                  problems: list[dict]) -> None:
    by_id = {p["problem_id"]: p for p in problems}
    entries = []
    for e in events:
        text = e["raw"] + e["summary"]
        linked = [p["problem_id"] for p in problems
                  if any(c in text for c in problem_match_terms(p))]
        embedding_text = (
            f"{e['category']} | {e['summary']} | {e['raw'][:200]} "
            f"| 关联问题：{'、'.join(by_id.get(i, {}).get('name', i) for i in linked)}"
        )
        entries.append(EpisodicMemoryEntry(
            entry_id=f"ep-{e['seq']:04d}", occurred_at=e["occurred_at"],
            event_type=e["event_type"], category=e["category"], summary=e["summary"],
            detail=e["raw"][:500], linked_problem_ids=linked,
            embedding_text=embedding_text,
            source_ref=f"raw_events/event_{e['seq']:04d}.json",
            confidence=e["confidence"], derived_from_llm=False).model_dump())
    vecs = embedder.embed([en["embedding_text"] for en in entries])
    store.add_many(entries, vecs)


def write_raw_events(events: list[dict], raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    for e in events:
        doc = {"event_id": e["event_id"], "occurred_at": e["occurred_at"],
               "event_type": e["event_type"], "category": e["category"],
               "summary": e["summary"], "raw_text": e["raw"],
               "confidence": e["confidence"]}
        if e.get("key_points"):
            doc["key_points"] = e["key_points"]  # 层①事件摘要的要点（LLM 生成时才有）
        for field in ("source_row", "source_resource"):
            if field in e:
                doc[field] = e[field]
        (raw_dir / f"event_{e['seq']:04d}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2))


def load_case_input(input_path: str | Path) -> tuple[dict, str, dict, list[dict], bool]:
    """Load legacy ai_label Markdown or the open canonical EHR schema."""
    document = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if document.get("schema_version") == "harness-ehr-v1":
        patient = document.get("patient") or {}
        expected = document.get("expected_facts") or {}
        labels = [
            str(item.get("display")) for item in expected.get("conditions") or []
            if isinstance(item, dict) and item.get("display")
            and item.get("clinical_status") not in {"resolved", "inactive", "entered-in-error"}
        ]
        parsed = {
            "labels": labels, "assessments": {}, "followups": {}, "vitals": {},
            "visit": {"kv": {}, "header": {}},
            "first_visit_labels": "", "overview_labels": ";".join(labels),
            "health_score": "", "gender": patient.get("gender") or "unknown",
            "age": patient.get("age"), "deceased": bool(patient.get("deceased")),
            "death_date": str(patient.get("deceased_at") or "")[:10],
        }
        events = []
        for index, item in enumerate(document.get("events") or [], 1):
            if not isinstance(item, dict):
                continue
            event_type = str(item.get("event_type") or "assessment")
            if event_type not in RECORD_EVENT_TYPES:
                raise ValueError(f"canonical event_type不支持：{event_type}")
            event_id = str(item.get("event_id") or f"ehr-event-{index:04d}")
            occurred_at = str(item.get("occurred_at") or "")
            if not occurred_at:
                raise ValueError(f"canonical event缺少occurred_at：{event_id}")
            events.append({
                "event_id": event_id, "occurred_at": occurred_at,
                "event_type": event_type,
                "category": str(item.get("category") or "EHR事件"),
                "summary": str(item.get("summary") or "")[:500],
                "raw": str(item.get("raw") or ""),
                "prompt_detail_limit": max(
                    220, min(int(item.get("prompt_detail_limit", 220)), 50000)),
                "confidence": max(0.0, min(1.0, float(item.get("confidence", 0.8)))),
                **{field: item[field] for field in ("source_row", "source_resource") if field in item},
            })
        events.sort(key=lambda event: (event["occurred_at"], event["event_id"]))
        for index, event in enumerate(events, 1):
            event["seq"] = index
        print(f"[parse] canonical EHR：患者 {patient.get('id')}，事件 {len(events)} 条，"
              f"活动疾病标签 {len(labels)} 个，来源 "
              f"{document.get('source', {}).get('format', 'unknown')}")
        return document, "", parsed, events, True

    user_info = document["data"][0][1]["content"]
    sections = parse_sections(user_info)
    print(f"[parse] 解析到 {len(sections)} 个一级段落")
    basic_text = "\n".join(sections.values())
    first_visit = parse_kv_lines(find_section(sections, "首次拜访"))
    overview = parse_kv_lines(find_section(sections, "📌健康概览"))
    labels = []
    for source in (first_visit.get("疾病史", ""), overview.get("疾病史", "")):
        labels += [value.strip() for value in source.split(";") if value.strip()]
    labels = list(dict.fromkeys(labels))
    assessments = {}
    for row in parse_assessments(find_section(sections, "📝近期评估结果")):
        assessments.setdefault(row["aid"], []).append(row)
    followups = parse_followups(find_section(sections, "🩺近期随访记录"))
    visit_section = next((heading for heading in sections if "就诊详情" in heading), "")
    visit = parse_visit(sections.get(visit_section, ""))
    vitals = parse_vitals(find_section(sections, "体征指标"))
    gender_match = re.search(r"性别\*\*[:：]\s*(\S+)", basic_text)
    age_match = re.search(r"年龄\*\*[:：]\s*(\d+)", basic_text)
    parsed = {
        "labels": labels, "assessments": assessments, "followups": followups,
        "visit": visit, "vitals": vitals,
        "first_visit_labels": first_visit.get("疾病史", ""),
        "overview_labels": overview.get("疾病史", ""),
        "health_score": overview.get("健康评分", ""),
        "gender": gender_match.group(1) if gender_match else "unknown",
        "age": int(age_match.group(1)) if age_match else None,
        "deceased": bool(visit["kv"].get("死亡原因")),
        "death_date": str(visit["kv"].get("死亡时间") or "")[:10],
    }
    death_note = bool(visit["kv"].get("死亡原因"))
    print(f"[parse] 疾病标签 {len(labels)} 个；评估 {sum(len(v) for v in assessments.values())} 条"
          f"（{len(assessments)} 次评估）；随访 {len(followups)} 条；"
          f"死亡小结 {'有' if death_note else '无'}；体征指标 {len(vitals)} 项")
    return document, user_info, parsed, build_events(user_info, parsed), False


# ============================================================ 4. 入口

def main() -> None:
    ap = argparse.ArgumentParser(description="病例历史 → CGA 画像 + raw_events + 种子记忆")
    ap.add_argument("input", help="病例历史 JSON 文件")
    ap.add_argument("--patient", default="demo-resident")
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--embedder", default="auto", choices=["auto", "compatible", "openai", "hash"])
    ap.add_argument("--today", default="2026-07-10", help="画像基准日期（YYYY-MM-DD）")
    ap.add_argument("--extractor", default="auto", choices=["auto", "llm"],
                    help="用配置的远程模型提取健康问题")
    ap.add_argument("--extract-prompt", default=None,
                    help="抽取用 system prompt 文件（默认取输入样本里的 ai_label 提示词）")
    ap.add_argument("--chunk-size", type=int, default=0,
                    help="LLM 抽取按事件分块数（0=全部事件一次调用）")
    ap.add_argument("--no-fallback", action="store_true",
                    help="（默认即不回退）LLM 抽取失败时直接报错退出")
    ap.add_argument("--force-reseed", action="store_true",
                    help="重建种子情景记忆（覆盖已有记忆文件）")
    ap.add_argument("--summarize-events", action="store_true",
                    help="用 LLM 生成事件分层摘要（层①），替代原文首句截断；不可达时自动回退")
    ap.add_argument("--no-lifestyle", action="store_true",
                    help="跳过生活画像初始抽取（默认从随访记录抽取 6 域，权威=医生随访）")
    args = ap.parse_args()

    sample, _, parsed, events, is_canonical = load_case_input(args.input)

    # 抽取提示词：默认直接复用输入样本里的 ai_label system 提示词（与标注管线同源）
    system_prompt = ""
    if args.extract_prompt:
        system_prompt = Path(args.extract_prompt).read_text()
    elif is_canonical:
        system_prompt = (Path(__file__).parent / "prompts" / "cga_problem_extraction.md").read_text(
            encoding="utf-8")
    else:
        system_prompt = next((m.get("content", "") for m in sample["data"][0]
                              if m.get("role") == "system"), "")

    if not system_prompt.strip():
        ap.error("输入缺少提取提示词。请传入 --extract-prompt。")
    from llm_client import LLMClient
    try:
        llm = LLMClient(mode="remote", mock_on_error=False)
        problems, summaries = extract_problems_llm(events, llm, system_prompt,
                                                   args.today, args.chunk_size)
    except Exception as exc:
        sys.exit(f"[extract] LLM 提取失败（{type(exc).__name__}）：{exc}")
    print(f"[extract] LLM 提取 {len(problems)} 个问题（{llm.model}）")
    domain_problems = {domain: [p for p in problems if map_domain(p["category"], p["name"]) == domain]
                       for domain in DOMAINS}
    profile = build_profile(args.patient, domain_problems, events, parsed, args.today,
                            summaries, snapshot_from_llm=True)

    # ---- 层①事件摘要（可选）：LLM 生成，替代原文首句截断；不可达时回退首句 ----
    if args.summarize_events:
        from llm_client import LLMClient, summarize_events
        print(f"[summarize] LLM 分层摘要生成中（{len(events)} 条事件，一次调用）…")
        event_summaries = summarize_events(LLMClient(), events)
        ok = 0
        for e in events:
            s = event_summaries.get(e["event_id"])
            if s:
                e["summary"] = s["summary"] or e["summary"]
                if s["category"]:
                    e["category"] = s["category"]
                e["key_points"] = s["key_points"]
                ok += 1
        print(f"[summarize] 生成 {ok}/{len(events)} 条（未命中的保留原文首句）")

    # ---- 落盘 ----
    pdir = Path(args.data_dir) / args.patient
    if args.force_reseed:  # 全量重建：清掉旧 raw 事件（避免增量录入的孤儿文件残留）
        for f in (pdir / "raw_events").glob("event_*.json"):
            f.unlink(missing_ok=True)
    write_raw_events(events, pdir / "raw_events")
    cga_store = CGAProfileStore(str(pdir))
    cga_store.save(profile)

    # ---- 生活画像初始抽取（§3.2：随访是权威来源，快照 authority_level=3）----
    #     注意：函数内导入避免循环依赖（lifestyle_profile_update 模块级导入本模块）
    if not args.no_lifestyle:
        from lifestyle_profile_update import extract_lifestyle_initial  # noqa: E402
        from memory_store import LifestyleProfileStore  # noqa: E402
        from schemas import LifestyleProfile  # noqa: E402
        fu_events = [e for e in events if e["event_type"] == "followup"]
        print(f"[lifestyle] 从 {len(fu_events)} 条随访记录抽取初始生活画像（一次 LLM 调用）…")
        try:
            from llm_client import LLMClient  # noqa: E402
            lifestyle = extract_lifestyle_initial(LLMClient(), fu_events, args.patient)
        except Exception as e:
            print(f"[lifestyle] 抽取失败（{e.__class__.__name__}: {e}），写入空画像")
            lifestyle = LifestyleProfile(patient_id=args.patient)
        LifestyleProfileStore(str(pdir)).save(lifestyle)
        if lifestyle.domains:
            print("[lifestyle] 生活画像已写入：", "、".join(
                f"{s.domain}({len(s.source_event_ids)} 条来源)" for s in lifestyle.domains))
        else:
            print("[lifestyle] 生活画像已写入（空，无可用随访信息）")

    embedder = get_embedder(args.embedder)
    store = EpisodicMemoryStore(embedder.dim, str(pdir))
    if store.count > 0 and not args.force_reseed:
        print(f"[memory] 已有 {store.count} 条记忆，跳过种子写入（如需重建请删除 {pdir} 下的记忆文件，"
              f"或加 --force-reseed）")
    else:
        if store.count > 0:
            for f in ("episodic_memory.jsonl", "episodic_index.faiss",
                      "episodic_id_map.json", "episodic_vectors.npy"):
                (pdir / f).unlink(missing_ok=True)
            store = EpisodicMemoryStore(embedder.dim, str(pdir))  # 重建空 store
        seed_episodic(store, embedder, events, problems)
        print(f"[memory] 写入种子情景记忆 {store.count} 条（embedder={embedder.name}）")

    print(f"[cga]   画像已写入 {pdir / 'cga_profile.json'}")
    print(f"[cga]   问题 {len(problems)} 个：急症 {sum(1 for p in problems if p['category'] == 'acute')}，"
          f"慢病 {sum(1 for p in problems if p['category'] == 'chronic')}，"
          f"肿瘤 {sum(1 for p in problems if p['category'] == 'tumor')}，"
          f"风险 {sum(1 for p in problems if p['category'] == 'risk')}，"
          f"其它 {sum(1 for p in problems if p['category'] == 'other')}；"
          f"患者状态：{'已故' if profile.deceased else '在册'}")

    # 输出领域快照统计
    print("[cga]   领域快照：", "、".join(
        f"{d}({len(domain_problems[d])})" for d in DOMAINS))


if __name__ == "__main__":
    main()
