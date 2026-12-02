#!/usr/bin/env python3
"""管理方案版本闭环（draft → 医生反馈 → confirmed / superseded）。

流程：随访触发 → --generate 基于「随访事件 + CGA/生活画像 + 知识库检索」起草一版草稿
（plan_versions.json，status="draft"）→ 无 flag 运行进入医生反馈交互循环：
打印草稿等医生输入 → 反馈分类（revise 修改意见 / confirm 确认，每一轮都写一条
episodic(plan_review_feedback)）→ revise 则基于反馈重生成同 plan_id 下一版；
confirm 则该版转 status="confirmed"，旧 confirmed 转 superseded，并写一条
episodic(plan) 记忆化已确认方案。

★ 安全硬卡：draft 内容只存在于 plan_versions.json 的 draft 行——任何 episodic
条目（含 feedback）都不得携带草稿正文，防止向量检索把未确认草稿当既成事实；
prompt 注入只允许 PlanVersionStore.current_confirmed() 一个出口（harness_loop.plan_context）。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional

from build_initial_cga import _fuzzy_key  # noqa: E402
from embedder import get_embedder  # noqa: E402
from harness_loop import _dedupe, lifestyle_context, profile_context, results_block  # noqa: E402
from llm_client import LLMClient, extract_json  # noqa: E402
from memory_store import (  # noqa: E402
    CGAProfileStore, EpisodicMemoryStore, LifestyleProfileStore,
    PlanVersionStore, ProceduralMemory, RiskAssessmentStore,
)
from schemas import EpisodicMemoryEntry, LifestyleProfile, PlanVersionSet  # noqa: E402
from search_tool import SearchEngine  # noqa: E402
from screening_tools import risk_context  # noqa: E402
from evidence import build_evidence_pack, evidence_grade_label  # noqa: E402
from trajectory import record_event, start_episode  # noqa: E402


# ==================== 草稿生成 ====================

# 起草检索规划器（模型发起，单次决策——对齐 harness 的 SEARCH_PLANNER_PROMPT 语义：
# 模型要么给出搜索计划（≤3 路，multi-hop 一次列出），要么 searches 为空直接用画像/方案起草；
# 执行后直接起草，无补搜循环）
DRAFT_PLANNER_PROMPT = (
    "你是老年慢病管理助手的检索规划器。起草管理方案前，先判断需要检索哪些信息，并给出搜索计划。\n"
    "起草 prompt 中已注入、检索也无法补充的内容（不要搜）：\n"
    "- CGA 画像六域（健康问题+建议+置信度）、生活画像有效值\n"
    "- 当前生效的管理方案（已确认版本全文）\n"
    "搜索域（search_domain）只有两个枚举值：\n"
    '- "user"：患者既往原始记录 —— 事件原文、生命体征时间序列、随访/评估/就诊原文、用药与检查结果\n'
    '- "knowledge"：医学知识 —— 照护方案、用药安全、疾病知识库\n'
    "规则：\n"
    "- 随访事件涉及患者既往记录细节（时间线/数值/原文/用药史）→ 搜 user；"
    "关键词应指向原始记录内容，不要搜画像/方案中已有的概括性概念\n"
    "- 方案需要医学知识支撑（营养、运动康复、护理、监测指标、就医建议、疫苗、用药安全）→ 搜 knowledge\n"
    "- 可同时搜两个域；最多 3 次搜索；画像/方案已足够起草 → searches 为空数组\n"
    "这是唯一一次搜索机会：搜索执行后直接起草，没有再次搜索的机会\n"
    '只输出一个 JSON 对象：{"searches": [{"keywords": ["k1", "k2"], "domain": "user"}]}'
)


def plan_searches_for_draft(llm, event: dict, profile, feedback: str = "") -> list[dict]:
    """模型发起起草检索规划（单次决策）。规划器不可用/解析失败 → 空列表（调用方走兜底）。"""
    user_content = (
        f"随访触发事件：\n"
        f"- 时间：{event.get('occurred_at')}｜类型：{event.get('event_type')}｜"
        f"分类：{event.get('category', '')}\n"
        f"- 摘要：{event.get('summary', '')}\n"
        f"- 原文：{(event.get('raw_text') or event.get('raw') or '')[:200]}\n\n"
        f"患者已有健康问题：{'、'.join(p.name for p in profile.latest_problems()[:25])}"
    )
    if feedback:
        user_content += f"\n\n医生修改意见（revise 轮）：{feedback}"
    try:
        res = llm.chat([{"role": "system", "content": DRAFT_PLANNER_PROMPT},
                        {"role": "user", "content": user_content}],
                       temperature=0.0, max_tokens=400, json_mode=True,
                       task_type="plan_search_planning",
                       prompt_version="plan_search_planner_v1")
        data = extract_json(res.text)
        plans = data.get("searches") if isinstance(data, dict) else None
        if isinstance(plans, list) and all(
                isinstance(p, dict) and p.get("keywords") and
                p.get("domain") in ("user", "knowledge") for p in plans):
            return plans[:3]
    except Exception:
        pass
    return []


DRAFT_SYSTEM_PROMPT = (
    "你是由老年医学、慢病、康复、营养和护理人员组成的健康计划辅助团队，负责基于患者 CGA 画像、生活画像、历史记录、检验/体征和触发事件，起草供医生审核的个性化健康计划。先判断这是首次建立计划还是已有方案后的随访更新：首次建立时写基线管理计划，不要使用‘调整’‘继续按已确认方案’等暗示已有方案的措辞；已有 confirmed 方案时才围绕新随访说明变化和调整。\n"
    "先全面识别主要健康问题，再制定计划。问题按急症、核心慢病、肿瘤、风险、其它分类并按临床重要性排序；每个问题都要写清客观状态、关键证据（事件/日期/指标）、核心矛盾、相关用药和行动重点。不得把疾病标签直接当成当前失控证据，也不得遗漏画像中的高优先级问题。\n"
    "这是正式的随访辅助任务，必须覆盖以下模块；与本次随访无关或没有证据的模块写‘暂无足够资料/待医生确认’，不得为了凑栏目编造内容：\n"
    "1. 营养：饮食结构、口味/分量、体重或营养风险；\n"
    "2. 运动与康复：活动安排、功能训练、跌倒预防、运动禁忌；\n"
    "3. 护理：日常照护、症状观察、生活协助、皮肤/口腔/睡眠护理、跌倒和安全防护，以及家属照护动作；\n"
    "4. 医疗管理：日常指标检测与记录、复查建议、就医/转诊建议、适用时的疫苗提醒；\n"
    "5. 用药：现有用药依从性、不良反应和安全提醒；不得擅自新增、停用或调整药物剂量，需调整时写明由医生评估；\n"
    "6. 风险信号与随访：需要联系家属/就医的信号、复诊时间和记录事项。\n"
    "管理目标必须可衡量，但只有在患者资料或检索依据支持时才给出具体数值；资料不足时写明‘目标值待医生结合个体情况确认’，不要套用统一阈值。运动方案遵循 FITT（频率、强度、时间、类型）；存在急性病、严重心肺不适、明显疼痛或医生禁忌时，不生成运动处方，只写安全评估建议。\n"
    "日常医疗方案应区分：近期需尽快完成、规律复诊与检查、出现警示症状立即就医，并在急症建议中给出适合的就诊科室。疫苗只在年龄、疾病和当地政策适用且有依据时提示，不能凭空推荐或排除某种疫苗。\n"
    "建议优先引用随访中的具体事实，再给分层、可执行的建议；不能从检索结果或患者档案中找到依据的药物、疫苗、数值和诊断不要自行补充。医学知识来源只能引用本次检索结果，不得编造文献名、年份或指南条款。不要输出隐藏的逐步思考过程，只提供简洁的‘制定依据/主要问题概览’。\n"
    "结构化风险量表必须区分completed、incomplete、ineligible和not_implemented；只有completed且high才可作为筛查高风险依据。筛查高风险不是疾病诊断，不能据此直接治疗；缺失项不得按0分或否处理。\n"
    "只输出一个 JSON 对象：{\"title\": \"<方案标题>\", \"content\": \"<方案正文>\"}。\n"
    "content 必须按以下固定结构组织，标题不要省略：\n"
    "一、制定依据与主要健康问题（首次建立时）/随访变化与重点（已有方案更新时）\n"
    "二、管理目标\n"
    "三、营养\n"
    "四、运动与康复（含 FITT 或运动禁忌）\n"
    "五、护理\n"
    "六、医疗管理（指标检测、近期就医、规律复诊、疫苗）\n"
    "七、用药安全\n"
    "八、风险信号与下一次随访\n"
    "每个模块列出 1-5 条可执行、可核对的建议；每个主要健康问题至少对应一项管理目标或行动，按‘立即/72小时内、短期1-2周、长期维护’分层时可在模块内使用。"
)


def load_event_by_id(pdir: Path, event_id: str) -> Optional[dict]:
    """从 raw_events/ 按 event_id 加载事件文档（revise 轮复用触发事件）。"""
    for f in pdir.glob("raw_events/event_*.json"):
        d = json.loads(f.read_text())
        if d.get("event_id") == event_id:
            return d
    return None


def latest_raw_event(pdir: Path, file: Optional[str] = None) -> dict:
    """触发事件：--file 指定（shape 同 raw_events 文档），否则取 raw_events 最新一条。
    事件已被 ingest 摘要过（summary 等字段已存），无需再调 summarize_events。"""
    if file:
        d = json.loads(Path(file).read_text())
        for k in ("occurred_at", "event_type", "summary"):
            if not d.get(k):
                sys.exit(f"[plan] --file {file} 缺少必需字段 {k!r}（shape 同 raw_events 文档）")
        return d
    evts = sorted(pdir.glob("raw_events/event_*.json"), key=lambda p: p.stem)
    if not evts:
        sys.exit(f"[plan] 无 raw_events：{pdir / 'raw_events'}。请先 ingest 事件。")
    return json.loads(evts[-1].read_text())


def generate_draft(llm, engine: SearchEngine, profile, lifestyle, plans_store,
                   event: dict, prev_draft=None, feedback: str = "",
                   today: str = "", plans: Optional[list] = None,
                   ) -> tuple[str, str, list[str], list[dict]]:
    """基于随访事件 + 画像 + 知识检索起草一版方案。

    返回 (title, content, source_refs, evidence_refs)。
    plans 为预规划的搜索计划（trace/调试用，跳过内部规划调用）；缺省时模型发起规划。
    LLM 不可达 / JSON 解析失败 → ProceduralMemory 关键词匹配模板兜底（离线可测）。"""
    pdir = plans_store.dir
    initial_plan = plans_store.current_confirmed() is None and prev_draft is None
    user_parts = [f"# 触发随访事件\n"
                  f"- 时间：{event.get('occurred_at')}｜类型：{event.get('event_type')}｜"
                  f"分类：{event.get('category', '')}\n"
                  f"- 摘要：{event.get('summary', '')}\n"
                  f"- 原文：{(event.get('raw_text') or event.get('raw') or '')[:400]}"]

    user_parts.append(profile_context(profile, today))
    user_parts.append(lifestyle_context(lifestyle, today))
    user_parts.append(risk_context(RiskAssessmentStore(str(pdir)).load()))
    if initial_plan:
        user_parts.append(
            "# 计划类型：首次建立基线管理计划\n"
            "当前没有已确认方案。请基于完整患者画像和历史记录建立基础计划，"
            "不要写成‘调整原方案’，不要假设患者已经执行过某项管理措施。"
        )

    # 知识检索：模型发起规划（单次决策）→ 执行 user/knowledge 两域
    # revise 轮把医生反馈喂给规划器——调整点（如「他汀监测」）能规划出对应知识检索
    # feedback 语义 = 对上一版草稿的修改意见：无草稿（v1 场景）时整体忽略，规划器/主模型一致
    if prev_draft is None:
        feedback = ""
    plans = plans if plans is not None else plan_searches_for_draft(llm, event, profile, feedback)
    user_results, knowledge_results = [], []
    if plans:
        print(f"  – 检索计划（模型发起）：" + "；".join(
            f"{p['domain']}:{' '.join(p['keywords'])}" for p in plans))
        for p in plans:
            try:
                results = engine.search(p["keywords"], p["domain"])
            except Exception as e:
                print(f"  – {p['domain']} 搜索失败：{e}")
                results = []
            (user_results if p["domain"] == "user" else knowledge_results).extend(results)
        user_results = _dedupe(user_results)
        knowledge_results = _dedupe(knowledge_results)
    else:
        # 兜底：规划器不可用/解析失败 → 画像问题名硬拼（原逻辑），revise 轮仍纳入反馈
        print("  – 检索规划失败，走画像问题名兜底")
        problem_terms = [p.name for p in profile.latest_problems()[:8]]
        fallback_queries = [
            problem_terms + ["指标监测", "复查就医", "疫苗", "用药安全"],
            problem_terms + ["营养", "饮食", "体重管理"],
            problem_terms + ["运动", "康复", "护理", "跌倒预防"],
        ] if initial_plan else [[str(event.get("summary", ""))[:40], *problem_terms[:4], feedback[:60]]]
        for kw in fallback_queries:
            try:
                knowledge_results.extend(engine.search([k for k in kw if k], "knowledge"))
            except Exception as e:
                print(f"  – 知识检索失败，跳过：{e}")
        knowledge_results = _dedupe(knowledge_results)
    ublock = results_block(user_results, "用户信息检索结果") or \
        "<用户信息>（模型判定无需检索患者既往信息）</用户信息>"
    user_parts.append(ublock)
    evidence_pack, evidence_refs = build_evidence_pack(knowledge_results)
    user_parts.append(evidence_pack)

    # 既有确认方案：保证轮次间连续性（不倒退关键措施）
    cur = plans_store.current_confirmed()
    if cur:
        user_parts.append(f"# 当前生效方案（已确认 v{cur.version}）\n"
                          f"新方案应在其基础上更新，不得倒退关键措施。\n"
                          f"## {cur.title}\n{cur.content}")

    if prev_draft:
        user_parts.append(f"# 上一版草稿（v{prev_draft.version}）\n"
                          f"## {prev_draft.title}\n{prev_draft.content}")
        user_parts.append(f"# 医生修改意见（原文，必须逐条落实，不得遗漏）\n{feedback}")

    if profile.deceased:
        user_parts.append("注：患者已故，按病史回顾 / 安宁照护语境起草。")

    msgs = [{"role": "system", "content": DRAFT_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)}]
    res = llm.chat(msgs, temperature=0.2, max_tokens=2400, json_mode=True,
                   task_type="management_plan_generation",
                   prompt_version="management_plan_v2")
    if res.mode != "mock":
        data = extract_json(res.text)
        if isinstance(data, dict):
            title = str(data.get(_fuzzy_key(data, "title") or "title") or "").strip()
            content = str(data.get(_fuzzy_key(data, "content") or "content") or "").strip()
            if title and content:
                # 清理模型编造的引用编号；存在循证证据却完全未引用时附上复核清单，
                # 不把“检索到文献”伪装成“文献已支持每条主张”。
                valid_ids = {r["citation_id"] for r in evidence_refs}
                content = _sanitize_citations(content, valid_ids)
                if evidence_refs and not any(f"[{cid}]" in content for cid in valid_ids):
                    content += _evidence_review_appendix(evidence_refs)
                refs = [f"[{r['citation_id']}] {r['source']}" for r in evidence_refs] + \
                    [f"user:{r.source}" for r in user_results]
                return title, content, refs, evidence_refs
        print(f"  – 草稿 JSON 解析失败，走模板兜底：{res.text[:120]}")

    # 离线模板兜底（复用闲置的 ProceduralMemory 类）
    pm = ProceduralMemory(str(pdir))
    tmpls = pm.match(f"{event.get('summary', '')} {event.get('raw_text', '')}")
    if tmpls:
        t = tmpls[0]
        steps = t.get("steps") or []
        body = "\n".join(f"- {s}" for s in steps) if steps else str(t.get("notes") or "")
        title = f"（模板）{t.get('title', '个案管理方案')}"
        content = f"[离线模板兜底]\n立即：\n{body}"
        return title, content, [f"procedural#{t.get('template_id')}"], []
    # 无远端模型/无匹配模板时仍返回与正式计划相同的结构，方便医生审核补充；
    # 只写入随访已提供的事实和保守提醒，不凭空生成药物、剂量或检查数值。
    summary = str(event.get("summary") or event.get("raw_text") or event.get("raw") or "本次随访")
    initial_plan = plans_store.current_confirmed() is None and prev_draft is None
    first_heading = "一、患者现状与管理重点" if initial_plan else "一、随访变化与重点"
    fallback_title = "（初始）综合健康管理计划" if initial_plan else "（更新）随访后管理方案"
    plan_language = "根据现有患者资料建立基础管理安排" if initial_plan else "结合本次随访记录评估是否需要调整"
    monitoring_language = "建立日常指标记录，并将异常变化带给医生评估" if initial_plan else "继续记录随访中关注的日常指标，并将异常变化带给医生评估"
    category_names = {"acute": "急症", "chronic": "核心慢病", "tumor": "肿瘤", "risk": "风险", "other": "其它"}
    problems = sorted(profile.latest_problems(), key=lambda p: (p.priority, -p.confidence))[:14]
    problem_lines = []
    goal_lines = []
    medication_lines = []
    for p in problems:
        evidence = "；".join(p.evidence[:2]) if p.evidence else "暂无带事件 ID 的具体证据"
        problem_lines.append(
            f"- [{category_names.get(p.category, p.category)}] {p.name}｜状态：{p.control_status}｜"
            f"核心：{p.key_focus or '需结合资料进一步明确'}｜证据：{evidence}")
        goal_lines.append(f"- {p.name}：{p.action_plan[0] if p.action_plan else '明确可衡量目标并由医生审核'}")
        if p.medication_note:
            medication_lines.append(f"- {p.name}：{p.medication_note}")
    if not problem_lines:
        problem_lines = ["- 当前档案未提取到可直接用于制定计划的健康问题，需补充完整资料。"]
    if not goal_lines:
        goal_lines = ["- 根据补充的健康问题、指标和医生评估设定可衡量目标。"]
    if not medication_lines:
        medication_lines = ["- 当前档案未提供明确的相关药物信息；不得据此自行新增或调整药物。"]
    fallback = (
        "[离线生成草稿：待医生审核]\n"
        f"{first_heading}\n"
        f"- 本次触发记录：{summary[:180]}\n"
        f"- {plan_language}，具体措施需由医生审核确认。\n"
        + "\n".join(problem_lines) + "\n\n"
        "二、管理目标\n"
        + "\n".join(goal_lines) + "\n\n"
        "三、营养\n"
        "- 根据高血压、糖尿病、心血管风险和体重状态，由医生/营养师结合循证资料制定个体化饮食目标；重点记录食欲、进食量和体重变化。\n\n"
        "四、运动与康复\n"
        "- 运动前评估急性症状、疼痛、心肺耐受和行走能力；由医生或康复师确认无禁忌后，再按 FITT 原则确定频率、强度、时长和类型。\n"
        "- 出现胸痛、明显气促、头晕或不适立即停止并就医。\n\n"
        "五、护理\n"
        "- 做好日常照护、症状观察和居家安全；结合跌倒风险采取必要的环境防护和家属协助。\n\n"
        "六、医疗管理（指标检测、复查/就医、疫苗）\n"
        f"- {monitoring_language}。\n"
        "- 近期复查项目和频率由医生结合主要健康问题确认；疫苗接种需核对年龄、疾病、既往接种史和当地政策。\n"
        "- 出现急性或进行性加重症状，联系家属并根据症状选择急诊或相关专科。\n\n"
        "七、用药安全\n"
        + "\n".join(medication_lines) + "\n"
        "- 不自行停药、加药或改剂量，出现疑似不良反应及时联系医生。\n\n"
        "八、风险信号与下一次随访\n"
        "- 出现明显呼吸困难、胸痛、意识改变或其他急性不适，立即联系家属并就医。\n"
        "- 下一次随访时带上指标记录、症状变化和用药情况。"
    )
    if evidence_refs:
        fallback += _evidence_review_appendix(evidence_refs)
    refs = [f"[{r['citation_id']}] {r['source']}" for r in evidence_refs]
    return fallback_title, fallback, refs, evidence_refs


def _sanitize_citations(content: str, valid_ids: set[str]) -> str:
    """只允许证据包中真实存在的 [E#] 编号通过。"""
    import re
    return re.sub(
        r"\[E\d+\]",
        lambda m: m.group(0) if m.group(0)[1:-1] in valid_ids else "[引用待核验]",
        content,
    )


def _evidence_review_appendix(evidence_refs: list[dict]) -> str:
    lines = ["\n\n九、可供医生复核的循证资料",
             "以下为本次检索命中的资料；未在正文逐条标注的内容不视为已支持对应建议："]
    for r in evidence_refs:
        lines.append(
            f"- [{r['citation_id']}] {r['title']}｜{r['source']}｜"
            f"证据：{evidence_grade_label(r['evidence_grade'])}｜"
            f"适用性：{r['applicability']}")
    return "\n".join(lines)


# ==================== 医生反馈分类 ====================

CLASSIFY_PROMPT = (
    "你是方案审查流程的分类器。判断医生对方案草稿的反馈是「修改意见」还是「确认通过」。\n"
    "只输出一个 JSON 对象：{\"action\": \"revise\" | \"confirm\"}。"
)

# 确认关键词（安全偏置：确认需要明确信号，模糊输入一律按 revise，宁可不确认不可误确认）
CONFIRM_KEYWORDS = ("确认", "confirm", "通过", "同意", "没问题", "可以了", "就这样", "没问题了", "ok", "OK")


def classify_feedback(llm, raw: str) -> dict:
    """分类医生反馈 → {"action": "revise"|"confirm", "feedback_text": 原文}。"""
    if llm.mode != "mock":
        res = llm.chat([{"role": "system", "content": CLASSIFY_PROMPT},
                        {"role": "user", "content": f"医生反馈：{raw}"}],
                       temperature=0.0, max_tokens=200, json_mode=True,
                       task_type="plan_feedback_classification",
                       prompt_version="plan_feedback_classifier_v1")
        if res.mode != "mock":
            data = extract_json(res.text)
            if isinstance(data, dict) and str(data.get("action")) in ("revise", "confirm"):
                return {"action": str(data["action"]), "feedback_text": raw}
    if any(k in raw for k in CONFIRM_KEYWORDS):
        return {"action": "confirm", "feedback_text": raw}
    return {"action": "revise", "feedback_text": raw}


# ==================== episodic 写入 ====================

def write_feedback_entry(store: EpisodicMemoryStore, embedder, plan, action: str,
                         feedback_text: str, today: str) -> None:
    """每一轮反馈（revise 与 confirm）都写一条 episodic(plan_review_feedback)。
    ★ embedding_text 只含医生意见原声 + 方案标题版本，绝不含草稿正文——
    否则向量召回会把未确认草稿当既成事实，等于绕过硬卡。"""
    now = datetime.now()
    entry = EpisodicMemoryEntry(
        entry_id=f"ep-pr-{now:%Y%m%d%H%M%S%f}",
        occurred_at=f"{today} {now:%H:%M:%S}",
        event_type="plan_review_feedback",
        category="方案审查",
        summary=f"医生{'确认' if action == 'confirm' else '修改'}意见：{feedback_text[:40]}",
        detail=f"{plan.plan_id}-v{plan.version} {action}：{feedback_text}",
        embedding_text=f"管理方案反馈 | {plan.title} v{plan.version} | {action} | {feedback_text}",
        source_ref=f"plan_versions.json#{plan.plan_id}-v{plan.version}",
        confidence=0.8, derived_from_llm=False,
    ).model_dump()
    vec = embedder.embed([entry["embedding_text"]])[0]
    store.add(entry, vec.tolist())
    print(f"  ✔ 反馈已记录 episodic（{entry['entry_id']}，action={action}）")


def write_plan_entry(store: EpisodicMemoryStore, embedder, plan, today: str) -> None:
    """方案确认后写一条 episodic(plan) 记忆化当前生效方案——仅 confirmed 写，
    draft 永远不进 episodic。可被对话 user 域检索自然召回。"""
    now = datetime.now()
    entry = EpisodicMemoryEntry(
        entry_id=f"ep-pl-{now:%Y%m%d%H%M%S%f}",
        occurred_at=f"{today} {now:%H:%M:%S}",
        event_type="plan",
        category="管理方案",
        summary=f"管理方案（已确认 v{plan.version}）：{plan.title}",
        detail=plan.content,
        embedding_text=f"管理方案 | {plan.title} | {plan.content}",
        source_ref=f"plan_versions.json#{plan.plan_id}-v{plan.version}",
        confidence=0.8, derived_from_llm=True,
    ).model_dump()
    vec = embedder.embed([entry["embedding_text"]])[0]
    store.add(entry, vec.tolist())
    print(f"  ✔ 已确认方案已记忆化 episodic（{entry['entry_id']}，event_type=plan）")


# ==================== 交互审查循环 ====================

def interactive_review(llm, store, plans_store, profile, lifestyle, engine,
                       embedder, today: str) -> None:
    """打印草稿 → 等医生输入 → 分类 → 写反馈 / 重生成 or 确认。"""
    draft = plans_store.latest_draft()
    if draft is None:
        sys.exit("[plan] 没有待审查的草稿。请先运行："
                 "python3 plan_review.py --patient <id> --generate")
    print(f"[plan] 进入医生审查模式：{draft.plan_id}（后续修改在同一轮次内叠版本）")

    while True:
        draft = plans_store.latest_draft()
        if draft is None:
            sys.exit("[plan] 草稿状态异常：latest_draft 返回 None")
        print("\n" + "=" * 64)
        print(f"📋 方案草稿 {draft.plan_id}-v{draft.version}｜生成于 "
              f"{draft.generated_at:%Y-%m-%d %H:%M}｜status={draft.status}")
        print(f"标题：{draft.title}")
        print("-" * 64)
        print(draft.content)
        print("=" * 64)
        try:
            raw = input("\n🩺 医生意见（输入修改意见；回复「确认」表示通过）> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已取消本次审查，草稿保持未确认（draft 不会被 harness 使用）。")
            break
        if not raw:
            print("  （空输入忽略，请重新输入）")
            continue

        fb = classify_feedback(llm, raw)
        write_feedback_entry(store, embedder, draft, fb["action"], fb["feedback_text"], today)

        if fb["action"] == "confirm":
            confirmed = plans_store.confirm_latest_draft()
            if confirmed is None:
                print("  ⚠️ 无可确认的草稿（可能已被确认或改动），请重新 --generate")
                break
            write_plan_entry(store, embedder, confirmed, today)
            print(f"\n✅ 方案 {confirmed.plan_id}-v{confirmed.version} 已确认"
                  f"（status=confirmed，确认于 {confirmed.confirmed_at:%Y-%m-%d %H:%M}）；"
                  f"之前的 confirmed 版本已转 superseded。")
            print("   该方案即「当前生效计划」，harness 下一轮对话将注入 prompt。")
            break

        # revise：基于医生意见重生成同 plan_id 下一版
        print(f"\n  ↻ 医生要求修改，基于意见重新生成 v{draft.version + 1}…")
        event = load_event_by_id(plans_store.dir, draft.trigger_event_id) \
            or latest_raw_event(plans_store.dir)
        title, content, refs, evidence_refs = generate_draft(
            llm, engine, profile, lifestyle, plans_store,
            event, prev_draft=draft, feedback=fb["feedback_text"], today=today)
        plans_store.add_version(draft.plan_id, title, content, draft.trigger_event_id,
                                feedback=fb["feedback_text"], source_refs=refs,
                                evidence_refs=evidence_refs)
        # 回到循环顶部，打印新版草稿


# ==================== main ====================

def main() -> None:
    ap = argparse.ArgumentParser(description="管理方案版本闭环：起草 + 医生审查确认")
    ap.add_argument("--patient", default="demo-resident")
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--embedder", default="auto", choices=["auto", "compatible", "openai", "hash"])
    ap.add_argument("--llm", default="auto", choices=["auto", "remote", "mock"],
                    help="auto=远端优先，失败降级 mock")
    ap.add_argument("--today", default="2026-07-10", help="参考日期（YYYY-MM-DD）")
    ap.add_argument("--generate", action="store_true",
                    help="起草：基于最新随访事件（或 --file 指定）生成一版草稿")
    ap.add_argument("--reset", action="store_true",
                    help="清空该患者 plan_versions.json 的全部版本（不删除 episodic 历史）")
    ap.add_argument("--file", default=None,
                    help="--generate 时指定触发事件 JSON（shape 同 raw_events 文档）；"
                         "缺省取 raw_events 最新一条")
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    profile = CGAProfileStore(str(pdir)).load()
    if profile is None:
        sys.exit(f"未找到画像 {pdir / 'cga_profile.json'}，请先运行 build_initial_cga.py")
    embedder = get_embedder(args.embedder)
    store = EpisodicMemoryStore(embedder.dim, str(pdir))
    lifestyle = (LifestyleProfileStore(str(pdir)).load()
                 or LifestyleProfile(patient_id=args.patient))
    plans_store = PlanVersionStore(str(pdir))
    if args.reset:
        plans_store.save(PlanVersionSet(patient_id=args.patient))
        print(f"[plan] 已清空 {pdir / 'plan_versions.json'} 的全部方案版本（episodic 历史保留）")
    llm = LLMClient(model=None, mode=args.llm, mock_on_error=(args.llm != "remote"))
    engine = SearchEngine(store, profile, embedder, str(pdir),
                          knowledge_dirs=[os.environ.get("HARNESS_KNOWLEDGE_DIR", "knowledge_base")], top_k=5, search_n=50)
    print(f"[plan] patient={args.patient} | embedder={embedder.name} | llm={llm.model}")

    if args.generate:
        event = latest_raw_event(pdir, args.file)
        prev = plans_store.load()
        # 轮次序号 = 当天已用最大序号 + 1（不是版本条数 / plan_id 集合大小：
        # 同轮 revise 会叠多条版本，且 plan_id 可能稀疏，用最大值最稳）
        prefix = f"pln-{datetime.now():%Y%m%d}"
        import re as _re
        nums = [int(m.group(1)) for v in (prev.versions if prev else [])
                for m in [_re.fullmatch(prefix + r"-(\d+)", v.plan_id)] if m]
        seq = (max(nums) + 1) if nums else 1
        plan_id = f"{prefix}-{seq:03d}"
        # 新轮次 = 放弃上一轮未确认草稿（其它 plan_id 的悬空 draft 转 superseded，
        # 保证任何时候至多一个活跃草稿轮次，交互循环总是审查最新草稿）
        if prev:
            for v in prev.versions:
                if v.status == "draft" and v.plan_id != plan_id:
                    v.status = "superseded"
                    v.superseded_at = datetime.now()
                    v.superseded_by = f"{plan_id}-v1"
            plans_store.save(prev)
        with start_episode(args.patient, "initial_plan" if plans_store.current_confirmed() is None
                           else "followup_plan_update", data_dir=args.data_dir,
                           metadata={"trigger_event_id": event["event_id"], "plan_id": plan_id}) as trace:
            record_event("plan_generation_requested", {
                "trigger_event": event, "plan_id": plan_id,
                "has_confirmed_plan": plans_store.current_confirmed() is not None,
            })
            title, content, refs, evidence_refs = generate_draft(
                llm, engine, profile, lifestyle, plans_store, event, today=args.today)
            pv = plans_store.add_version(plan_id, title, content, event["event_id"],
                                         feedback="", source_refs=refs,
                                         evidence_refs=evidence_refs)
            record_event("plan_draft_created", {
                "plan_id": pv.plan_id, "version": pv.version, "title": title,
                "content": content, "source_refs": refs,
                "evidence_refs": evidence_refs,
            })
        print(f"\n✅ 草稿 {pv.plan_id}-v{pv.version} 已生成（status=draft，触发事件 "
              f"{event['event_id']}｜{event.get('occurred_at')}）：")
        print(f"标题：{pv.title}")
        print("-" * 60)
        print(pv.content)
        if refs:
            print("-" * 60)
            print(f"生成依据：{'、'.join(refs)}")
        print("\n下一步：python3 plan_review.py --patient "
              f"{args.patient}（无 flag）进入医生审查，输入修改意见或「确认」。")
        print(f"轨迹：{trace['episode_id']}")
    else:
        interactive_review(llm, store, plans_store, profile, lifestyle,
                           engine, embedder, args.today)


if __name__ == "__main__":
    main()
