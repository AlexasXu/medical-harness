"""轻量 Web 展示前端：患者工作台、对话、随访更新、MIMIC评测。

运行：.venv/bin/streamlit run streamlit_app.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import streamlit as st

from embedder import get_embedder
from harness_loop import build_system_prompt
from llm_client import LLMClient, check_diagnosis_statements, soften_output
from memory_store import (CGAProfileStore, EpisodicMemoryStore,
                           LifestyleProfileStore, PlanVersionStore,
                           RiskAssessmentStore)
from schemas import LifestyleProfile, PlanVersionSet
from screening_tools import (FIELD_LABELS, prior_reported_overrides, resolve_patient_facts,
                             risk_context, run_screenings)
from search_agent import answer_with_search_tools
from search_tool import SearchEngine
from evidence import evidence_grade_label
from trajectory import record_event, start_episode
from medical_api_tools import load_medical_tools

ROOT = Path(__file__).parent
PATIENT_DATA_DIR = Path(os.environ.get("HARNESS_DATA_DIR", ROOT / "patient_data"))
KNOWLEDGE_DIR = Path(os.environ.get("HARNESS_KNOWLEDGE_DIR", ROOT / "knowledge_base"))
MIMIC_CASE_DIR = Path(os.environ.get("MIMIC_SUMMARY_CASE_DIR", ROOT / "data" / "mimic_summary_import"))
MIMIC_EVAL_DIR = Path(os.environ.get("MIMIC_SUMMARY_EVAL_DIR", ROOT / "simulation_data" / "mimic_summary_eval"))
MIMIC_EVAL_FALLBACK_DIR = ROOT / "simulation_data" / "mimic_summary_eval_smoke"


@st.cache_data(show_spinner=False)
def load_mimic_evaluation(eval_dir: str, report_mtime: float, predictions_mtime: float):
    """Load only model outputs; source/reference text is loaded for one selected case."""
    del report_mtime, predictions_mtime
    directory = Path(eval_dir)
    report_path = directory / "evaluation_report.json"
    prediction_path = directory / "predictions.jsonl"
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    predictions = []
    if prediction_path.exists():
        for line in prediction_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(item, dict) and item.get("prediction"):
                    predictions.append(item)
    return report, sorted(predictions, key=lambda item: int(item.get("source_row", 0)))


@st.cache_data(show_spinner=False)
def load_mimic_case(path: str, mtime: float):
    del mtime
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_state(patient: str):
    pdir = PATIENT_DATA_DIR / patient
    profile = CGAProfileStore(str(pdir)).load()
    lifestyle = LifestyleProfileStore(str(pdir)).load() or LifestyleProfile(patient_id=patient)
    plans = PlanVersionStore(str(pdir)).load() or PlanVersionSet(patient_id=patient)
    return pdir, profile, lifestyle, plans


def generate_plan(patient: str, llm_mode: str):
    """通过现有方案闭环生成 draft；不自动确认，避免绕过医生审核。"""
    cmd = [sys.executable, str(ROOT / "plan_review.py"), "--patient", patient,
           "--data-dir", str(PATIENT_DATA_DIR), "--today", date.today().isoformat(),
           "--llm", llm_mode, "--embedder", "hash" if llm_mode == "mock" else "auto", "--generate"]
    return subprocess.run(cmd, text=True, capture_output=True, cwd=ROOT, timeout=240)


def render_plan_evidence(plan):
    refs = list(getattr(plan, "evidence_refs", []) or [])
    if not refs:
        st.caption("该版本没有结构化循证引用（可能是旧版本或离线生成）。")
        return
    st.markdown("##### 循证资料卡")
    for ref in refs:
        with st.expander(f"[{ref.citation_id}] {ref.title}"):
            c1, c2, c3 = st.columns(3)
            c1.metric("证据等级", evidence_grade_label(ref.evidence_grade))
            c2.metric("证据质量分", f"{ref.evidence_quality:.2f}")
            c3.metric("年份", ref.publication_year or "未标注")
            st.caption(f"类型：{ref.evidence_type}｜原始等级：{ref.evidence_level or '未标注'}")
            st.write(f"**适用人群：** {ref.population or '未标注'}")
            st.write(f"**患者适用性：** {ref.applicability or '待医生评估'}")
            st.write(f"**来源：** {ref.source}")
            st.write(ref.excerpt)


def render_dashboard(patient: str, llm_mode: str):
    pdir, profile, lifestyle, plans = load_state(patient)
    if not profile:
        st.error(f"未找到 {pdir / 'cga_profile.json'}，请先初始化病例")
        return
    st.subheader("患者工作台")
    c1, c2, c3 = st.columns(3)
    c1.metric("患者", profile.patient_id)
    c2.metric("年龄", f"{profile.age or '-'} 岁")
    c3.metric("健康问题", len(profile.latest_problems()))
    st.info(f"性别：{profile.gender or '-'}　｜　状态：{'已故（病史回顾）' if profile.deceased else '在册'}")
    st.markdown("#### CGA 健康问题")
    for p in profile.latest_problems():
        st.write(f"**{p.name}**　`{p.category}`　置信度 {p.confidence:.2f}")
        if p.key_focus: st.caption("重点：" + p.key_focus)
    st.markdown("#### 生活画像（有效值）")
    shown_lifestyle = False
    for domain, d in lifestyle.all_effective_values().items():
        if d is None:
            continue
        shown_lifestyle = True
        fields = d.fields or {}
        value = fields.get("summary") or fields.get("value") or "；".join(
            f"{k}: {v}" for k, v in fields.items()
        ) or "-"
        st.write(f"**{domain}**：{value}")
    if not shown_lifestyle:
        st.info("暂无生活画像：该患者当前没有可用于抽取生活画像的随访记录。录入一条随访后，系统会自动更新饮食、活动、睡眠、依从性等领域。")
    st.markdown("#### 结构化风险筛查")
    saved_risks = RiskAssessmentStore(str(pdir)).load()
    if saved_risks and saved_risks.latest_by_tool():
        status_labels = {
            "completed": "已完成", "incomplete": "资料不完整",
            "ineligible": "不适用", "not_implemented": "尚未启用",
        }
        for result in saved_risks.latest_by_tool():
            score = (f"{result.score:g}分" if result.score is not None else
                     status_labels.get(result.status, result.status))
            level = "｜高风险" if result.risk_level == "high" else ""
            st.write(f"**{result.tool_name}**　`{score}{level}`　截至 {result.as_of}")
            st.caption(result.recommendation)
    else:
        st.info("尚无已保存的结构化风险筛查；可到“风险筛查”页面完成评估。")
    st.markdown("#### 当前生效管理方案")
    current = plans.current_confirmed()
    if current:
        st.success(f"{current.title}（v{current.version}，已确认）")
        st.markdown(current.content)
        render_plan_evidence(current)
    else:
        st.warning("暂无已确认的管理方案")
    draft = plans.latest_draft()
    if draft:
        st.markdown("#### 待审核管理计划")
        st.warning(f"{draft.title}（v{draft.version}，草稿）")
        with st.expander("查看草稿内容"):
            st.markdown(draft.content)
            render_plan_evidence(draft)
    if st.button("重新生成管理计划草稿", key=f"generate-plan-{patient}"):
        with st.spinner("正在根据最新随访、画像和知识库生成草稿…"):
            try:
                proc = generate_plan(patient, llm_mode)
            except subprocess.TimeoutExpired:
                st.error("生成超时，请检查模型接口或稍后重试")
                proc = None
        if proc is not None:
            if proc.returncode == 0:
                st.success("新的管理计划草稿已生成，尚未确认")
                st.code(proc.stdout, language="text")
                st.rerun()
            else:
                st.error(proc.stderr or proc.stdout or "管理计划生成失败")


def render_chat(patient: str, llm_mode: str):
    pdir, profile, lifestyle, _ = load_state(patient)
    if not profile: st.error("请先初始化患者画像"); return
    # Each resident owns a separate conversation history; switching profiles must
    # never pass the previous resident's messages into online query planning.
    messages_key = f"messages_{patient}"
    if messages_key not in st.session_state:
        st.session_state[messages_key] = []
    messages = st.session_state[messages_key]
    medical_tools = None
    if llm_mode != "mock":
        try:
            medical_tools = load_medical_tools(patient, pdir, as_of=date.today().isoformat())
        except (OSError, ValueError):
            st.error("在线档案接口配置无效，请核对接口地址和当前居民身份映射。")
            return
    if medical_tools:
        st.caption("已连接当前居民的在线档案查询工具")
    conv_key = f"conversation_id_{patient}"
    if conv_key not in st.session_state:
        import uuid
        st.session_state[conv_key] = f"conv_{uuid.uuid4().hex}"
    for m in messages:
        with st.chat_message(m["role"]): st.markdown(m["content"])
    query = st.chat_input("输入患者问题，例如：最近血氧记录如何？")
    if not query: return
    with st.chat_message("user"): st.markdown(query)
    with start_episode(patient, "resident_chat", data_dir=PATIENT_DATA_DIR,
                       conversation_id=st.session_state[conv_key],
                       metadata={"channel": "streamlit"}) as trace:
        record_event("user_message", {"content": query})
        embedder = get_embedder("hash" if llm_mode == "mock" else "auto")
        store = EpisodicMemoryStore(embedder.dim, str(pdir))
        engine = SearchEngine(store, profile, embedder, str(pdir), knowledge_dirs=[str(KNOWLEDGE_DIR)])
        llm = LLMClient(mode=llm_mode, mock_on_error=True)
        plans = PlanVersionStore(str(pdir)).load() or PlanVersionSet(patient_id=patient)
        turn = answer_with_search_tools(
            llm, engine, build_system_prompt(
                profile, lifestyle, date.today().isoformat(), plans,
                RiskAssessmentStore(str(pdir)).load()),
            messages, query,
            [p.name for p in profile.latest_problems()], max_tokens=1800,
            medical_tools=medical_tools)
        res = turn.result
        searches = turn.searches
        user_results, knowledge_results = turn.user_results, turn.knowledge_results
        record_event("search_plan", {
            "searches": searches,
            "mode": "native_tool_calling" if turn.native_tools else "json_compatibility",
            "fallback_reason": turn.fallback_reason,
        })
        hits = check_diagnosis_statements(res.text)
        answer = soften_output(res.text, hits)
        record_event("assistant_message", {"content": answer, "run_id": res.run_id,
                                            "guardrail_hits": hits})
    tool_mode = "原生工具调用" if turn.native_tools else "兼容检索"
    with st.chat_message("assistant"):
        st.markdown(answer)
        st.caption(f"模式：{res.mode}｜{tool_mode}｜本地检索 {len(user_results)+len(knowledge_results)} 条｜在线查询 {len(turn.tool_results)} 次")
    if turn.tool_results:
        with st.expander("查看在线档案查询结果", expanded=True):
            for item in turn.tool_results:
                st.markdown(f"**{item['name']}**")
                result = item["result"]
                if result.get("ok"):
                    window = result.get("query_window", {})
                    st.caption(f"查询范围：{window.get('start_date', '-')} — {window.get('end_date', '-')}")
                else:
                    st.warning((result.get("error") or {}).get("message", "在线查询失败"))
                st.json(result, expanded=False)
    with st.expander("查看本轮引用与检索依据", expanded=bool(knowledge_results)):
        if knowledge_results:
            st.markdown("**医学文献 / 知识库**")
            for i, r in enumerate(knowledge_results, 1):
                # doc_ref 是知识库原始文献字段（如 PDF/指南名）；source 是主题文档名。
                ref = r.doc_ref or r.source
                st.markdown(f"**[{i}] {ref}**")
                st.caption(
                    f"{r.title}｜证据等级 {evidence_grade_label(r.evidence_grade)}"
                    f"（原始 {r.evidence_level or '未标注'}）｜综合匹配 {r.score:.3f}｜"
                    f"语义 {r.semantic_score:.3f} / 词面 {r.lexical_score:.3f}")
                st.write(f"适用人群：{r.population or '未标注'}")
                st.write(f"患者适用性：{r.applicability or '待医生评估'}")
                st.write(r.content)
        else:
            st.caption("本轮没有检索到医学文献；回答主要基于患者画像、既往记录或当前方案。")
        if user_results:
            st.markdown("**患者记录 / 画像依据**")
            for r in user_results:
                date_label = f"（{r.occurred_at[:10]}）" if r.occurred_at else ""
                st.write(f"- {r.title}{date_label}｜来源：{r.source}")
    st.session_state[messages_key] += [{"role":"user", "content":query}, {"role":"assistant", "content":answer}]
    st.caption(f"轨迹：{trace['episode_id']}")


def render_followup(patient: str, llm_mode: str):
    st.subheader("随访更新")
    with st.form("followup"):
        occurred = st.text_input("发生时间", date.today().isoformat() + " 10:00:00")
        category = st.text_input("类别", "随访")
        raw = st.text_area("随访原文", height=180, placeholder="例如：今日查房，血压128/78mmHg，血氧96%……")
        submitted = st.form_submit_button("提交并更新画像")
    upload = st.file_uploader("或上传随访 JSON", type="json")
    if submitted or upload:
        payload = json.loads(upload.getvalue()) if upload else {"occurred_at": occurred, "event_type":"followup", "category":category, "raw":raw}
        if not payload.get("raw"): st.error("随访原文不能为空"); return
        before = load_state(patient)[1].model_dump()
        cmd = [sys.executable, str(ROOT/"ingest_event.py"), "--patient", patient,
               "--data-dir", str(PATIENT_DATA_DIR), "--today", date.today().isoformat(),
               "--llm", llm_mode, "--embedder", "hash" if llm_mode == "mock" else "auto",
               "--file", "/dev/stdin"]
        with start_episode(patient, "followup_ingestion", data_dir=PATIENT_DATA_DIR,
                           metadata={"channel": "streamlit"}) as trace:
            record_event("followup_submitted", payload)
            proc = subprocess.run(cmd, input=json.dumps(payload, ensure_ascii=False), text=True, capture_output=True, cwd=ROOT)
            record_event("ingestion_result", {
                "returncode": proc.returncode, "stdout": proc.stdout,
                "stderr": proc.stderr,
            })
        if proc.returncode: st.error(proc.stderr or proc.stdout); return
        after = load_state(patient)[1].model_dump()
        st.caption(f"轨迹：{trace['episode_id']}")
        st.success("随访已写入并完成增量处理")
        st.code(proc.stdout)
        st.markdown("#### 更新摘要")
        st.write(f"CGA 领域：{len(before.get('domains', []))} → {len(after.get('domains', []))}")
        st.write("生活画像和原始事件已同步写入 patient_data。")
        st.info("如需重新起草管理方案，请运行 plan_review.py --generate。")
        if st.button("根据这次随访重新生成管理计划", key=f"generate-followup-plan-{patient}"):
            with st.spinner("正在生成随访后管理计划草稿…"):
                try:
                    proc = generate_plan(patient, llm_mode)
                except subprocess.TimeoutExpired:
                    st.error("生成超时，请检查模型接口或稍后重试")
                    proc = None
            if proc is not None:
                if proc.returncode == 0:
                    st.success("管理计划草稿已生成，请到患者工作台查看并审核")
                    st.code(proc.stdout, language="text")
                else:
                    st.error(proc.stderr or proc.stdout or "管理计划生成失败")


def _optional_bool(label: str, key: str):
    value = st.selectbox(label, ["未知", "是", "否"], key=key)
    return None if value == "未知" else value == "是"


def _render_risk_result(result):
    status_labels = {
        "completed": "已完成", "incomplete": "资料不完整",
        "ineligible": "不适用", "not_implemented": "尚未启用",
    }
    score = f"｜{result.score:g}/{result.score_max:g}分" if result.score is not None else ""
    level = "｜高风险" if result.risk_level == "high" else (
        "｜未达高风险阈值" if result.risk_level == "not_high" else "")
    title = f"{result.tool_name}：{status_labels[result.status]}{score}{level}"
    if result.status == "completed" and result.risk_level == "high":
        st.error(title)
    elif result.status == "completed":
        st.success(title)
    elif result.status == "incomplete":
        st.warning(title)
    else:
        st.info(title)
    st.write(result.recommendation)
    if result.eligibility_reasons:
        st.caption("适用性：" + "；".join(result.eligibility_reasons))
    if result.missing_fields:
        st.caption("待补：" + "、".join(FIELD_LABELS.get(x, x) for x in result.missing_fields))
    rows = []
    for item in result.inputs:
        if item.value is None and item.points is None:
            continue
        value = item.value
        if isinstance(value, bool):
            value = "是" if value else "否"
        elif value is not None:
            value = str(value)
        rows.append({
            "项目": FIELD_LABELS.get(item.name, item.name), "值": value,
            "单位": item.unit, "分值": item.points if item.points is not None else "-",
            "时间": item.observed_at or "-", "来源": item.source_ref or "-",
        })
    if rows:
        st.dataframe(rows, width="stretch", hide_index=True)
    if result.rule_trace:
        with st.expander("查看规则计算明细"):
            for line in result.rule_trace:
                st.write("- " + line)


def render_risk_screening(patient: str):
    pdir, profile, lifestyle, _ = load_state(patient)
    if not profile:
        st.error("请先初始化患者画像")
        return
    st.subheader("结构化风险筛查")
    st.caption("量表由版本化规则代码计算；模型不负责心算。未知项不会按0分或“否”处理，筛查高风险不等于确诊。")
    as_of = st.date_input("评估日期", date.today(), key=f"risk_as_of_{patient}").isoformat()
    saved = RiskAssessmentStore(str(pdir)).load()
    answer_key = f"risk_answers_{patient}"
    if answer_key not in st.session_state:
        st.session_state[answer_key] = prior_reported_overrides(saved)

    with st.expander("补录问卷信息", expanded=False):
        st.caption("这里只补录档案中没有的事实；每项默认“未知”。")
        with st.form(f"risk_form_{patient}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                waist = st.number_input("腰围（cm，0表示未知）", min_value=0.0, max_value=250.0,
                                        value=float(st.session_state[answer_key].get("waist_cm") or 0.0))
                diabetes_fh = _optional_bool("糖尿病一级亲属家族史", f"diab_fh_{patient}")
                alarm = _optional_bool("当前有消化道警示症状", f"alarm_gi_{patient}")
                gastric_fh = _optional_bool("胃癌一级亲属家族史", f"gastric_fh_{patient}")
                pack18 = _optional_bool("吸烟累计≥18包年", f"pack18_{patient}")
                alcohol = _optional_bool("每周≥2次高度白酒且持续≥1年", f"alcohol_{patient}")
            with c2:
                high_salt = _optional_bool("高盐饮食每周≥1次", f"salt_{patient}")
                irregular = _optional_bool("饮食不规律", f"irregular_{patient}")
                preserved = _optional_bool("腌制食品每周≥1次", f"preserved_{patient}")
                crc_fh = _optional_bool("结直肠癌一级亲属史", f"crc_fh_{patient}")
                malignancy = _optional_bool("本人任何恶性肿瘤史", f"malignancy_{patient}")
                polyp = _optional_bool("本人肠道息肉史", f"polyp_{patient}")
            with c3:
                constipation = _optional_bool("慢性便秘", f"constipation_{patient}")
                diarrhea = _optional_bool("慢性腹泻", f"diarrhea_{patient}")
                bloody = _optional_bool("黏液血便", f"bloody_{patient}")
                trauma = _optional_bool("近20年重大精神创伤/不良事件", f"trauma_{patient}")
                appendix = _optional_bool("慢性阑尾炎或阑尾切除史", f"appendix_{patient}")
                biliary = _optional_bool("慢性胆道疾病或胆囊切除史", f"biliary_{patient}")
            submitted = st.form_submit_button("应用补录信息")
        if submitted:
            values = {
                "waist_cm": waist or None, "diabetes_family_history": diabetes_fh,
                "alarm_gi_symptoms": alarm, "gastric_cancer_family_history": gastric_fh,
                "smoking_18_pack_years": pack18,
                "high_proof_alcohol_twice_weekly": alcohol, "high_salt_weekly": high_salt,
                "irregular_meals": irregular, "preserved_food_weekly": preserved,
                "crc_family_history": crc_fh, "personal_malignancy_history": malignancy,
                "intestinal_polyp_history": polyp, "chronic_constipation": constipation,
                "chronic_diarrhea": diarrhea, "mucous_bloody_stool": bloody,
                "major_adverse_life_event": trauma, "appendicitis_or_appendectomy": appendix,
                "biliary_disease_or_cholecystectomy": biliary,
            }
            # None means still unknown; preserve an earlier explicit answer unless user changes it.
            st.session_state[answer_key].update({k: v for k, v in values.items() if v is not None})
            st.rerun()

    facts = resolve_patient_facts(
        pdir, profile, lifestyle, as_of, st.session_state[answer_key])
    results = run_screenings(patient, facts, as_of)
    for result in results:
        with st.container(border=True):
            _render_risk_result(result)

    if st.button("保存本次筛查结果", key=f"save-risk-{patient}"):
        with start_episode(patient, "risk_screening", data_dir=PATIENT_DATA_DIR,
                           metadata={"channel": "streamlit", "as_of": as_of}) as trace:
            record_event("risk_inputs_resolved", {
                "available_fields": sorted(k for k, v in facts.items()
                                           if not k.startswith("_") and v is not None)})
            for result in results:
                record_event("risk_assessment_completed", result.model_dump(mode="json"))
            RiskAssessmentStore(str(pdir)).append(results)
            record_event("risk_assessments_persisted", {
                "assessment_ids": [r.assessment_id for r in results]})
        st.success(f"已保存4项筛查结果；轨迹：{trace['episode_id']}")
        st.rerun()


def render_mimic_evaluation():
    st.subheader("MIMIC 临床摘要评测")
    st.warning(
        "当前是 Kaggle 第三方 MIMIC 衍生摘要集：许可证与来源说明不完整，仅用于本地实验，"
        "不是官方100人纵向 EHR Demo。"
    )
    eval_dir = MIMIC_EVAL_DIR
    if not (eval_dir / "predictions.jsonl").exists():
        eval_dir = MIMIC_EVAL_FALLBACK_DIR
    report_path = eval_dir / "evaluation_report.json"
    prediction_path = eval_dir / "predictions.jsonl"
    report_mtime = report_path.stat().st_mtime if report_path.exists() else 0.0
    predictions_mtime = prediction_path.stat().st_mtime if prediction_path.exists() else 0.0
    report, predictions = load_mimic_evaluation(
        str(eval_dir), report_mtime, predictions_mtime)
    if not report and not predictions:
        st.info("尚无100例评测结果，请先运行 scripts/evaluate_mimic_summary.py。")
        return

    metrics = report.get("metrics") or {}
    requested = int(report.get("requested_cases") or 100)
    completed = int(report.get("completed_cases") or len(predictions))
    failed = int(report.get("failed_cases") or 0)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("处理进度", f"{completed}/{requested}")
    c2.metric("ROUGE-1 F1", f"{float(metrics.get('rouge_1_f1', 0)):.4f}")
    c3.metric("ROUGE-2 F1", f"{float(metrics.get('rouge_2_f1', 0)):.4f}")
    c4.metric("ROUGE-L F1", f"{float(metrics.get('rouge_l_f1', 0)):.4f}")
    c5.metric("数值回链", f"{float(metrics.get('numeric_source_support', 0)):.4f}")
    progress = min(1.0, completed / max(1, requested))
    st.progress(progress, text=f"已完成 {completed}，失败 {failed}，待处理 {max(0, requested-completed)}")

    if not predictions:
        return
    table = [{
        "病例": int(item["source_row"]),
        "ROUGE-1": item.get("rouge_1_f1", 0),
        "ROUGE-2": item.get("rouge_2_f1", 0),
        "ROUGE-L": item.get("rouge_l_f1", 0),
        "数值回链": item.get("numeric_source_support", "-"),
        "输入字符": item.get("input_chars", 0),
        "输出字符": item.get("prediction_chars", 0),
        "模型": item.get("model", ""),
    } for item in predictions]
    st.markdown("#### 总览")
    st.dataframe(table, width="stretch", hide_index=True)

    rows = [int(item["source_row"]) for item in predictions]
    selected_row = st.selectbox("查看病例", rows, format_func=lambda value: f"病例 {value:03d}")
    selected = next(item for item in predictions if int(item["source_row"]) == selected_row)
    source_path = MIMIC_CASE_DIR / selected["source_file"]
    if not source_path.exists():
        st.error(f"缺少导入病例文件：{source_path.name}")
        return
    case = load_mimic_case(str(source_path), source_path.stat().st_mtime)
    reference = str((case.get("benchmark_target") or {}).get("reference_summary") or "")
    source_text = "\n\n".join(str(event.get("raw") or "")
                                for event in case.get("events") or [])

    st.markdown("#### 模型与参考对照")
    left, right = st.columns(2)
    with left:
        st.markdown("##### 模型摘要")
        st.markdown(selected["prediction"])
    with right:
        st.markdown("##### 参考摘要")
        st.text(reference)
    with st.expander("查看输入临床原文"):
        st.text(source_text)
    st.caption(
        f"run_id: {selected.get('run_id', '-')}｜模型：{selected.get('model', '-')}｜"
        f"ROUGE-L：{float(selected.get('rouge_l_f1', 0)):.4f}"
    )


def main():
    st.set_page_config(page_title="慢病管理 Harness", layout="wide")
    st.title("老年慢病管理 Harness")
    page = st.sidebar.radio("功能", ["患者工作台", "对话", "随访更新", "风险筛查", "MIMIC评测", "MIMIC指标预测"])
    if page == "MIMIC指标预测":
        from forecasting.ui import render_forecast_demo
        render_forecast_demo(ROOT)
        return
    if page == "MIMIC评测":
        render_mimic_evaluation()
        return
    patients = sorted(p.parent.name for p in PATIENT_DATA_DIR.glob("*/cga_profile.json"))
    if not patients:
        st.info("当前患者目录尚无已初始化档案。请先运行批处理或导入患者，再刷新页面。")
        st.caption(f"患者目录：{PATIENT_DATA_DIR}")
        return
    patient = st.sidebar.selectbox("患者", patients)
    llm_mode = st.sidebar.selectbox("LLM 模式", ["auto", "mock"])
    if page == "患者工作台": render_dashboard(patient, llm_mode)
    elif page == "对话": render_chat(patient, llm_mode)
    elif page == "随访更新": render_followup(patient, llm_mode)
    else: render_risk_screening(patient)


if __name__ == "__main__": main()
