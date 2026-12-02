"""Versioned, deterministic clinical screening tools.

The LLM may help locate candidate facts, but it never computes scores or decides
thresholds.  Every result contains applicability, missingness and a replayable
rule trace.  Screening risk is not a diagnosis.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, Callable, Optional

from schemas import (LifestyleProfile, PatientCGAProfile, RiskAssessmentInput,
                     RiskAssessmentResult, RiskAssessmentSet)


TOOL_NAMES = {
    "CDRS": "中国糖尿病风险评分",
    "CHINA_PAR": "中国ASCVD十年风险评估（China-PAR）",
    "GC_RSS": "GC-RSS中国胃癌风险评分",
    "CRC_LEGACY": "结直肠癌筛查高危因素量化问卷",
}

TOOL_VERSIONS = {
    "CDRS": "NCDRS_2013_CUTOFF25",
    "CHINA_PAR": "PENDING_VALIDATED_FORMULA",
    "GC_RSS": "GC_RSS_2021_CUTOFF5_USER_TABLE_V1",
    "CRC_LEGACY": "CRC_HIGH_RISK_QUESTIONNAIRE_USER_V1",
}

FIELD_LABELS = {
    "age": "年龄", "sex": "性别", "systolic_bp": "收缩压",
    "waist_cm": "腰围", "bmi": "BMI", "diabetes_family_history": "糖尿病一级亲属家族史",
    "known_diabetes": "已确诊糖尿病", "deceased": "死亡状态",
    "established_ascvd": "已有ASCVD", "region_north": "南方/北方",
    "residence_urban": "城市/农村", "total_cholesterol": "总胆固醇",
    "hdl_c": "HDL-C", "diastolic_bp": "舒张压", "antihypertensive": "服用降压药",
    "current_smoker": "当前吸烟", "ascvd_family_history": "心脑血管病家族史",
    "gastric_cancer_family_history": "胃癌一级亲属家族史",
    "smoking_18_pack_years": "吸烟≥18包年", "high_proof_alcohol_twice_weekly": "每周≥2次高度白酒",
    "high_salt_weekly": "高盐饮食每周≥1次", "irregular_meals": "饮食不规律",
    "preserved_food_weekly": "腌制食品每周≥1次", "alarm_gi_symptoms": "消化道警示症状",
    "crc_family_history": "结直肠癌一级亲属史", "personal_malignancy_history": "本人恶性肿瘤史",
    "intestinal_polyp_history": "本人肠道息肉史", "chronic_constipation": "慢性便秘",
    "chronic_diarrhea": "慢性腹泻", "mucous_bloody_stool": "黏液血便",
    "major_adverse_life_event": "重大精神创伤/不良生活事件",
    "appendicitis_or_appendectomy": "慢性阑尾炎或阑尾切除史",
    "biliary_disease_or_cholecystectomy": "慢性胆道疾病或胆囊切除史",
}


def _meta(facts: dict, name: str) -> dict:
    return dict((facts.get("_meta") or {}).get(name) or {})


def _input(facts: dict, name: str, *, unit: str = "") -> RiskAssessmentInput:
    value = facts.get(name)
    meta = _meta(facts, name)
    return RiskAssessmentInput(
        name=name, value=value, unit=unit,
        observed_at=meta.get("observed_at"), source_ref=meta.get("source_ref", ""),
        status=meta.get("status") or ("missing" if value is None else "observed"),
    )


def _result(patient_id: str, tool: str, as_of: str, status: str,
            inputs: list[RiskAssessmentInput], **kwargs) -> RiskAssessmentResult:
    return RiskAssessmentResult(
        assessment_id=f"risk-{tool.lower().replace('_', '-')}-{patient_id}-{as_of}",
        patient_id=patient_id, tool_code=tool, tool_name=TOOL_NAMES[tool],
        tool_version=TOOL_VERSIONS[tool], as_of=as_of, status=status,
        inputs=inputs, **kwargs,
    )


def _missing(inputs: list[RiskAssessmentInput], required: list[str]) -> list[str]:
    by_name = {row.name: row for row in inputs}
    return [name for name in required
            if name not in by_name or by_name[name].value is None]


def _common_ineligible(patient_id: str, tool: str, as_of: str,
                       inputs: list[RiskAssessmentInput], facts: dict) -> Optional[RiskAssessmentResult]:
    if facts.get("deceased") is True:
        return _result(
            patient_id, tool, as_of, "ineligible", inputs,
            eligibility_reasons=["患者已故，不进行新的预防性风险筛查"],
            recommendation="仅用于病史回顾，不触发筛查计划。")
    return None


def calculate_cdrs(patient_id: str, facts: dict, as_of: str) -> RiskAssessmentResult:
    required = ["known_diabetes", "age", "sex", "systolic_bp", "waist_cm", "bmi",
                "diabetes_family_history"]
    inputs = [_input(facts, "deceased"), _input(facts, "known_diabetes")]
    inputs += [_input(facts, name, unit={"systolic_bp": "mmHg", "waist_cm": "cm",
                                        "bmi": "kg/m²"}.get(name, ""))
               for name in required if name != "known_diabetes"]
    common = _common_ineligible(patient_id, "CDRS", as_of, inputs, facts)
    if common:
        return common
    if facts.get("known_diabetes") is True:
        return _result(
            patient_id, "CDRS", as_of, "ineligible", inputs,
            eligibility_reasons=["已有糖尿病诊断；CDRS用于筛查未诊断的2型糖尿病"],
            recommendation="进入已确诊糖尿病的控制状况与并发症管理流程。")
    age = facts.get("age")
    if age is not None and not 20 <= float(age) <= 74:
        return _result(
            patient_id, "CDRS", as_of, "ineligible", inputs,
            eligibility_reasons=["年龄不在20—74岁适用范围"],
            recommendation="根据实际年龄选择其他糖尿病筛查路径。")
    missing = _missing(inputs, required)
    if missing:
        return _result(
            patient_id, "CDRS", as_of, "incomplete", inputs,
            missing_fields=missing, recommendation="补齐缺失信息后再计算，未知项不得按0分处理。")

    sex = str(facts["sex"]).lower()
    if sex not in {"男", "男性", "male", "m", "女", "女性", "female", "f"}:
        return _result(patient_id, "CDRS", as_of, "incomplete", inputs,
                       missing_fields=["sex"], recommendation="请确认生理性别后再计算。")
    age = float(facts["age"]); sbp = float(facts["systolic_bp"])
    waist = float(facts["waist_cm"]); bmi = float(facts["bmi"])
    male = sex in {"男", "男性", "male", "m"}
    age_points = (0 if age < 25 else 4 if age < 35 else 8 if age < 40 else
                  11 if age < 45 else 12 if age < 50 else 13 if age < 55 else
                  15 if age < 60 else 16 if age < 65 else 18)
    sbp_points = (0 if sbp < 110 else 1 if sbp < 120 else 3 if sbp < 130 else
                  6 if sbp < 140 else 7 if sbp < 150 else 8 if sbp < 160 else 10)
    waist_cuts = [75, 80, 85, 90, 95] if male else [70, 75, 80, 85, 90]
    waist_points = next((p for cut, p in zip(waist_cuts, [0, 3, 5, 7, 8]) if waist < cut), 10)
    bmi_points = 0 if bmi < 22 else 1 if bmi < 24 else 3 if bmi < 30 else 5
    family_points = 6 if bool(facts["diabetes_family_history"]) else 0
    sex_points = 2 if male else 0
    points = {"age": age_points, "systolic_bp": sbp_points, "waist_cm": waist_points,
              "bmi": bmi_points, "diabetes_family_history": family_points, "sex": sex_points}
    for row in inputs:
        if row.name in points:
            row.points = points[row.name]
    score = sum(points.values())
    high = score >= 25
    return _result(
        patient_id, "CDRS", as_of, "completed", inputs, score=score, score_max=51,
        risk_level="high" if high else "not_high",
        recommendation=("属于糖尿病高风险筛查人群；建议由医生评估血糖并判断是否需要OGTT。"
                        if high else "本量表未达到高风险阈值；仍需结合其他高危因素和常规筛查。"),
        rule_trace=[f"{FIELD_LABELS[k]}：{v}分" for k, v in points.items()] +
                   [f"总分{score}分，{'达到' if high else '未达到'}25分阈值"],
    )


def calculate_gc_rss(patient_id: str, facts: dict, as_of: str) -> RiskAssessmentResult:
    required = ["age", "sex", "gastric_cancer_family_history", "smoking_18_pack_years",
                "high_proof_alcohol_twice_weekly", "bmi", "high_salt_weekly",
                "irregular_meals", "preserved_food_weekly", "alarm_gi_symptoms"]
    inputs = [_input(facts, "deceased")] + [
        _input(facts, name, unit="kg/m²" if name == "bmi" else "") for name in required]
    common = _common_ineligible(patient_id, "GC_RSS", as_of, inputs, facts)
    if common:
        return common
    age = facts.get("age")
    if age is not None and not 40 <= float(age) <= 74:
        return _result(patient_id, "GC_RSS", as_of, "ineligible", inputs,
                       eligibility_reasons=["年龄不在40—74岁适用范围"],
                       recommendation="根据年龄和临床情况选择其他胃癌评估路径。")
    if facts.get("alarm_gi_symptoms") is True:
        return _result(patient_id, "GC_RSS", as_of, "ineligible", inputs,
                       eligibility_reasons=["存在消化道警示症状，不应仅按无症状筛查处理"],
                       recommendation="进入症状评估和就医路径，由医生判断是否需要胃镜等检查。")
    if age is not None and 40 <= float(age) < 45:
        return _result(patient_id, "GC_RSS", as_of, "not_implemented", inputs,
                       eligibility_reasons=["提供的适用范围含40—44岁，但评分表未给出该年龄段分值"],
                       recommendation="核对量表原始版本后再启用该年龄段计算。")
    missing = _missing(inputs, required)
    if missing:
        return _result(patient_id, "GC_RSS", as_of, "incomplete", inputs,
                       missing_fields=missing,
                       recommendation="补齐问卷后计算；未知生活方式或家族史不得按无风险处理。")
    age = float(facts["age"]); bmi = float(facts["bmi"])
    sex = str(facts["sex"]).lower()
    if sex not in {"男", "男性", "male", "m", "女", "女性", "female", "f"}:
        return _result(patient_id, "GC_RSS", as_of, "incomplete", inputs,
                       missing_fields=["sex"], recommendation="请确认生理性别后再计算。")
    male = sex in {"男", "男性", "male", "m"}
    age_points = 0 if age < 50 else 1 if age < 55 else 2 if age < 60 else 3 if age < 65 else 4
    points = {
        "age": age_points, "sex": 2 if male else 0,
        "gastric_cancer_family_history": int(bool(facts["gastric_cancer_family_history"])),
        "smoking_18_pack_years": int(bool(facts["smoking_18_pack_years"])),
        "high_proof_alcohol_twice_weekly": int(bool(facts["high_proof_alcohol_twice_weekly"])),
        "bmi": 1 if bmi < 18.5 else 0,
        "high_salt_weekly": int(bool(facts["high_salt_weekly"])),
        "irregular_meals": int(bool(facts["irregular_meals"])),
        "preserved_food_weekly": int(bool(facts["preserved_food_weekly"])),
    }
    for row in inputs:
        if row.name in points:
            row.points = points[row.name]
    score = sum(points.values()); high = score >= 5
    return _result(
        patient_id, "GC_RSS", as_of, "completed", inputs, score=score, score_max=13,
        risk_level="high" if high else "not_high",
        recommendation=("GC-RSS达到高风险阈值，建议由医生评估胃镜筛查。"
                        if high else "GC-RSS未达到5分阈值；该结果不能排除胃癌。"),
        rule_trace=[f"{FIELD_LABELS[k]}：{v}分" for k, v in points.items()] +
                   [f"总分{score}分，{'达到' if high else '未达到'}5分阈值"],
    )


def calculate_crc_legacy(patient_id: str, facts: dict, as_of: str) -> RiskAssessmentResult:
    primary = ["crc_family_history", "personal_malignancy_history", "intestinal_polyp_history"]
    secondary = ["chronic_constipation", "chronic_diarrhea", "mucous_bloody_stool",
                 "major_adverse_life_event", "appendicitis_or_appendectomy",
                 "biliary_disease_or_cholecystectomy"]
    required = primary + secondary
    inputs = [_input(facts, "deceased")] + [_input(facts, name) for name in required]
    common = _common_ineligible(patient_id, "CRC_LEGACY", as_of, inputs, facts)
    if common:
        return common
    positive_primary = [name for name in primary if facts.get(name) is True]
    positive_secondary = [name for name in secondary if facts.get(name) is True]
    high = bool(positive_primary) or len(positive_secondary) >= 2
    trace = ([f"命中直接高危项：{FIELD_LABELS[name]}" for name in positive_primary] +
             [f"命中组合项：{FIELD_LABELS[name]}" for name in positive_secondary])
    if high:
        return _result(
            patient_id, "CRC_LEGACY", as_of, "completed", inputs,
            risk_level="high", recommendation="问卷判定为高危，建议由医生评估结肠镜筛查。",
            rule_trace=trace + ["符合至少1项直接高危，或组合项达到2项"])
    missing = _missing(inputs, required)
    if missing:
        return _result(patient_id, "CRC_LEGACY", as_of, "incomplete", inputs,
                       missing_fields=missing,
                       recommendation="尚不能排除高危；补齐问卷，未知项不得按否处理。",
                       rule_trace=trace)
    return _result(patient_id, "CRC_LEGACY", as_of, "completed", inputs,
                   risk_level="not_high", recommendation="本版问卷未判定为高危；有症状仍应就医。",
                   rule_trace=["未命中直接高危项，组合项少于2项"])


def calculate_china_par(patient_id: str, facts: dict, as_of: str) -> RiskAssessmentResult:
    required = ["age", "sex", "region_north", "residence_urban", "waist_cm",
                "total_cholesterol", "hdl_c", "systolic_bp", "diastolic_bp",
                "antihypertensive", "known_diabetes", "current_smoker", "ascvd_family_history"]
    inputs = [_input(facts, "deceased"), _input(facts, "established_ascvd")]
    inputs += [_input(facts, name) for name in required]
    common = _common_ineligible(patient_id, "CHINA_PAR", as_of, inputs, facts)
    if common:
        return common
    if facts.get("established_ascvd") is True:
        return _result(patient_id, "CHINA_PAR", as_of, "ineligible", inputs,
                       eligibility_reasons=["已有明确ASCVD，不以一级预防十年风险替代既有疾病管理"],
                       recommendation="进入ASCVD二级预防和现有疾病管理流程。")
    return _result(
        patient_id, "CHINA_PAR", as_of, "not_implemented", inputs,
        missing_fields=_missing(inputs, required),
        eligibility_reasons=["尚未配置并验证China-PAR完整性别方程、交互项和基线风险"],
        recommendation="当前仅收集输入，不生成风险百分比；完成公式验证后再启用。")


CALCULATORS: dict[str, Callable[[str, dict, str], RiskAssessmentResult]] = {
    "CDRS": calculate_cdrs,
    "CHINA_PAR": calculate_china_par,
    "GC_RSS": calculate_gc_rss,
    "CRC_LEGACY": calculate_crc_legacy,
}


def run_screenings(patient_id: str, facts: dict, as_of: Optional[str] = None,
                   tools: Optional[list[str]] = None) -> list[RiskAssessmentResult]:
    """Run selected tools. Unknown/missing fields never silently become zero/false."""
    anchor = as_of or date.today().isoformat()
    selected = tools or list(CALCULATORS)
    unknown = [tool for tool in selected if tool not in CALCULATORS]
    if unknown:
        raise ValueError(f"未知筛查工具：{','.join(unknown)}")
    return [CALCULATORS[tool](patient_id, facts, anchor) for tool in selected]


def _event_date(raw: Any) -> str:
    value = str(raw or "")[:10]
    return value if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value) else ""


def _put_latest(facts: dict, name: str, value: Any, observed_at: str,
                source_ref: str, status: str = "observed") -> None:
    meta = facts.setdefault("_meta", {})
    old = meta.get(name) or {}
    if facts.get(name) is None or (observed_at and observed_at >= str(old.get("observed_at") or "")):
        facts[name] = value
        meta[name] = {"observed_at": observed_at or None, "source_ref": source_ref,
                      "status": status}


def resolve_patient_facts(pdir: Path, profile: PatientCGAProfile,
                          lifestyle: Optional[LifestyleProfile] = None,
                          as_of: Optional[str] = None,
                          overrides: Optional[dict[str, Any]] = None) -> dict:
    """Resolve common structured facts from the current file-backed patient record.

    Extraction is deliberately conservative.  Absence of a phrase never becomes
    ``False``; questionnaire fields remain ``None`` until explicitly recorded.
    """
    anchor = as_of or date.today().isoformat()
    facts: dict[str, Any] = {"_meta": {}}
    _put_latest(facts, "age", profile.age, anchor, "cga_profile.json", "derived")
    _put_latest(facts, "sex", profile.gender, anchor, "cga_profile.json", "derived")
    _put_latest(facts, "deceased", profile.deceased, anchor, "cga_profile.json", "observed")
    problems = profile.latest_problems()
    chronic_names = " ".join(p.name for p in problems if p.category == "chronic")
    all_names = " ".join(p.name for p in problems)
    known_diabetes = "糖尿病" in chronic_names and "糖尿病前期" not in chronic_names
    established_ascvd = any(k in chronic_names for k in ("冠状动脉", "冠心病", "心肌梗死", "脑卒中", "脑梗"))
    malignancy = any(p.category == "tumor" for p in problems)
    if known_diabetes:
        _put_latest(facts, "known_diabetes", True, profile.updated_at.date().isoformat(),
                    "cga_profile.json", "derived")
    if established_ascvd:
        _put_latest(facts, "established_ascvd", True, profile.updated_at.date().isoformat(),
                    "cga_profile.json", "derived")
    if malignancy:
        _put_latest(facts, "personal_malignancy_history", True,
                    profile.updated_at.date().isoformat(), "cga_profile.json", "derived")
    if "肠道息肉" in all_names or "结肠息肉" in all_names:
        _put_latest(facts, "intestinal_polyp_history", True,
                    profile.updated_at.date().isoformat(), "cga_profile.json", "derived")

    dated_patterns = {
        "systolic_bp": (r"(20\d{2}-\d{2}-\d{2})\s*[:：]\s*(\d{2,3})\s*/\s*(\d{2,3})", float, 1),
        "diastolic_bp": (r"(20\d{2}-\d{2}-\d{2})\s*[:：]\s*(\d{2,3})\s*/\s*(\d{2,3})", float, 2),
        "bmi": (r"BMI\s*[:：]\s*(20\d{2}-\d{2}-\d{2})\s*[:：]\s*(\d+(?:\.\d+)?)", float, 1),
        "waist_cm": (r"腰围\s*[:：]\s*(20\d{2}-\d{2}-\d{2})\s*[:：]\s*(\d+(?:\.\d+)?)", float, 1),
    }
    for path in sorted((pdir / "raw_events").glob("event_*.json")):
        try:
            import json
            event = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        occurred = _event_date(event.get("occurred_at"))
        if occurred and occurred > anchor:
            continue
        text = str(event.get("raw_text") or event.get("raw") or "")
        ref = f"raw_events/{path.name}"
        for name, (pattern, caster, value_group) in dated_patterns.items():
            for match in re.finditer(pattern, text, flags=re.I):
                observed = match.group(1)
                if observed <= anchor:
                    _put_latest(facts, name, caster(match.group(value_group + 1)), observed, ref)
        # Common undated fallback; dated values win because their date is newer/more explicit.
        bp = re.search(r"血压\s*[:：]?\s*(\d{2,3})\s*/\s*(\d{2,3})", text)
        if bp:
            _put_latest(facts, "systolic_bp", float(bp.group(1)), occurred, ref)
            _put_latest(facts, "diastolic_bp", float(bp.group(2)), occurred, ref)
        # 不让 ``BMI：2026-04-09:31.7`` 的年份 2026 被误当成 BMI；
        # 带日期格式已经由上面的 dated_patterns 精确处理。
        bmi = re.search(r"BMI\s*[:：]?\s*(?!20\d{2}-)(\d+(?:\.\d+)?)", text, flags=re.I)
        if bmi:
            _put_latest(facts, "bmi", float(bmi.group(1)), occurred, ref)
        waist = re.search(r"腰围\s*[:：]?\s*(?!20\d{2}-)(\d+(?:\.\d+)?)", text)
        if waist:
            _put_latest(facts, "waist_cm", float(waist.group(1)), occurred, ref)

    # Only consume exact structured lifestyle keys; do not infer questionnaire answers from prose.
    if lifestyle:
        for snapshot in lifestyle.all_effective_values().values():
            if not snapshot:
                continue
            for name in FIELD_LABELS:
                if name in snapshot.fields and snapshot.fields[name] is not None:
                    _put_latest(facts, name, snapshot.fields[name], snapshot.as_of.date().isoformat(),
                                "lifestyle_profile.json", "reported")

    for name, value in (overrides or {}).items():
        if name.startswith("_") or value is None:
            continue
        existing = (facts.get("_meta") or {}).get(name) or {}
        if facts.get(name) is True and value is False and existing.get("source_ref") == "cga_profile.json":
            # 用户表单不能用“否”覆盖已经写入患者画像的明确诊断/肿瘤/息肉史。
            continue
        facts[name] = value
        facts["_meta"][name] = {"observed_at": anchor, "source_ref": "screening_form",
                                "status": "reported"}
    return facts


def prior_reported_overrides(results: Optional[RiskAssessmentSet]) -> dict[str, Any]:
    """Reuse explicit questionnaire answers when an active screening is refreshed."""
    if not results:
        return {}
    values: dict[str, Any] = {}
    for result in sorted(results.assessments, key=lambda r: r.generated_at):
        for row in result.inputs:
            if row.status == "reported" and row.value is not None:
                values[row.name] = row.value
    return values


def risk_context(results: Optional[RiskAssessmentSet | list[RiskAssessmentResult]]) -> str:
    """Compact, safe prompt context. Only completed high risk is an actionable screen."""
    if results is None:
        return "# 结构化风险筛查\n（尚无已保存的筛查结果）"
    rows = results.latest_by_tool() if isinstance(results, RiskAssessmentSet) else results
    if not rows:
        return "# 结构化风险筛查\n（尚无已保存的筛查结果）"
    lines = ["# 结构化风险筛查（筛查结果不是疾病诊断）"]
    for row in rows:
        detail = f"{row.score:g}分" if row.score is not None else row.status
        if row.risk_level:
            detail += f"，{row.risk_level}"
        lines.append(f"- {row.tool_name}｜版本 {row.tool_version}｜截至 {row.as_of}｜{detail}｜{row.recommendation}")
        if row.missing_fields:
            lines.append("  缺失：" + "、".join(FIELD_LABELS.get(x, x) for x in row.missing_fields))
    return "\n".join(lines)


__all__ = [
    "CALCULATORS", "FIELD_LABELS", "TOOL_NAMES", "calculate_cdrs",
    "calculate_china_par", "calculate_gc_rss", "calculate_crc_legacy",
    "run_screenings", "resolve_patient_facts", "prior_reported_overrides", "risk_context",
]
