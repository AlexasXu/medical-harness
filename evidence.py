"""循证元数据标准化、质量评分与证据包构建。

这里的评分用于检索重排和界面解释，不替代正式 GRADE 人工评价。
"""
from __future__ import annotations

import re
from datetime import date
from typing import Iterable


GRADE_LABELS = {
    "high": "高",
    "moderate": "中等",
    "low": "低",
    "very_low": "极低",
    "ungraded": "未分级",
}

# 对适用性影响较大的限定条件；目标人群出现而患者/问题未出现时应显著降权。
SPECIFIC_CONDITIONS = {
    "慢性肾脏病": ("慢性肾脏病", "CKD", "肾功能不全"),
    "透析": ("透析", "血液透析", "腹膜透析"),
    "心力衰竭": ("心力衰竭", "心衰"),
    "心脏移植": ("心脏移植", "移植术后"),
    "妊娠": ("妊娠", "孕妇", "孕期"),
    "肿瘤": ("恶性肿瘤", "癌", "肿瘤"),
    "卒中": ("脑卒中", "卒中", "脑梗死", "脑出血"),
    "肺动脉高压": ("肺动脉高压", "CTEPH"),
    "肝硬化": ("肝硬化",),
    "肺癌": ("肺癌",),
    "慢阻肺": ("慢阻肺", "慢性阻塞性肺疾病", "COPD"),
    "肺炎": ("肺炎",),
    "急性冠脉综合征": ("急性冠脉综合征", "ACS", "ST段抬高", "非ST段抬高"),
    "动脉粥样硬化性心血管疾病": ("动脉粥样硬化性心血管疾病", "ASCVD"),
}


def infer_evidence_type(source: str = "", source_type: str = "") -> str:
    explicit = (source_type or "").lower()
    # 数据源明确标注“解读/评论”时，不能因为标题中出现“指南/共识”就当作原始指南。
    if any(k in explicit for k in ("解读", "评论", "述评")):
        return "evidence_summary"
    text = f"{source_type} {source}".lower()
    if any(k in text for k in ("解读", "评论", "述评")):
        return "evidence_summary"
    if any(k in text for k in ("系统综述", "meta分析", "meta-analysis", "systematic review", "cochrane")):
        return "systematic_review"
    if any(k in text for k in ("指南", "guideline")):
        return "guideline"
    if any(k in text for k in ("共识", "consensus")):
        return "expert_consensus"
    if any(k in text for k in ("随机", "randomized", "randomised", "rct")):
        return "randomized_trial"
    if any(k in text for k in ("队列", "cohort", "病例对照", "case-control")):
        return "observational_study"
    if any(k in text for k in ("解读", "综述", "review")):
        return "evidence_summary"
    return "other"


def normalize_evidence_grade(level: str = "", evidence_type: str = "") -> str:
    """把源数据中的 I/II/III/IV 等级映射为可解释等级。

    源数据并非统一 GRADE 体系，所以保留原始 level，同时只给出保守的标准化等级。
    """
    lv = (level or "").strip().upper().replace(" ", "")
    if re.search(r"(^|[^I])I级", lv) or lv in {"I", "1", "A级", "A"}:
        grade = "high"
    elif "II级" in lv or lv in {"II", "2", "B级", "B"}:
        grade = "moderate"
    elif "III级" in lv or lv in {"III", "3", "C级", "C"}:
        grade = "low"
    elif "IV级" in lv or lv in {"IV", "4", "D级", "D"}:
        grade = "very_low"
    elif evidence_type in {"guideline", "systematic_review"}:
        grade = "moderate"
    else:
        grade = "ungraded"
    # 二次解读/专家共识不因源内“I级”直接提升为高确定性。
    if evidence_type in {"evidence_summary", "expert_consensus", "other"} and grade == "high":
        return "moderate"
    return grade


def evidence_quality_score(grade: str, evidence_type: str) -> float:
    base = {"high": 1.0, "moderate": 0.82, "low": 0.62,
            "very_low": 0.42, "ungraded": 0.52}.get(grade, 0.52)
    type_adjust = {
        "systematic_review": 0.06,
        "guideline": 0.05,
        "randomized_trial": 0.04,
        "expert_consensus": 0.0,
        "observational_study": -0.03,
        "evidence_summary": -0.05,
        "other": -0.08,
    }.get(evidence_type, -0.08)
    score = min(1.0, max(0.2, base + type_adjust))
    # 二次解读和专家共识即使带较高的源内等级，也保守限制质量先验上限。
    if evidence_type == "evidence_summary":
        score = min(score, 0.74)
    elif evidence_type == "expert_consensus":
        score = min(score, 0.84)
    elif evidence_type == "other":
        score = min(score, 0.65)
    return round(score, 3)


def recency_score(year: str = "", current_year: int | None = None) -> float:
    current_year = current_year or date.today().year
    m = re.search(r"(?:19|20)\d{2}", str(year or ""))
    if not m:
        return 0.6
    age = max(0, current_year - int(m.group()))
    if age <= 2:
        return 1.0
    if age <= 5:
        return 0.9
    if age <= 10:
        return 0.75
    return 0.55


def _bigrams(text: str) -> set[str]:
    clean = re.sub(r"[\s，。；、/（）()]+", "", (text or "").lower())
    return {clean[i:i + 2] for i in range(max(0, len(clean) - 1))}


def applicability_score(population: str, disease_tags: str,
                        patient_terms: Iterable[str], query_terms: Iterable[str]) -> tuple[float, str]:
    target = f"{population} {disease_tags}".strip()
    if not target:
        return 0.62, "适用人群未标注"
    target_bi = _bigrams(target)
    terms = [t for t in [*patient_terms, *query_terms] if t]
    patient_context = " ".join(terms).lower()
    unmatched_constraints = []
    target_lower = target.lower()
    # 糖尿病分型属于互斥适用条件，不能依靠共有词“糖尿病”判为匹配。
    if any(x in target_lower for x in ("1型糖尿病", "t1dm")) and not any(
            x in patient_context for x in ("1型糖尿病", "t1dm")):
        unmatched_constraints.append("1型糖尿病")
    if any(x in target_lower for x in ("2型糖尿病", "t2dm")) and not any(
            x in patient_context for x in ("2型糖尿病", "t2dm")):
        unmatched_constraints.append("2型糖尿病")
    for label, aliases in SPECIFIC_CONDITIONS.items():
        if any(a.lower() in target.lower() for a in aliases) and not any(
                a.lower() in patient_context for a in aliases):
            unmatched_constraints.append(label)
    if unmatched_constraints:
        return 0.2, "人群条件不匹配：缺少" + "、".join(unmatched_constraints[:3])
    matched = []
    for t in terms:
        tb = _bigrams(t)
        overlap = len(tb & target_bi)
        threshold = max(2, int(len(tb) * 0.35 + 0.999)) if tb else 99
        if t.lower() in target.lower() or overlap >= threshold:
            matched.append(t)
    generic = any(k in target for k in ("所有", "一般人群", "成人", "老年", "患者"))
    if matched:
        return min(1.0, 0.72 + 0.06 * len(matched)), "匹配：" + "、".join(matched[:4])
    if generic:
        return 0.68, "广泛适用，个体适用性待审核"
    return 0.42, "未发现与当前患者的直接人群匹配"


def enrich_evidence_meta(meta: dict) -> dict:
    """兼容旧索引：缺少新字段时在查询期动态推导。"""
    out = dict(meta)
    etype = out.get("evidence_type") or infer_evidence_type(
        out.get("source", ""), out.get("source_type", ""))
    grade = out.get("evidence_grade") or normalize_evidence_grade(out.get("level", ""), etype)
    out["evidence_type"] = etype
    out["evidence_grade"] = grade
    out["evidence_quality"] = float(out.get("evidence_quality") or evidence_quality_score(grade, etype))
    out["recency_score"] = float(out.get("recency_score") or recency_score(out.get("year", "")))
    out.setdefault("source_type", "")
    out.setdefault("disease_tags", "")
    out.setdefault("recommendation_strength", "unspecified")
    return out


def evidence_grade_label(grade: str) -> str:
    return GRADE_LABELS.get(grade, "未分级")


def build_evidence_pack(results: list, max_items: int = 10) -> tuple[str, list[dict]]:
    """把检索结果整理为生成模型可消费、前端可展示的证据包。"""
    if not results:
        return "# 循证证据包\n（本次未检索到可用医学证据；不得编造指南、数值或文献。）", []
    lines = [
        "# 循证证据包（仅以下证据可被引用）",
        "说明：证据等级为系统基于源数据等级/文献类型的标准化结果，不等同于正式人工 GRADE。",
    ]
    refs: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for r in sorted(results, key=lambda x: (-getattr(x, "evidence_quality", 0.0),
                                             -getattr(x, "score", 0.0))):
        if len(refs) >= max_items:
            break
        key = (r.doc_ref or r.source, r.title)
        if key in seen:
            continue
        seen.add(key)
        citation_id = f"E{len(refs) + 1}"
        r.citation_id = citation_id
        ref = {
            "citation_id": citation_id,
            "source": r.doc_ref or r.source,
            "title": r.title,
            "evidence_type": r.evidence_type,
            "evidence_level": r.evidence_level,
            "evidence_grade": r.evidence_grade,
            "evidence_quality": r.evidence_quality,
            "publication_year": r.publication_year,
            "population": r.population,
            "applicability": r.applicability,
            "excerpt": r.content,
            "score": r.score,
        }
        refs.append(ref)
        lines.append(
            f"[{citation_id}] {r.title}\n"
            f"来源：{ref['source']}｜类型：{r.evidence_type}｜原始等级：{r.evidence_level or '未标注'}｜"
            f"标准化证据：{evidence_grade_label(r.evidence_grade)}｜年份：{r.publication_year or '未标注'}\n"
            f"适用人群：{r.population or '未标注'}｜患者适用性：{r.applicability}\n"
            f"证据原文：{r.content}"
        )
    lines.append(
        "引用规则：凡使用上述证据中的目标值、频率、剂量、疫苗、检查周期或医学结论，"
        "必须在对应句末标注 [E#]；不得引用不存在的编号。证据不一致或适用性不足时必须说明。"
    )
    return "\n\n".join(lines), refs
