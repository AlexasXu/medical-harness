"""统一搜索接口：search(keywords: list[str], domain) -> list[SearchResult]

domain 仅两个枚举值：
- "user"      用户信息搜索：患者自己的既往记录（评估/随访/就诊/体征）+ CGA 画像问题
- "knowledge" 医学知识搜索：procedural 模板（关键词）+ 指南知识库（faiss chunk 索引）

生活画像不走本接口（设计文档 §6.1：决策必需的核心状态每轮直接注入 prompt），
但 episodic 里 lifestyle_signal 事件可被 user 域自然检索召回。

搜索参数与结果结构独立于底层实现（faiss 向量 / 关键词打分 / 画像匹配），
生产版换 pgvector 或接外部知识库时只改本模块内部。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np

from memory_store import GuidelineStore  # noqa: E402
from evidence import (applicability_score, enrich_evidence_meta,
                      evidence_grade_label)  # noqa: E402

# 搜索域枚举
SEARCH_DOMAINS = ("user", "knowledge")
SEARCH_TOOL_NAME = "search_health_context"
SEARCH_TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": SEARCH_TOOL_NAME,
        "description": (
            "搜索当前居民的历史健康记录或医学循证知识。患者原始时间线、指标、"
            "随访、检查和用药史使用user；疾病知识、护理、营养、运动、用药安全"
            "和指南依据使用knowledge。CGA画像、生活画像和当前已确认方案已在上下文中，"
            "若足以回答则不要调用。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                    "maxItems": 5,
                    "description": "2-5个简短、具体的中文检索词，包含指标/疾病/时间或意图。",
                },
                "domain": {
                    "type": "string",
                    "enum": ["user", "knowledge"],
                    "description": "user搜索居民记录，knowledge搜索医学知识。",
                },
                "start_date": {
                    "type": "string",
                    "description": "仅用于 user。起始日期 YYYY-MM-DD，包含当日。",
                },
                "end_date": {
                    "type": "string",
                    "description": "仅用于 user。结束日期 YYYY-MM-DD，包含当日。",
                },
            },
            "required": ["keywords", "domain"],
            "additionalProperties": False,
        },
    },
}


def validate_search_dates(domain: str, start_date: str | None, end_date: str | None) -> None:
    if (start_date is not None or end_date is not None) and domain != "user":
        raise ValueError("只有居民记录查询支持日期区间")
    for label, value in (("start_date", start_date), ("end_date", end_date)):
        if value is not None:
            try:
                if not isinstance(value, str) or date.fromisoformat(value).isoformat() != value:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{label}必须是有效的YYYY-MM-DD日期") from None
    if start_date and end_date and start_date > end_date:
        raise ValueError("start_date不能晚于end_date")


def validate_search_arguments(arguments: str | dict) -> dict:
    """Validate untrusted model-produced tool arguments against a small allowlist."""
    if isinstance(arguments, str):
        try:
            data = json.loads(arguments)
        except json.JSONDecodeError as exc:
            raise ValueError(f"工具参数不是合法JSON：{exc.msg}") from exc
    elif isinstance(arguments, dict):
        data = arguments
    else:
        raise ValueError("工具参数必须是JSON对象")
    domain = data.get("domain")
    if domain not in SEARCH_DOMAINS:
        raise ValueError(f"domain必须是{SEARCH_DOMAINS}之一")
    raw_keywords = data.get("keywords")
    if not isinstance(raw_keywords, list):
        raise ValueError("keywords必须是字符串数组")
    keywords = []
    for value in raw_keywords[:5]:
        if not isinstance(value, str):
            continue
        keyword = re.sub(r"\s+", " ", value).strip()[:40]
        if keyword and keyword not in keywords:
            keywords.append(keyword)
    if not keywords:
        raise ValueError("keywords不能为空")
    dates = {key: data[key] for key in ("start_date", "end_date") if data.get(key) is not None}
    validate_search_dates(domain, dates.get("start_date"), dates.get("end_date"))
    return {"keywords": keywords, "domain": domain, **dates}


@dataclass
class SearchResult:
    domain: str          # user | knowledge
    kind: str            # episodic | profile | knowledge
    title: str           # 展示标题
    content: str         # 展示内容
    source: str          # 来源标识（事件文件 / CGA 问题 id / 知识库文档名）
    confidence: float    # 0-1
    score: float         # 匹配分（仅展示用）
    occurred_at: str = ""
    doc_ref: str = ""    # 知识库文献名（cateGrade 来源 PDF），仅 knowledge 域使用
    citation_id: str = ""
    evidence_type: str = ""
    evidence_level: str = ""       # 原始来源等级
    evidence_grade: str = "ungraded"
    evidence_quality: float = 0.0
    publication_year: str = ""
    population: str = ""
    applicability: str = ""
    semantic_score: float = 0.0
    lexical_score: float = 0.0
    recency_score: float = 0.0


def _kw_score(keyword: str, text: str) -> int:
    """关键词匹配分：完整命中 2，中文 2-gram 命中 1（口语化查询兜底）。"""
    if not keyword:
        return 0
    if keyword in text:
        return 2
    if len(keyword) >= 3:
        grams = {keyword[i:i + 2] for i in range(len(keyword) - 1)}
        if any(g in text for g in grams):
            return 1
    return 0


class SearchEngine:
    """动态搜索引擎：每次按用户问题给出的 keywords + domain 执行，不做静态预抽取。"""

    def __init__(self, store, profile, embedder,
                 data_dir: str = "patient_data/demo-resident",
                 knowledge_dirs: Optional[list[str]] = None,
                 top_k: int = 5, search_n: int = 50):
        self.store = store
        self.profile = profile
        self.embedder = embedder
        self.data_dir = Path(data_dir)
        self.top_k = top_k
        self.search_n = search_n
        self.procedural_docs: list[dict] = []   # 模板（关键词设计，不建向量索引）
        self.md_docs: list[dict] = []           # 指南文档原文（无索引时的兜底路径）
        self._md_vecs: Optional[np.ndarray] = None
        self.guideline_store: Optional[GuidelineStore] = None
        self._load_knowledge(data_dir, knowledge_dirs or [])

    def _patient_terms(self) -> list[str]:
        terms = []
        for p in self.profile.latest_problems():
            terms += [p.name, p.name.split("（")[0], *list(p.keywords or [])]
        if getattr(self.profile, "age", None) and self.profile.age >= 60:
            terms += ["老年", "老年人"]
        return list(dict.fromkeys(t for t in terms if t))

    # ---------- 事件内容：summary 为主，截断时补 raw_text 原文段 ----------
    def _content_with_raw(self, m: dict) -> str:
        """事件检索内容 = summary；summary 被截断（…结尾，如长序列体征）时补 raw_text 段。

        数据层不动（episodic 摘要限长是设计），检索层兜底把原文带进上下文——
        否则模型看到「血压：2026-07-…」会误判数据缺失，反复搜索同一事件。
        """
        content = (m.get("summary") or "").strip()
        # 截断信号：带「…」标记（评估类 detail[:120]）或长度撞摘要上限 200（体征类硬截断）
        if content.endswith("…") or len(content) >= 200:
            tail = self._raw_tail(m.get("source_ref") or "")
            if tail:
                joiner = "；" if content.endswith("…") else "\n"
                content = (content[:-1] if content.endswith("…") else content) \
                    + f"{joiner}[原文补充] {tail}"
        return content

    def _raw_tail(self, source_ref: str, limit: int = 400) -> str:
        """从 raw_events 文件加载 raw_text 补充段；文件缺失/解析失败返回空串。"""
        try:
            p = self.data_dir / source_ref
            if not p.exists():
                return ""
            data = json.loads(p.read_text(encoding="utf-8"))
            raw = (data.get("raw_text") or "").strip()
            return raw[:limit]
        except Exception:
            return ""

    # ---------- 知识库装载：procedural 模板 + 指南知识库 ----------
    def _load_knowledge(self, data_dir: str, extra_dirs: list[str]) -> None:
        dirs = [Path(data_dir) / "knowledge_base", *[Path(x) for x in extra_dirs]]
        # ① procedural 模板（json：title + keywords + steps）
        #    注意过滤非 dict 项：知识库目录里还有 guideline_id_map.json（字符串列表），不是模板
        pfile = Path(data_dir) / "procedural_memory.json"
        for p in ([pfile] if pfile.exists() else []):
            self.procedural_docs += [t for t in _load_json_list(p) if isinstance(t, dict)]
        for d in dirs:
            if d.exists():
                for p in sorted(d.glob("*.json")):
                    if p.suffix == ".json" and p.name.startswith("guideline_"):
                        continue  # 索引产物（id_map/向量），非模板
                    self.procedural_docs += [t for t in _load_json_list(p) if isinstance(t, dict)]
        # ② 指南文档原文（.md）—— 兜底路径用
        seen = set()
        for d in dirs:
            if d.exists():
                for p in sorted(d.glob("*.md")):
                    if p in seen:
                        continue
                    seen.add(p)
                    text = p.read_text()
                    m = re.match(r"^#\s*(.+)$", text, re.M)
                    title = m.group(1).strip() if m else p.stem
                    body = re.sub(r"^#\s*.*$", "", text, flags=re.M).strip()
                    self.md_docs.append(dict(title=title, content=body, source=str(p)))
        # ③ 指南 chunk 索引（build_knowledge_base.py 产出）；缺失时走 ② 兜底
        index_dir = next((d for d in dirs if d.exists()), None)
        if index_dir is not None:
            self.guideline_store = GuidelineStore(self.embedder.dim, str(index_dir))
            if not self.guideline_store.ready:
                self.guideline_store = None
        if self.guideline_store is None:
            print("[search] 未发现 guideline 索引，走整篇文档关键词+embedding 兜底"
                  "（建议先运行 build_knowledge_base.py）")
        print(f"[search] 知识库加载 {len(self.procedural_docs)} 个模板 + "
              f"{'faiss 索引' if self.guideline_store else f'{len(self.md_docs)} 篇 md 兜底'}")

    # ---------- 主入口 ----------
    def search(self, keywords: list[str], domain: str, *, start_date: str | None = None,
               end_date: str | None = None) -> list[SearchResult]:
        if domain not in SEARCH_DOMAINS:
            raise ValueError(f"search_domain 必须是 {SEARCH_DOMAINS} 之一，收到：{domain!r}")
        validate_search_dates(domain, start_date, end_date)
        kws = [k.strip() for k in (keywords or []) if k and k.strip()]
        if not kws:
            return []
        if domain == "user":
            return self._search_user(kws, start_date, end_date)
        return self._search_knowledge(kws)

    # ---------- 用户信息搜索：episodic 向量检索 + CGA 画像问题匹配 ----------
    def _search_user(self, kws: list[str], start_date: str | None, end_date: str | None) -> list[SearchResult]:
        out: list[SearchResult] = []
        query = " ".join(kws)
        # ① episodic：faiss 向量检索（动态 keywords，不依赖静态链接）
        #    排除 chat（会话原文）/ plan_review_feedback（审查轮次）/ plan（方案）
        #    ——当前生效计划经 plan_context 常驻 system prompt（hard guardrail 出口），
        #    向量召回历史 plan 条目是冗余且带噪音（多条 confirmed 相似条目），统一排除
        vec = self.embedder.embed([query])[0]
        for sim, m in self.store.retrieve(vec, top_k=self.top_k, search_n=self.search_n,
                                          since=start_date, until=end_date,
                                          exclude_types=["chat", "plan_review_feedback", "plan"],
                                          with_scores=True):
            if sim <= 0:  # 余弦≤0 = 与查询无关（正交/反向），不进 prompt
                continue
            out.append(SearchResult(
                domain="user", kind="episodic",
                title=f"[{m['occurred_at'][:10]}] {m['category']}",
                content=self._content_with_raw(m), source=m["source_ref"],
                confidence=m["confidence"], score=round(float(sim), 3),
                occurred_at=m["occurred_at"]))
        if start_date or end_date:
            return out
        # ② CGA 画像：按关键词打分配对（不依赖预抽取的问题关键词链路）
        scored = []
        for p in self.profile.latest_problems():
            terms = [k for k in (p.keywords or []) if k] + [p.name, p.name.split("（")[0]]
            s = sum(_kw_score(k, query) for k in terms)
            if s > 0:
                scored.append((s, p))
        scored.sort(key=lambda x: -x[0])
        for s, p in scored[:3]:
            out.append(SearchResult(
                domain="user", kind="profile",
                title=f"[CGA:{p.category}] {p.name}",
                content=f"{p.control_status}｜重点：{p.key_focus}",
                source=p.problem_id, confidence=p.confidence, score=s))
        return out

    # ---------- 知识搜索：模板关键词 + 指南 chunk（向量 + 关键词混合打分） ----------
    def _search_knowledge(self, kws: list[str]) -> list[SearchResult]:
        query = " ".join(kws)
        out: list[SearchResult] = []

        # ① procedural 模板：本身就是关键词设计，直接匹配
        scored_t = []
        for d in self.procedural_docs:
            text = f"{d.get('title', '')} {d.get('content', '')} {' '.join(d.get('keywords', []))}"
            s = sum(_kw_score(k, text) for k in kws)
            if s > 0:
                scored_t.append((s, d))
        scored_t.sort(key=lambda x: -x[0])
        for s, d in scored_t[:self.top_k]:
            content = d.get("content", "")
            out.append(SearchResult(
                domain="knowledge", kind="knowledge", title=d.get("title", ""),
                content=content[:400] + ("…" if len(content) > 400 else ""),
                source=d.get("template_id", "procedural"), confidence=0.7, score=float(s)))

        # ② 指南 chunk 索引：宽候选（faiss 余弦）→ 关键词 2-gram 加成 → 按文档去重
        if self.guideline_store is not None:
            # 向量服务不可达时，退化为对全部元数据做关键词检索，仍可返回真实文献，
            # 不因基础设施故障把循证链路整体降级为空。
            semantic_by_id: dict[str, float] = {}
            try:
                vec = self.embedder.embed([query])[0]
                for sim, m in self.guideline_store.retrieve(
                        vec, top_k=self.search_n, search_n=self.search_n):
                    semantic_by_id[m["chunk_id"]] = float(sim)
            except Exception as e:
                print(f"[search] 向量查询失败，改用知识元数据词法检索：{e}")
            best_by_doc: dict[str, tuple[float, dict]] = {}
            patient_terms = self._patient_terms()
            for raw_meta in self.guideline_store.metas:
                m = enrich_evidence_meta(raw_meta)
                text = (f"{m.get('source_name', '')} {m.get('section_title', '')} "
                        f"{m.get('applicable_population', '')} {m.get('disease_tags', '')} "
                        f"{m.get('text', '')}")
                kw_raw = sum(_kw_score(k, text) for k in kws)
                sim = semantic_by_id.get(m["chunk_id"], 0.0)
                if kw_raw <= 0 and m["chunk_id"] not in semantic_by_id:
                    continue
                lexical = min(1.0, kw_raw / max(2.0, 2.0 * len(kws)))
                app_score, app_text = applicability_score(
                    m.get("applicable_population", ""),
                    " ".join(filter(None, [m.get("disease_tags", ""),
                                             m.get("source_name", ""),
                                             m.get("source", "")])),
                    patient_terms, kws)
                # 限定疾病/人群缺失是硬约束，不能被较高语义相似度绕过。
                if app_score <= 0.2:
                    continue
                # 可解释的混合排序：相关性仍占主导，质量/时效/适用性参与重排。
                total = (0.52 * max(0.0, sim) + 0.32 * lexical
                         + 0.08 * m["evidence_quality"]
                         + 0.04 * m["recency_score"] + 0.04 * app_score)
                m["_semantic_score"] = max(0.0, sim)
                m["_lexical_score"] = lexical
                m["_applicability"] = app_text
                key = m["source_name"]
                if key not in best_by_doc or total > best_by_doc[key][0]:
                    best_by_doc[key] = (total, m)
            for key, (total, m) in sorted(best_by_doc.items(),
                                          key=lambda x: -x[1][0])[:self.top_k]:
                content = m["text"]
                out.append(SearchResult(
                    domain="knowledge", kind="knowledge",
                    title=f"{m['source_name']}｜{m['section_title']}",
                    content=content[:400] + ("…" if len(content) > 400 else ""),
                    source=m["source_name"], confidence=0.7,
                    score=round(float(total), 3),
                    doc_ref=m.get("source") or "",
                    evidence_type=m["evidence_type"],
                    evidence_level=m.get("level", ""),
                    evidence_grade=m["evidence_grade"],
                    evidence_quality=m["evidence_quality"],
                    publication_year=m.get("year", ""),
                    population=m.get("applicable_population", ""),
                    applicability=m["_applicability"],
                    semantic_score=round(m["_semantic_score"], 3),
                    lexical_score=round(m["_lexical_score"], 3),
                    recency_score=m["recency_score"]))
            return out

        # ③ 兜底（无索引）：整篇 md 文档关键词 + 惰性 embedding 混合
        if self.md_docs:
            if self._md_vecs is None:
                self._md_vecs = self.embedder.embed(
                    [f"{d['title']} {d['content'][:300]}" for d in self.md_docs])
            scored = []
            for i, d in enumerate(self.md_docs):
                text = f"{d['title']} {d['content']}"
                kw_s = sum(_kw_score(k, text) for k in kws)
                sim = float(self._md_vecs[i] @ self.embedder.embed([query])[0])
                total = kw_s + sim
                if total > 0:
                    scored.append((total, d))
            scored.sort(key=lambda x: -x[0])
            for total, d in scored[:self.top_k]:
                content = d["content"]
                out.append(SearchResult(
                    domain="knowledge", kind="knowledge", title=d["title"],
                    content=content[:400] + ("…" if len(content) > 400 else ""),
                    source=d["source"], confidence=0.7, score=round(float(total), 3)))
        return out


def _load_json_list(p: Path) -> list[dict]:
    data = json.loads(p.read_text())
    return data if isinstance(data, list) else []
