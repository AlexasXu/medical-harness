"""记忆存储层：
- EpisodicMemoryStore: metadata 存 JSONL + embedding 交给 faiss 本地索引（IndexFlatIP，余弦）
- CGAProfileStore:     整份 JSON 覆盖写（demo 数据量小，不需要增量文件）
- ProceduralMemory:    方案模板库，关键词匹配即可（demo 不需要向量检索）

升级路径：EpisodicMemoryStore.add()/retrieve() 接口签名保持不变，
生产版内部换成 Postgres + pgvector（faiss 的「宽候选 + 结构化过滤」正好对应
pgvector 的「向量索引 + WHERE」思路），检索逻辑几乎不用改。
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

from schemas import (EvidenceReference, LifestyleProfile, PatientCGAProfile,
                     PlanVersion, PlanVersionSet, RiskAssessmentResult,
                     RiskAssessmentSet)


class EpisodicMemoryStore:
    """情景记忆：jsonl(metadata) + faiss(向量) + id_map(内部id -> entry_id)。"""

    def __init__(self, dim: int, dir_path: str = "patient_data/demo-resident"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "episodic_memory.jsonl"
        self.index_path = self.dir / "episodic_index.faiss"
        self.idmap_path = self.dir / "episodic_id_map.json"
        self.vec_path = self.dir / "episodic_vectors.npy"  # 仅 numpy 兜底模式使用
        self.dim = dim
        self.use_faiss = faiss is not None

        dim_mismatch = False
        if self.use_faiss and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            dim_mismatch = self.index.d != dim  # 索引是别的 embedder 维度建的（如 compatible 1024 vs hash）
            if dim_mismatch:
                print(f"[memory] 索引维度 {self.index.d} ≠ {dim}（embedder 更换过），按空索引重建")
                self.index = faiss.IndexFlatIP(dim)
        elif self.use_faiss:
            self.index = faiss.IndexFlatIP(dim)
        else:
            print("[memory] 未安装 faiss，降级为 numpy 暴力余弦检索（生产版请换 pgvector）")
            self.index = None

        # 用「原始索引的维度」判断，而不是替换后的新索引（否则恒为 True）
        # 不匹配 → 检索空、写入拒绝（防 hash 512 维向量覆盖 compatible 正式索引）
        self.dim_ok = (not self.use_faiss) or not dim_mismatch
        self.id_map: list[str] = (
            json.loads(self.idmap_path.read_text()) if (self.idmap_path.exists() and self.dim_ok) else [])
        self.metas: list[dict] = (
            [json.loads(l) for l in self.meta_path.read_text().splitlines()]
            if (self.meta_path.exists() and self.dim_ok) else [])

        if not self.use_faiss:
            self._vecs = (np.load(self.vec_path) if (self.vec_path.exists() and self.dim_ok) else
                          np.zeros((0, self.dim), dtype="float32"))

    # ---------- 写入 ----------
    def add(self, entry: dict, embedding: list[float]) -> None:
        """metadata 追加进 jsonl、向量插入 faiss 索引，并重新落盘 index + id_map。"""
        self.add_many([entry], [embedding])

    def add_many(self, entries: list[dict], embeddings) -> None:
        """一次持久化整批索引，避免历史回填时逐条重写索引。"""
        if not entries:
            return
        if not self.dim_ok:
            # 索引是别的 embedder 维度建的：写进去会覆盖正式索引，拒绝（demo 语义：只读）
            print("[memory] 警告：索引维度与当前 embedder 不匹配（embedder 更换过），"
                  "拒绝写入，防止污染既有索引")
            return
        vec = np.array(embeddings, dtype="float32")
        if vec.shape != (len(entries), self.dim):
            raise ValueError("记忆条目数量或向量维度不匹配")
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)  # 归一化，配 IndexFlatIP=余弦
        if self.use_faiss:
            self.index.add(vec)
            faiss.write_index(self.index, str(self.index_path))
        else:
            self._vecs = np.vstack([self._vecs, vec]) if len(self._vecs) else vec
            np.save(self.vec_path, self._vecs)

        self.id_map.extend(entry["entry_id"] for entry in entries)
        self.metas.extend(entries)
        self.idmap_path.write_text(json.dumps(self.id_map, ensure_ascii=False))
        with self.meta_path.open("a", encoding="utf-8") as f:
            for entry in entries:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    # ---------- 检索：先 faiss 搜宽候选，再做结构化过滤 + 精确重排 ----------
    def retrieve(self, query_embedding, problem_id: Optional[str] = None,
                 since: Optional[str] = None, top_k: int = 5, search_n: int = 50,
                 exclude_types: Optional[list[str]] = None,
                 with_scores: bool = False, *, until: Optional[str] = None):
        if len(self.id_map) == 0:
            return []
        q = np.asarray([query_embedding], dtype="float32")
        q /= max(float(np.linalg.norm(q)), 1e-12)
        # 先按时间排除候选，再取 top_k，避免近年的相似记录挤掉指定年份的证据。
        n = len(self.id_map) if since or until else min(search_n, len(self.id_map))

        if self.use_faiss:
            sims, idxs = self.index.search(q, n)
        else:
            scores = self._vecs @ q.T
            order = np.argsort(-scores[:, 0])[:n]
            sims, idxs = np.asarray([[float(scores[i, 0]) for i in order]]), np.asarray([[int(i) for i in order]])

        cands = []
        for sim, idx in zip(sims[0], idxs[0]):
            if idx == -1 or idx >= len(self.metas):
                continue
            meta = self.metas[idx]
            if problem_id and problem_id not in meta.get("linked_problem_ids", []):
                continue
            occurred_at = meta.get("occurred_at", "")
            if since and occurred_at < since:
                continue
            if until and (not occurred_at or occurred_at[:10] > until):
                continue
            if exclude_types and meta.get("event_type") in exclude_types:
                continue
            cands.append((float(sim), meta))
        cands.sort(key=lambda x: -x[0])
        if with_scores:
            return cands[:top_k]  # [(sim, meta)]，供 SearchEngine 展示真实相似度/过滤
        return [m for _, m in cands[:top_k]]

    def all_entries(self) -> list[dict]:
        return list(self.metas)

    @property
    def count(self) -> int:
        return len(self.id_map)


class CGAProfileStore:
    """CGA 画像：整份 JSON 覆盖写（demo 数据量小，不需要增量文件）。"""

    def __init__(self, dir_path: str = "patient_data/demo-resident"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "cga_profile.json"

    def load(self) -> Optional[PatientCGAProfile]:
        if self.path.exists():
            return PatientCGAProfile.model_validate_json(self.path.read_text())
        return None

    def save(self, profile: PatientCGAProfile) -> None:
        self.path.write_text(profile.model_dump_json(indent=2, ensure_ascii=False))


class LifestyleProfileStore:
    """生活画像：整份 JSON 覆盖写（与 CGAProfileStore 同构）。"""

    def __init__(self, dir_path: str = "patient_data/demo-resident"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "lifestyle_profile.json"

    def load(self) -> Optional[LifestyleProfile]:
        if self.path.exists():
            return LifestyleProfile.model_validate_json(self.path.read_text())
        return None

    def save(self, profile: LifestyleProfile) -> None:
        self.path.write_text(profile.model_dump_json(indent=2, ensure_ascii=False))


class RiskAssessmentStore:
    """版本化风险筛查结果；分值输入和规则轨迹整份持久化，便于审计。"""

    def __init__(self, dir_path: str = "patient_data/demo-resident"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "risk_assessments.json"

    def load(self) -> Optional[RiskAssessmentSet]:
        if self.path.exists():
            return RiskAssessmentSet.model_validate_json(self.path.read_text())
        return None

    def save(self, results: RiskAssessmentSet) -> None:
        self.path.write_text(results.model_dump_json(indent=2, ensure_ascii=False))

    def append(self, rows: list[RiskAssessmentResult]) -> RiskAssessmentSet:
        results = self.load() or RiskAssessmentSet(patient_id=self.dir.name)
        # 同一个 assessment_id 幂等覆盖；不同 as_of 保留历史。
        incoming = {row.assessment_id: row for row in rows}
        results.assessments = [r for r in results.assessments
                               if r.assessment_id not in incoming]
        results.assessments.extend(rows)
        results.updated_at = datetime.now()
        self.save(results)
        return results


class PlanVersionStore:
    """管理方案版本库：plan_versions.json 整份覆盖写。

    ★ 硬 Guardrail 核心：只有 current_confirmed() 是「当前生效计划」的唯一出口——
    draft / superseded 在数据层就被过滤掉，prompt 注入只允许走这一个方法。
    """

    def __init__(self, dir_path: str = "patient_data/demo-resident"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / "plan_versions.json"

    def load(self) -> Optional[PlanVersionSet]:
        if self.path.exists():
            return PlanVersionSet.model_validate_json(self.path.read_text())
        return None

    def save(self, pvs: PlanVersionSet) -> None:
        self.path.write_text(pvs.model_dump_json(indent=2, ensure_ascii=False))

    def latest_draft(self) -> Optional[PlanVersion]:
        """最新一版未确认草稿；无则 None。查询语义在 PlanVersionSet（唯一实现点）。"""
        pvs = self.load()
        return pvs.latest_draft() if pvs else None

    def current_confirmed(self) -> Optional[PlanVersion]:
        """★ 当前生效计划 —— 唯一硬卡出口（委托 PlanVersionSet.current_confirmed）。"""
        pvs = self.load()
        return pvs.current_confirmed() if pvs else None

    def add_version(self, plan_id: str, title: str, content: str,
                    trigger_event_id: str, feedback: str = "",
                    source_refs: Optional[list[str]] = None,
                    evidence_refs: Optional[list[dict]] = None) -> PlanVersion:
        """同一 plan_id 内版本号 +1（新 plan_id 从 1 起），status='draft'，保存后返回。"""
        pvs = self.load() or PlanVersionSet(patient_id=self.dir.name)
        max_ver = max((v.version for v in pvs.versions if v.plan_id == plan_id), default=0)
        version = PlanVersion(
            plan_id=plan_id, version=max_ver + 1, status="draft",
            title=title, content=content, trigger_event_id=trigger_event_id,
            feedback=feedback, generated_at=datetime.now(),
            source_refs=list(source_refs or []),
            evidence_refs=[EvidenceReference.model_validate(r) for r in (evidence_refs or [])],
        )
        pvs.versions.append(version)
        pvs.updated_at = datetime.now()
        self.save(pvs)
        return version

    def confirm_latest_draft(self) -> Optional[PlanVersion]:
        """① 最新草稿 → confirmed；② 其它 confirmed 全部转 superseded；③ 整体保存。
        无草稿返回 None（幂等：重复 confirm 安全）。"""
        pvs = self.load()
        if pvs is None:
            return None
        # 注意：必须在 pvs 内部找草稿引用（latest_draft() 会重新 load 文件，
        # 返回的对象不在 pvs.versions 里，改了也落不回本次 save）
        drafts = [v for v in pvs.versions if v.status == "draft"]
        if not drafts:
            return None
        draft = max(drafts, key=lambda v: v.generated_at)
        now = datetime.now()
        # 确认 = 本轮定稿：淘汰旧 confirmed（跨轮次）+ 本轮被放弃的其它草稿，
        # 只剩 draft 一个 confirmed（此时 draft 还是 draft，不会被误伤）
        for v in pvs.versions:
            if v is draft:
                continue
            if v.status == "confirmed" or (v.status == "draft" and v.plan_id == draft.plan_id):
                v.status = "superseded"
                v.superseded_at = now
                v.superseded_by = f"{draft.plan_id}-v{draft.version}"
        draft.status = "confirmed"
        draft.confirmed_at = now
        pvs.updated_at = now
        self.save(pvs)
        return draft

    def _versions(self) -> list[PlanVersion]:
        pvs = self.load()
        return pvs.versions if pvs else []


class ProceduralMemory:
    """方案库/模板：demo 一个小 JSON + 关键词匹配，不做向量检索。"""

    def __init__(self, dir_path: str = "patient_data/demo-resident"):
        self.path = Path(dir_path) / "procedural_memory.json"
        self.templates = json.loads(self.path.read_text()) if self.path.exists() else []

    def match(self, text: str) -> list[dict]:
        scored = []
        for t in self.templates:
            kw = [k for k in t.get("keywords", []) if k and k in text]
            if kw:
                scored.append((len(kw), t))
        scored.sort(key=lambda x: -x[0])
        return [t for _, t in scored]


class GuidelineStore:
    """医学指南知识库：chunk 级 faiss 索引（与 EpisodicMemoryStore 同构，双后端）。

    患者无关、只读，只会被 build_knowledge_base.py 离线重建；
    检索接口与 EpisodicMemoryStore 对齐（宽候选 → 结构化过滤 → 精确重排），
    生产版可共用同一套 pgvector 升级路径。
    """

    def __init__(self, dim: int, dir_path: str = "knowledge_base"):
        self.dir = Path(dir_path)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "guideline_meta.jsonl"
        self.index_path = self.dir / "guideline_index.faiss"
        self.idmap_path = self.dir / "guideline_id_map.json"
        self.vec_path = self.dir / "guideline_vectors.npy"  # 仅 numpy 兜底模式使用
        self.dim = dim
        self.use_faiss = faiss is not None

        dim_mismatch = False
        if self.use_faiss and self.index_path.exists():
            self.index = faiss.read_index(str(self.index_path))
            dim_mismatch = self.index.d != dim  # 索引是别的 embedder 维度建的：按无索引处理（走整篇文档兜底）
            if dim_mismatch:
                print(f"[guideline] 索引维度 {self.index.d} ≠ {dim}（embedder 更换过），按无索引处理")
                self.index = faiss.IndexFlatIP(dim)
        elif self.use_faiss:
            self.index = faiss.IndexFlatIP(dim)
        else:
            print("[guideline] 未安装 faiss，降级为 numpy 暴力余弦检索")
            self.index = None

        # 元数据与向量维度无关：即使索引维度不匹配，也必须加载元数据，
        # 供 SearchEngine 做本地词法循证检索；只禁用旧向量的语义分数。
        self.dim_ok = (not self.use_faiss) or not dim_mismatch
        self.id_map: list[str] = (
            json.loads(self.idmap_path.read_text())
            if (self.idmap_path.exists() and self.dim_ok) else [])
        self.metas: list[dict] = (
            [json.loads(l) for l in self.meta_path.read_text().splitlines()]
            if self.meta_path.exists() else [])

        if not self.use_faiss:
            self._vecs = (np.load(self.vec_path) if self.vec_path.exists() else
                          np.zeros((0, self.dim), dtype="float32"))

    @property
    def ready(self) -> bool:
        """索引是否已构建（有元数据即视为可用）。"""
        return len(self.metas) > 0

    def add(self, chunk_meta: dict, embedding: list[float]) -> None:
        """chunk 元数据追加进 jsonl、向量插入索引，并重新落盘 index + id_map。"""
        if not self.dim_ok:
            # 索引是别的 embedder 建的：知识库是派生产物可重建，先清空再用当前维度重建
            print("[guideline] 索引维度与 embedder 不匹配（embedder 更换过），自动重建索引")
            self.clear_index()
            self.dim_ok = True
        vec = np.asarray([embedding], dtype="float32")
        vec /= np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-12)
        if self.use_faiss:
            self.index.add(vec)
            faiss.write_index(self.index, str(self.index_path))
        else:
            self._vecs = np.vstack([self._vecs, vec]) if len(self._vecs) else vec
            np.save(self.vec_path, self._vecs)

        self.id_map.append(chunk_meta["chunk_id"])
        self.metas.append(chunk_meta)
        self.idmap_path.write_text(json.dumps(self.id_map, ensure_ascii=False))
        with open(self.meta_path, "a") as f:
            f.write(json.dumps(chunk_meta, ensure_ascii=False) + "\n")

    def retrieve(self, query_embedding, top_k: int = 5, search_n: int = 50
                 ) -> list[tuple[float, dict]]:
        """宽候选 → 排序 → top-k。返回 [(score, chunk_meta)]。"""
        if len(self.metas) == 0 or not self.dim_ok:
            return []
        q = np.asarray([query_embedding], dtype="float32")
        q /= max(float(np.linalg.norm(q)), 1e-12)
        n = min(search_n, len(self.metas))

        if self.use_faiss:
            sims, idxs = self.index.search(q, n)
        else:
            scores = self._vecs @ q.T
            order = np.argsort(-scores[:, 0])[:n]
            sims, idxs = np.asarray([[float(scores[i, 0]) for i in order]]), \
                np.asarray([[int(i) for i in order]])

        out = []
        for sim, idx in zip(sims[0], idxs[0]):
            if idx == -1 or idx >= len(self.metas):
                continue
            out.append((float(sim), self.metas[idx]))
        return out

    def clear_index(self) -> None:
        """删除索引产物（build_knowledge_base --force 用；不碰源文档）。"""
        for p in (self.meta_path, self.index_path, self.idmap_path, self.vec_path):
            if p.exists():
                p.unlink()
        self.metas = []
        self.id_map = []
        if self.use_faiss:
            self.index = faiss.IndexFlatIP(self.dim)
