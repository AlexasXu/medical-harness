#!/usr/bin/env python3
"""医学指南知识库离线摄取（设计文档 §5）。

两种数据源：
  A. 结构化 JSON（主源，如 data/all_knowledge_0324.json）：每条记录 = 一条检索单元，
     直接以原始记录粒度建索引，不做 md/chunk 切分。
  B. knowledge_base/*.md（旧格式）：按 `## ` 章节切 chunk。

embedding → guideline_meta.jsonl + faiss 索引（GuidelineStore 双后端）。
与患者无关、全局共享、只读：本脚本是唯一写入方（指南发布新版本时重跑 --force）。

用法：
    .venv/bin/python build_knowledge_base.py --source-json data/all_knowledge_0324.json
    .venv/bin/python build_knowledge_base.py --source-json data/all_knowledge_0324.json --force   # 重建
    .venv/bin/python build_knowledge_base.py --embedder hash      # 离线兜底（无语义）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from embedder import get_embedder  # noqa: E402
from memory_store import GuidelineStore  # noqa: E402
from schemas import GuidelineChunk  # noqa: E402
from evidence import enrich_evidence_meta  # noqa: E402

# 文档未声明版本/生效日期时的默认值（打印注明，供人工核对）
DEFAULT_EFFECTIVE_DATE = "2026-01-01"
MIN_NOTE_LEN = 20  # JSON 源：低于此长度的知识正文视为残缺，丢弃


def chunk_json(path: Path) -> list[dict]:
    """结构化 JSON 直读：每条记录 = 一条检索单元（不合并、不切 chunk）。

    源结构（all_knowledge_0324.json）：
      {id, docid, upload_data: {
          content=适用人群, note_content=知识内容, report_name=主题,
          report_content=类型(营养/运动/指标监控/目标管理/…),
          cateGrade=来源PDF, cateGrade2=证据等级, cateGrade3=年份, disease=疾病标签 }}
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    chunks = []
    for d in data:
        u = d.get("upload_data") or {}
        note = (u.get("note_content") or "").strip()
        if len(note) < MIN_NOTE_LEN:
            continue  # 残缺条目（568 条）
        topic = (u.get("report_name") or "未分类").strip()
        rtype = (u.get("report_content") or "").strip()
        population = (u.get("content") or "").strip()
        src = (u.get("cateGrade") or "").strip()
        level = (u.get("cateGrade2") or "").strip()
        year = (u.get("cateGrade3") or "").strip()
        source_type = (u.get("cateGrade4") or "").strip()
        disease_tags = (u.get("disease") or "").strip()
        src_tag = f"｜{src}" if src else ""
        lv_tag = f"｜{level}" if level else ""
        if year:
            lv_tag += f"｜{year}"
        chunk = dict(
            chunk_id=(u.get("id") or f"{topic}-{len(chunks):04d}"),
            source_name=topic,
            section_title=rtype,
            applicable_population=population,
            text=f"{note}（来源{src_tag}{lv_tag}）",
            chunk_index=len(chunks),
            version="",
            effective_date=DEFAULT_EFFECTIVE_DATE,
            source=src, level=level, year=year,
            source_type=source_type, disease_tags=disease_tags,
            embedding_text=f"{topic}｜{rtype}｜{population}｜{note}",
        )
        enriched = enrich_evidence_meta(chunk)
        chunk.update({k: enriched[k] for k in (
            "evidence_type", "evidence_grade", "evidence_quality",
            "recency_score", "recommendation_strength")})
        chunks.append(chunk)
    return chunks


def chunk_md(path: Path) -> list[dict]:
    """按 `## ` 章节切 chunk；`# ` 标题行之前若有正文则作为独立 chunk（section_title=文档标题）。"""
    text = path.read_text()
    source_name = path.stem
    m = re.match(r"^#\s*(.+)$", text, re.M)
    doc_title = m.group(1).strip() if m else source_name
    body = text[m.end():].strip() if m else text

    chunks = []
    idx = 0
    for part in re.split(r"\n(?=## )", body):
        part = part.strip()
        if not part:
            continue
        pm = re.match(r"^##\s*(.+)$", part, re.M)
        section_title = pm.group(1).strip() if pm else doc_title
        # 适用人群：优先取"适用…"行，提取不到留空（不瞎编）
        population = next((line.strip() for line in part.splitlines()
                           if "适用" in line), "")
        chunks.append(dict(
            chunk_id=f"{source_name}-{idx:02d}",
            source_name=source_name,
            version="",
            effective_date=DEFAULT_EFFECTIVE_DATE,
            section_title=section_title,
            applicable_population=population,
            text=part,
            chunk_index=idx,
            embedding_text=f"{source_name}｜{section_title}｜{part}",
        ))
        idx += 1
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser(description="医学指南知识库建索引（离线摄取）")
    ap.add_argument("--source-json", default=None,
                    help="结构化 JSON 知识库（每条记录 = 一条检索单元；指定后忽略 --source-dir）")
    ap.add_argument("--source-dir", default="knowledge_base", help="源 .md 文档目录（旧格式）")
    ap.add_argument("--index-dir", default="knowledge_base", help="索引产物目录（与源文档同目录为默认）")
    ap.add_argument("--embedder", default="auto", choices=["auto", "compatible", "openai", "hash"])
    ap.add_argument("--force", action="store_true", help="删除已有索引产物重建（幂等重跑用）")
    args = ap.parse_args()

    embedder = get_embedder(args.embedder)
    store = GuidelineStore(embedder.dim, args.index_dir)

    if store.ready and not args.force:
        print(f"[kb] 索引已存在（{len(store.metas)} chunks，{args.index_dir}），跳过。"
              f"如需重建：--force")
        return
    if args.force and store.ready:
        store.clear_index()
        print("[kb] 已清空旧索引，重建中…")

    if args.source_json:
        src = Path(args.source_json)
        if not src.exists():
            sys.exit(f"JSON 源不存在：{src}")
        chunks = chunk_json(src)
        if not chunks:
            sys.exit(f"未从 {src} 切出任何条目（检查 note_content 是否普遍 <{MIN_NOTE_LEN} 字）")
        print(f"[kb] JSON 直读：{len(chunks)} 条知识（{src.name}）")
    else:
        src = Path(args.source_dir)
        if not src.exists():
            sys.exit(f"源目录不存在：{src}")
        md_files = sorted(src.glob("*.md"))
        chunks: list[dict] = []
        for p in md_files:
            chunks.extend(chunk_md(p))
        if not chunks:
            sys.exit(f"未从 {src} 切出任何 chunk（检查 .md 是否有 ## 章节）")

    texts = [c["embedding_text"] for c in chunks]
    vecs = embedder.embed(texts)  # 内部已按 10 条分批
    n_undated = sum(1 for c in chunks if c["effective_date"] == DEFAULT_EFFECTIVE_DATE)
    n_srcs = len({c["source_name"] for c in chunks})
    print(f"[kb] {len(chunks)} 条知识（{n_srcs} 个主题，"
          f"{n_undated} 个 effective_date 为默认值 {DEFAULT_EFFECTIVE_DATE}，文档未声明）")

    for c, vec in zip(chunks, vecs):
        enriched = enrich_evidence_meta(c)
        meta = GuidelineChunk(**{k: v for k, v in enriched.items()
                                 if k != "embedding_text"}).model_dump()
        store.add(meta, vec.tolist())
    print(f"[kb] 已写入 {args.index_dir}/（guideline_meta.jsonl + faiss 索引 + id_map）")


if __name__ == "__main__":
    main()
