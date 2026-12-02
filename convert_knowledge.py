"""知识库转换：data/all_knowledge_0324.json（营养知识点库）→ knowledge_base/*.md

源数据结构（7218 条，全为「营养」类型）：
  {id, docid, upload_data: {
      content      适用人群（如「所有T1DM或T2DM合并CKD患者」）
      note_content 知识内容（如「建议低钠饮食（KDIGO：＜2000 mg/d…）」）
      report_name  主题（如「直立性低血压」）
      cateGrade    来源文档（PDF 指南/共识名）
      cateGrade2   证据等级（I级/II级）
      cateGrade3   年份
      disease      疾病标签 }}

输出格式对齐 build_knowledge_base.py 的 chunk_md() 约定：
  `# 主题`（=文件名）+ `## 适用：{适用人群}` 章节（同一主题内按适用人群分组）
  —— 含「适用」的行会被 chunk_md 提取为 GuidelineChunk.applicable_population。
  同一章节内多条知识点合并为 - 列表（一个章节 = 一个 chunk）。

用法：
  # 只转指定主题（小批量验证）
  .venv/bin/python convert_knowledge.py --topics 直立性低血压 老年肺炎 消瘦
  # 全量转换（843 个主题 → 知识库目录）
  .venv/bin/python convert_knowledge.py --all
"""
import argparse
import json
import re
import sys
from collections import OrderedDict
from pathlib import Path

SRC = Path("data/all_knowledge_0324.json")
OUT = Path("knowledge_base")

MIN_NOTE_LEN = 20          # 低于此长度的 note_content 视为残缺，丢弃
FILE_NAME_SAFE = re.compile(r'[\\/:*?"<>|\s]+')
MAX_FILENAME = 40


def load_items() -> list[dict]:
    data = json.loads(SRC.read_text(encoding="utf-8"))
    out = []
    for d in data:
        u = d.get("upload_data") or {}
        note = (u.get("note_content") or "").strip()
        if len(note) < MIN_NOTE_LEN:
            continue  # 丢弃空/残缺条目（568 条）
        out.append(dict(
            topic=(u.get("report_name") or "未分类").strip(),
            population=(u.get("content") or "").strip(),
            note=note,
            source=(u.get("cateGrade") or "").strip(),
            level=(u.get("cateGrade2") or "").strip(),
            year=(u.get("cateGrade3") or "").strip(),
        ))
    return out


def safe_filename(topic: str) -> str:
    fn = FILE_NAME_SAFE.sub("_", topic).strip("_")
    return (fn[:MAX_FILENAME] if len(fn) > MAX_FILENAME else fn) or "未分类"


def build_md(items: list[dict]) -> str:
    """同主题条目 → 按适用人群分组 → `# 主题` + `## 适用：xxx` 章节。"""
    groups: OrderedDict[str, OrderedDict[str, list[str]]] = OrderedDict()
    for it in items:
        note = it["note"]
        src = f"｜{it['source']}" if it["source"] else ""
        lv = f"｜{it['level']}" if it["level"] else ""
        if it["year"]:
            lv += f"｜{it['year']}"
        line = f"- {note}（来源{src}{lv}）"
        pop = it["population"] or "（未标注适用人群）"
        groups.setdefault(it["topic"], OrderedDict())
        seen = set()
        for note_line in groups[it["topic"]].setdefault(pop, []):
            seen.add(note_line)
        if line not in seen:
            groups[it["topic"]][pop].append(line)

    parts = []
    for topic, pops in groups.items():
        parts.append(f"# {topic}")
        for pop, lines in pops.items():
            parts.append(f"\n## 适用：{pop}")
            parts.append("\n".join(lines))
        parts.append("")
    return "\n".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--topics", nargs="+", default=None,
                    help="只转这些主题（精确匹配 report_name），小批量验证用")
    ap.add_argument("--all", action="store_true", help="全量转换（843 个主题）")
    ap.add_argument("--out", default=str(OUT), help="输出目录（默认 knowledge_base）")
    args = ap.parse_args()
    if not args.topics and not args.all:
        sys.exit("需指定 --topics 或 --all")

    items = load_items()
    topics = {it["topic"] for it in items}
    pick = args.topics if args.topics else sorted(topics)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_files = n_chunks = n_items = 0
    for topic in pick:
        its = [it for it in items if it["topic"] == topic]
        if not its:
            print(f"[skip] 主题不存在：{topic}")
            continue
        path = out_dir / f"{safe_filename(topic)}.md"
        path.write_text(build_md(its), encoding="utf-8")
        # 统计该文件章节数（= 未来 chunk 数）
        body = path.read_text(encoding="utf-8")
        n_chunks += body.count("\n## ")
        n_files += 1
        n_items += len(its)
        print(f"[ok] {path.name}（{len(its)} 条知识点 / {body.count(chr(10)+'## ')} 章节）")

    print(f"\n转换完成：{n_files} 个 .md，{n_items} 条知识点，{n_chunks} 章节（= 建索引后 chunk 数）")
    print(f"提示：重新建索引：.venv/bin/python build_knowledge_base.py --force")


if __name__ == "__main__":
    main()
