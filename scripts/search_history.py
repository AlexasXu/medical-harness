#!/usr/bin/env python3
"""Search offline resident records within optional inclusive date bounds."""

from __future__ import annotations

import argparse
import json
import sys
from contextlib import redirect_stdout
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.longitudinal import PATIENT_ID
from embedder import HashEmbedder
from memory_store import CGAProfileStore, EpisodicMemoryStore
from search_tool import SearchEngine, validate_search_dates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keywords", nargs="+", help="例如 血压 复诊")
    parser.add_argument("--patient", required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/longitudinal"))
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if not PATIENT_ID.fullmatch(args.patient) or args.top_k < 1:
        parser.error("患者 ID 或 top-k 无效")
    try:
        validate_search_dates("user", args.start_date, args.end_date)
    except ValueError as exc:
        parser.error(str(exc))
    directory = args.data_dir / args.patient
    if not (directory / "cga_profile.json").is_file():
        parser.error("未找到档案。请先用 import_longitudinal.py 导入")
    try:
        with redirect_stdout(sys.stderr):
            profile = CGAProfileStore(str(directory)).load()
            if profile is None or profile.patient_id != args.patient:
                raise ValueError("患者 ID 与档案身份不一致")
            embedder = HashEmbedder()
            store = EpisodicMemoryStore(embedder.dim, str(directory))
            if not store.dim_ok:
                raise ValueError("此命令需要 Hash 向量索引，请检查档案的导入配置")
            engine = SearchEngine(store, profile, embedder, str(directory), top_k=args.top_k)
            results = engine.search(args.keywords, "user", start_date=args.start_date, end_date=args.end_date)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
