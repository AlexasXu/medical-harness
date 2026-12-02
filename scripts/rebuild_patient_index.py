#!/usr/bin/env python3
"""Re-embed a patient's existing episodic metadata without changing its records."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from embedder import get_embedder  # noqa: E402
from memory_store import EpisodicMemoryStore  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", required=True)
    ap.add_argument("--data-dir", default="patient_data")
    ap.add_argument("--embedder", default="compatible",
                    choices=["compatible", "openai", "hash"])
    args = ap.parse_args()

    pdir = Path(args.data_dir) / args.patient
    meta_path = pdir / "episodic_memory.jsonl"
    if not meta_path.exists():
        raise SystemExit(f"未找到 {meta_path}")
    entries = [json.loads(x) for x in meta_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    embedder = get_embedder(args.embedder)
    vectors = embedder.embed([x["embedding_text"] for x in entries])

    with tempfile.TemporaryDirectory(prefix="reindex_", dir=str(pdir)) as tmp:
        rebuilt = EpisodicMemoryStore(embedder.dim, tmp)
        for entry, vector in zip(entries, vectors):
            rebuilt.add(entry, vector.tolist())
        tmpdir = Path(tmp)
        for name in ("episodic_memory.jsonl", "episodic_index.faiss",
                     "episodic_id_map.json", "episodic_vectors.npy"):
            source = tmpdir / name
            target = pdir / name
            if source.exists():
                shutil.copy2(source, target)

    print(json.dumps({"patient": args.patient, "entries": len(entries),
                      "embedder": embedder.name, "dimension": embedder.dim},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
