#!/usr/bin/env python3
"""Create a fictional resident to exercise the harness offline."""

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from build_initial_cga import seed_episodic, write_raw_events
from embedder import HashEmbedder
from memory_store import CGAProfileStore, EpisodicMemoryStore
from schemas import CGADomainSnapshot, HealthProblem, PatientCGAProfile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=os.getenv("HARNESS_DATA_DIR", "patient_data"))
    args = parser.parse_args()
    patient_id = "demo-resident"
    patient_dir = args.data_dir / patient_id
    try:
        patient_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{patient_dir} 已存在。请换一个 --data-dir。")

    observed = datetime(2025, 1, 6)
    event = {
        "seq": 1,
        "event_id": "event_0001",
        "occurred_at": observed.isoformat(),
        "event_type": "vital",
        "category": "合成体征",
        "summary": "演示居民记录了一次居家血压测量。",
        "raw": "合成数据。居家血压 128/82 mmHg，条目仅用于检索测试。",
        "confidence": 1.0,
    }
    problem = HealthProblem(
        problem_id="demo-bp", name="血压记录复核", category="other",
        control_status="等待复核", evidence=[event["summary"]], confidence=1.0,
        source_events=[event["event_id"]], keywords=["血压", "居家测量"],
    )
    profile = PatientCGAProfile(
        patient_id=patient_id, age=70, gender="女", updated_at=observed,
        domains=[CGADomainSnapshot(
            domain="medical", as_of=observed, summary="合成居民档案，用于验证证据检索。",
            problems=[problem], confidence=1.0, derived_from_llm=False,
        )],
    )
    write_raw_events([event], patient_dir / "raw_events")
    embedder = HashEmbedder()
    store = EpisodicMemoryStore(embedder.dim, str(patient_dir))
    seed_episodic(store, embedder, [event], [problem.model_dump()])
    CGAProfileStore(str(patient_dir)).save(profile)
    print(f"已创建合成居民 {patient_id}，路径 {patient_dir}")


if __name__ == "__main__":
    main()
