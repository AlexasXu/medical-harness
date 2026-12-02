"""Export completed episodes as replay/evaluation records."""

from __future__ import annotations

import json
from pathlib import Path


def load_patient_trajectory(patient_key: str, data_dir: str | Path = "patient_data") -> list[dict]:
    root = Path(data_dir) / patient_key / "trajectory"
    events_path = root / "events.jsonl"
    episodes_path = root / "episodes.jsonl"
    events = [json.loads(x) for x in events_path.read_text().splitlines()] if events_path.exists() else []
    episodes = [json.loads(x) for x in episodes_path.read_text().splitlines()] if episodes_path.exists() else []
    grouped: dict[str, dict] = {}
    for row in episodes:
        item = grouped.setdefault(row["episode_id"], {"episode": {}, "events": []})
        item["episode"].update(row)
    for event in events:
        grouped.setdefault(event["episode_id"], {"episode": {}, "events": []})["events"].append(event)
    return list(grouped.values())
