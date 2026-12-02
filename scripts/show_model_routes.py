#!/usr/bin/env python3
"""Print the effective in-process model routing table.

Usage:
    .venv/bin/python scripts/show_model_routes.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import DEFAULT_LLM  # noqa: E402
from model_router import route_catalog  # noqa: E402


def main() -> None:
    base_model = os.environ.get("LLM_MODEL", DEFAULT_LLM["model"])
    rows = []
    for route in route_catalog(base_model):
        rows.append({
            "task_type": route.task_type,
            "models": route.candidate_models,
            "temperature": route.temperature,
            "max_tokens": route.max_tokens,
            "json_mode": route.json_mode,
            "prompt_version": route.prompt_version,
            "router_version": route.router_version,
        })
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
