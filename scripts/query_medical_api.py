#!/usr/bin/env python3
"""Read one bound resident's original data directly, without an LLM call."""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from medical_api_tools import (DEFINITIONS, MedicalAPIError,  # noqa: E402
                               load_medical_tools)
from trajectory import record_event, start_episode  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", required=True)
    parser.add_argument("--data-dir", default=os.environ.get("HARNESS_DATA_DIR", "patient_data"))
    parser.add_argument("--as-of", default=date.today().isoformat())
    parser.add_argument("--tool", required=True, choices=sorted(DEFINITIONS))
    parser.add_argument("--arguments", default="{}", help="JSON参数；不允许传入居民ID或URL")
    args = parser.parse_args()
    try:
        tools = load_medical_tools(args.patient, Path(args.data_dir) / args.patient, as_of=args.as_of)
        if tools is None:
            raise ValueError("请启用MEDICAL_API_ENABLED并配置该居民的center_id映射")
    except (OSError, ValueError):
        parser.error("在线接口未启用或居民身份/接口配置无效；请查看docs/MEDICAL_API_TOOLS.md")
    with start_episode(args.patient, "medical_api_query", data_dir=args.data_dir,
                       metadata={"channel": "cli", "tool": args.tool}):
        try:
            result = tools.execute(args.tool, args.arguments)
        except MedicalAPIError as exc:
            result = {"ok": False, "error": {"code": exc.code, "message": exc.message}}
        record_event("medical_api_query_completed", {"tool": args.tool, "ok": result["ok"]})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
