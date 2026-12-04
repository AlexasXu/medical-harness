"""Normalize longitudinal event exports before any local state is written."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from adapters.fhir_r4 import SCHEMA_VERSION, import_fhir_source
from schemas import RECORD_EVENT_TYPES


CSV_COLUMNS = ("patient_id", "occurred_at", "event_type", "raw")
PATIENT_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}")


def _read_cases(source: Path) -> tuple[str, list[dict], dict]:
    if source.is_file() and source.suffix.lower() == ".csv":
        return "CSV", _read_csv(source), {}
    if source.is_file() and source.suffix.lower() == ".json":
        document = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(document, dict) and document.get("schema_version") == SCHEMA_VERSION:
            return SCHEMA_VERSION, [document], {}
    cases, report = import_fhir_source(source)
    skipped = {key: report[key] for key in (
        "unsupported_resources", "unlinked_supported_resources", "skipped_supported_without_time",
    ) if report[key]}
    return "FHIR R4", cases, skipped


def _read_csv(source: Path) -> list[dict]:
    grouped = defaultdict(list)
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("CSV 需要唯一的列名")
        missing = set(CSV_COLUMNS) - set(reader.fieldnames)
        if missing:
            raise ValueError("CSV 缺少列：" + ", ".join(sorted(missing)))
        for row in reader:
            if None in row or any(row[column] is None for column in CSV_COLUMNS):
                raise ValueError(f"CSV 第 {reader.line_num} 行列数与表头不一致")
            grouped[row["patient_id"].strip()].append({
                "event_id": row.get("event_id") or f"csv-row-{reader.line_num}",
                "occurred_at": row["occurred_at"],
                "event_type": row["event_type"],
                "raw": row["raw"],
                "summary": row.get("summary"),
                "category": row.get("category"),
                "source_row": reader.line_num,
            })
    return [{"patient": {"id": patient_id}, "events": events}
            for patient_id, events in grouped.items()]


def _event_time(value: str) -> datetime:
    if not re.match(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}(?:$|[T ])", value):
        raise ValueError("occurred_at 需要 ISO 日期或日期时间")
    parsed = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def load_longitudinal_cases(source: Path) -> tuple[str, list[dict], dict]:
    source_format, cases, skipped = _read_cases(source)
    if not cases:
        raise ValueError("输入没有可导入的居民档案")

    seen_patients = set()
    for case in cases:
        patient = case.get("patient")
        if not isinstance(patient, dict):
            raise ValueError("档案缺少 patient 对象")
        patient_id = str(patient.get("id") or "").strip()
        if not PATIENT_ID.fullmatch(patient_id) or patient_id.casefold() in seen_patients:
            raise ValueError("患者 ID 重复或含非法字符，请提供唯一的 ASCII 患者 ID")
        seen_patients.add(patient_id.casefold())
        patient["id"] = patient_id
        rows = case.get("events")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"患者 {patient_id} 没有可导入的事件")
        events = []
        seen_events = set()
        for index, row in enumerate(rows, 1):
            context = f"患者 {patient_id}，事件 {index}"
            if not isinstance(row, dict):
                raise ValueError(f"{context} 必须为对象")
            if row.get("source_row") is not None:
                context += f"（CSV 第 {row['source_row']} 行）"
            event = _normalize_event(row, index, context)
            if event["event_id"] in seen_events:
                raise ValueError(f"{context} 的 event_id 重复")
            seen_events.add(event["event_id"])
            events.append(event)
        events.sort(key=lambda event: (_event_time(event["occurred_at"]), event["event_id"]))
        for seq, event in enumerate(events, 1):
            event["seq"] = seq
        case["events"] = events
    return source_format, cases, skipped


def _normalize_event(row: dict, index: int, context: str) -> dict:
    occurred_at = str(row.get("occurred_at") or "").strip()
    try:
        _event_time(occurred_at)
        confidence = float(row.get("confidence", 0.8))
    except (TypeError, ValueError):
        raise ValueError(f"{context} 的 occurred_at 或 confidence 无效") from None
    event_type = str(row.get("event_type") or "").strip()
    if event_type not in RECORD_EVENT_TYPES:
        raise ValueError(f"{context} 的 event_type 不支持。可选 {', '.join(RECORD_EVENT_TYPES)}")
    summary = str(row.get("summary") or "").strip()
    raw = row.get("raw") or summary
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{context} 缺少事件内容")
    if not 0 <= confidence <= 1:
        raise ValueError(f"{context} 的 confidence 必须在 0 和 1 之间")
    excerpt = summary or raw.strip()
    if len(excerpt) > 200:
        excerpt = excerpt[:199] + "…"
    return {
        **row,
        "event_id": str(row.get("event_id") or "").strip() or f"event-{index:04d}",
        "occurred_at": occurred_at,
        "event_type": event_type,
        "category": str(row.get("category") or event_type).strip() or event_type,
        "summary": excerpt,
        "raw": raw,
        "confidence": confidence,
    }
