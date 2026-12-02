"""Adapter for a two-column MIMIC-derived clinical summarization CSV.

The source dataset is not the official relational MIMIC-IV demo.  Each CSV row
contains an input clinical document (``text``) and a reference summary
(``summary``).  We model every row as an independent benchmark case because no
stable MIMIC ``subject_id`` is provided.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path


SCHEMA_VERSION = "harness-ehr-v1"
DATASET_SLUG = "mehrnooshazizi/mimic-iv-dataset"
DATASET_URL = f"https://www.kaggle.com/datasets/{DATASET_SLUG}"


def _case_id(row_number: int, text: str) -> str:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return f"mimic-summary-v1-{row_number:04d}-{digest}"


def import_mimic_summary_csv(
    source: str | Path,
    *,
    limit: int | None = None,
    reference_date: str = "2023-01-31",
) -> tuple[list[dict], dict]:
    """Convert ``text,summary`` rows into independent canonical EHR cases.

    ``reference_date`` is only a technical anchor required by the current CGA
    schema.  The source row does not expose a reliable encounter timestamp, so
    the event is explicitly marked ``date_status=unknown_placeholder``.
    """
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)

    cases: list[dict] = []
    skipped = {"empty_text": 0, "empty_summary": 0}
    with source.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not {"text", "summary"}.issubset(reader.fieldnames):
            raise ValueError("摘要CSV必须至少包含 text 和 summary 两列")
        source_rows = 0
        for row_number, row in enumerate(reader, 1):
            source_rows += 1
            text = str(row.get("text") or "").strip()
            reference_summary = str(row.get("summary") or "").strip()
            if not text:
                skipped["empty_text"] += 1
                continue
            if not reference_summary:
                skipped["empty_summary"] += 1
                continue

            case_id = _case_id(row_number, text)
            event_id = f"mimic-note-{case_id.rsplit('-', 1)[-1]}"
            cases.append({
                "schema_version": SCHEMA_VERSION,
                "source": {
                    "format": "MIMIC-derived clinical summarization CSV",
                    "dataset": DATASET_SLUG,
                    "dataset_url": DATASET_URL,
                    "dataset_version": 1,
                    "source_row": row_number,
                    "license": "Unknown",
                    "redistribution_recommended": False,
                },
                "patient": {
                    "id": case_id,
                    "id_semantics": "benchmark_case_id_not_mimic_subject_id",
                    "gender": "unknown",
                    "age": None,
                    "deceased": False,
                },
                "reference_date": reference_date,
                "events": [{
                    "event_id": event_id,
                    "occurred_at": reference_date,
                    "date_status": "unknown_placeholder",
                    "event_type": "hospitalization",
                    "category": "MIMIC-IV衍生住院文本（日期不详）",
                    "summary": "住院病历长文本；源CSV未单独提供可靠事件日期",
                    "raw": text,
                    # The generic FHIR path keeps only 220 detail characters per
                    # event. This benchmark has one long document per case and
                    # must expose the complete source text to the model.
                    "prompt_detail_limit": min(max(len(text), 220), 50000),
                    "confidence": 0.7,
                }],
                # Kept outside events/expected_facts so build_initial_cga never
                # places the gold summary in a model prompt.
                "benchmark_target": {
                    "task": "clinical_document_summarization",
                    "reference_summary": reference_summary,
                    "must_not_be_used_as_model_input": True,
                },
            })
            if limit is not None and len(cases) >= limit:
                break

    report = {
        "source": str(source),
        "dataset": DATASET_SLUG,
        "source_rows_scanned": source_rows,
        "cases_exported": len(cases),
        "skipped": skipped,
        "case_semantics": "one CSV row equals one independent hospitalization benchmark case",
        "longitudinal_patient_count_available": False,
        "label_leakage_control": "reference summary is stored only in benchmark_target",
        "date_notice": (
            "The source has no separate reliable encounter date; reference_date is a technical "
            "placeholder and every event is marked date_status=unknown_placeholder."
        ),
        "license_notice": (
            "The Kaggle page reports an unknown license and no provenance description; "
            "keep downloaded data local and do not redistribute it with the open-source project."
        ),
    }
    return cases, report
