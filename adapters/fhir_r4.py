"""FHIR R4 Bundle/Bulk NDJSON -> Harness canonical EHR records.

The adapter intentionally has no dependency on a FHIR SDK. It accepts standard
JSON resources, transaction/collection Bundles and Bulk Data NDJSON exports.
Only clinically relevant fields are copied; direct identifiers such as name,
address, telecom, SSN and passport are never included in the canonical output.
"""

from __future__ import annotations

import base64
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Iterator


SCHEMA_VERSION = "harness-ehr-v1"
SUPPORTED_EVENT_RESOURCES = {
    "AllergyIntolerance", "CarePlan", "Condition", "DiagnosticReport",
    "DocumentReference", "Encounter", "Immunization", "MedicationRequest",
    "Observation", "Procedure",
}


def _iter_json_document(path: Path) -> Iterator[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("resourceType") == "Bundle":
        for entry in data.get("entry") or []:
            resource = entry.get("resource") if isinstance(entry, dict) else None
            if isinstance(resource, dict):
                yield resource
    elif isinstance(data, dict) and data.get("resourceType"):
        yield data
    elif isinstance(data, list):
        yield from (resource for resource in data if isinstance(resource, dict))


def load_fhir_resources(source: str | Path) -> list[dict]:
    """Load FHIR resources from a directory, NDJSON file, JSON resource or Bundle."""
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    paths = sorted(source.glob("*.ndjson")) + sorted(source.glob("*.json")) \
        if source.is_dir() else [source]
    resources = []
    for path in paths:
        if path.name == "log.ndjson":
            continue
        if path.suffix == ".ndjson":
            for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    resource = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line_no} 不是合法JSON：{exc.msg}") from exc
                if isinstance(resource, dict) and resource.get("resourceType"):
                    resources.append(resource)
        elif path.suffix == ".json":
            resources.extend(_iter_json_document(path))
    return resources


def _reference_id(reference: object) -> str:
    if isinstance(reference, dict):
        reference = reference.get("reference")
    text = str(reference or "").strip()
    if not text:
        return ""
    return text.rstrip("/").rsplit("/", 1)[-1]


def _patient_id(resource: dict) -> str:
    if resource.get("resourceType") == "Patient":
        return str(resource.get("id") or "")
    for field in ("subject", "patient", "beneficiary"):
        patient_id = _reference_id(resource.get(field))
        if patient_id:
            return patient_id
    return ""


def _coding(concept: object) -> list[dict]:
    if not isinstance(concept, dict):
        return []
    return [item for item in (concept.get("coding") or []) if isinstance(item, dict)]


def _concept_text(concept: object, default: str = "未命名项目") -> str:
    if not isinstance(concept, dict):
        return default
    if concept.get("text"):
        return str(concept["text"])
    for coding in _coding(concept):
        if coding.get("display"):
            return str(coding["display"])
    for coding in _coding(concept):
        if coding.get("code"):
            return str(coding["code"])
    return default


def _codes(concept: object) -> list[str]:
    output = []
    for coding in _coding(concept):
        system = str(coding.get("system") or "").rstrip("/").rsplit("/", 1)[-1]
        code = str(coding.get("code") or "")
        if code:
            output.append(f"{system}:{code}" if system else code)
    return output


def _first_code(concept: object) -> str:
    codes = _codes(concept)
    return codes[0] if codes else ""


def _status_code(value: object) -> str:
    if isinstance(value, str):
        return value
    codings = _coding(value)
    return str(codings[0].get("code") or "") if codings else ""


def _period_start(value: object) -> str:
    return str(value.get("start") or "") if isinstance(value, dict) else ""


def _resource_time(resource: dict) -> str:
    resource_type = resource.get("resourceType")
    candidates = {
        "AllergyIntolerance": ["recordedDate", "lastOccurrence"],
        "CarePlan": ["created"],
        "Condition": ["recordedDate", "onsetDateTime"],
        "DiagnosticReport": ["effectiveDateTime", "issued"],
        "DocumentReference": ["date"],
        "Encounter": [],
        "Immunization": ["occurrenceDateTime", "recorded"],
        "MedicationRequest": ["authoredOn"],
        "Observation": ["effectiveDateTime", "issued"],
        "Procedure": ["performedDateTime"],
    }.get(resource_type, [])
    for field in candidates:
        if resource.get(field):
            return str(resource[field])
    for field in ("period", "onsetPeriod", "effectivePeriod", "performedPeriod"):
        if resource.get(field):
            value = _period_start(resource[field])
            if value:
                return value
    return str((resource.get("meta") or {}).get("lastUpdated") or "")


def _observation_value(resource: dict) -> str:
    quantity = resource.get("valueQuantity")
    if isinstance(quantity, dict) and quantity.get("value") is not None:
        return f"{quantity['value']} {quantity.get('unit') or quantity.get('code') or ''}".strip()
    concept = resource.get("valueCodeableConcept")
    if concept:
        return _concept_text(concept)
    for key in ("valueString", "valueInteger", "valueBoolean", "valueDateTime"):
        if key in resource:
            return str(resource[key])
    components = []
    for component in resource.get("component") or []:
        if not isinstance(component, dict):
            continue
        value = _observation_value(component)
        if value:
            components.append(f"{_concept_text(component.get('code'))}={value}")
    return "；".join(components) or "未提供结果值"


def _document_text(resource: dict) -> str:
    snippets = []
    for content in resource.get("content") or []:
        attachment = content.get("attachment") if isinstance(content, dict) else None
        if not isinstance(attachment, dict):
            continue
        if attachment.get("title"):
            snippets.append(str(attachment["title"]))
        data = attachment.get("data")
        if data:
            try:
                decoded = base64.b64decode(data).decode("utf-8", errors="replace")
                decoded = re.sub(r"<[^>]+>", " ", decoded)
                snippets.append(re.sub(r"\s+", " ", decoded).strip()[:2000])
            except Exception:
                pass
    return "；".join(part for part in snippets if part)


def _safe_raw(resource: dict, display: str, value: str = "") -> str:
    """Keep clinical fields and provenance, never direct patient identifiers."""
    resource_type = str(resource.get("resourceType") or "")
    raw = {
        "fhir_resource": f"{resource_type}/{resource.get('id', '')}",
        "display": display,
        "codes": _codes(resource.get("code") or resource.get("vaccineCode")
                         or resource.get("medicationCodeableConcept")),
        "status": resource.get("status") or _status_code(resource.get("clinicalStatus")),
        "value": value,
    }
    if resource_type == "Condition":
        raw.update({
            "verification_status": _status_code(resource.get("verificationStatus")),
            "onset": resource.get("onsetDateTime") or _period_start(resource.get("onsetPeriod")),
            "abatement": resource.get("abatementDateTime") or _period_start(resource.get("abatementPeriod")),
        })
    elif resource_type == "Encounter":
        raw.update({
            "class": (resource.get("class") or {}).get("display")
                     or (resource.get("class") or {}).get("code"),
            "period": resource.get("period"),
            "reason": [_concept_text(x) for x in resource.get("reasonCode") or []],
        })
    elif resource_type == "MedicationRequest":
        raw["dosage"] = [x.get("text") for x in resource.get("dosageInstruction") or []
                         if isinstance(x, dict) and x.get("text")]
    elif resource_type == "DiagnosticReport":
        raw["conclusion"] = resource.get("conclusion")
    elif resource_type == "AllergyIntolerance":
        raw["reactions"] = [
            _concept_text(manifestation)
            for reaction in resource.get("reaction") or [] if isinstance(reaction, dict)
            for manifestation in reaction.get("manifestation") or []
        ]
    return json.dumps({k: v for k, v in raw.items() if v not in (None, "", [], {})},
                      ensure_ascii=False, separators=(",", ":"))


def _event_from_resource(resource: dict) -> dict | None:
    resource_type = str(resource.get("resourceType") or "")
    resource_id = str(resource.get("id") or "")
    occurred_at = _resource_time(resource)
    if resource_type not in SUPPORTED_EVENT_RESOURCES or not resource_id or not occurred_at:
        return None
    display, value = resource_type, ""
    event_type, confidence = "assessment", 0.8
    if resource_type == "Condition":
        display = _concept_text(resource.get("code"), "FHIR Condition")
        status = _status_code(resource.get("clinicalStatus")) or "unknown"
        summary = f"诊断/健康问题：{display}（clinicalStatus={status}）"
    elif resource_type == "Observation":
        display = _concept_text(resource.get("code"), "FHIR Observation")
        value = _observation_value(resource)
        category_codes = {
            str(coding.get("code") or "")
            for category in resource.get("category") or [] for coding in _coding(category)
        }
        event_type = "vital" if "vital-signs" in category_codes else "lab"
        summary = f"{display}：{value}"
        confidence = 0.9 if resource.get("status") == "final" else 0.75
    elif resource_type == "MedicationRequest":
        display = _concept_text(resource.get("medicationCodeableConcept"), "FHIR MedicationRequest")
        summary = f"用药医嘱：{display}（status={resource.get('status', 'unknown')}）"
        event_type = "medication"
    elif resource_type == "Encounter":
        types = [_concept_text(x) for x in resource.get("type") or []]
        display = "、".join(types) or str((resource.get("class") or {}).get("display") or "医疗接触")
        class_code = str((resource.get("class") or {}).get("code") or "")
        event_type = "hospitalization" if class_code in {"IMP", "EMER"} else "consultation"
        summary = f"就诊：{display}（status={resource.get('status', 'unknown')}）"
    elif resource_type == "Procedure":
        display = _concept_text(resource.get("code"), "FHIR Procedure")
        summary = f"操作/治疗：{display}（status={resource.get('status', 'unknown')}）"
        event_type = "consultation"
    elif resource_type == "Immunization":
        display = _concept_text(resource.get("vaccineCode"), "FHIR Immunization")
        summary = f"疫苗接种：{display}（status={resource.get('status', 'unknown')}）"
        event_type = "medication"
    elif resource_type == "DiagnosticReport":
        display = _concept_text(resource.get("code"), "FHIR DiagnosticReport")
        value = str(resource.get("conclusion") or "")
        summary = f"检查报告：{display}" + (f"；{value}" if value else "")
        event_type = "lab"
    elif resource_type == "AllergyIntolerance":
        display = _concept_text(resource.get("code"), "FHIR AllergyIntolerance")
        summary = f"过敏记录：{display}"
        event_type = "assessment"
    elif resource_type == "CarePlan":
        display = _concept_text(resource.get("category", [{}])[0], "FHIR CarePlan")
        summary = f"照护计划：{display}（status={resource.get('status', 'unknown')}）"
        event_type = "consultation"
    else:  # DocumentReference
        display = _concept_text(resource.get("type"), "FHIR DocumentReference")
        value = _document_text(resource)
        summary = f"临床文档：{display}" + (f"；{value[:160]}" if value else "")
        event_type = "consultation"
        confidence = 0.7
    return {
        "event_id": f"fhir-{resource_type.lower()}-{resource_id}",
        "occurred_at": occurred_at,
        "event_type": event_type,
        "category": f"FHIR {resource_type}",
        "summary": summary[:500],
        "raw": _safe_raw(resource, display, value),
        "confidence": confidence,
        "source_resource": {"resource_type": resource_type, "resource_id": resource_id},
    }


def _date_only(value: str) -> date | None:
    try:
        return date.fromisoformat(str(value)[:10])
    except (TypeError, ValueError):
        return None


def _age(birth_date: str, as_of: str) -> int | None:
    born, reference = _date_only(birth_date), _date_only(as_of)
    if not born or not reference:
        return None
    return reference.year - born.year - ((reference.month, reference.day) < (born.month, born.day))


def import_fhir_source(source: str | Path, *, min_age: int | None = None,
                       limit: int | None = None, as_of: str | None = None) -> tuple[list[dict], dict]:
    """Convert FHIR resources into one canonical record per patient plus a report."""
    resources = load_fhir_resources(source)
    patients = {str(r.get("id")): r for r in resources if r.get("resourceType") == "Patient"}
    linked: dict[str, list[dict]] = defaultdict(list)
    unsupported = Counter()
    unlinked = Counter()
    for resource in resources:
        resource_type = str(resource.get("resourceType") or "unknown")
        if resource_type == "Patient":
            continue
        patient_id = _patient_id(resource)
        if resource_type not in SUPPORTED_EVENT_RESOURCES:
            unsupported[resource_type] += 1
            continue
        if not patient_id or patient_id not in patients:
            unlinked[resource_type] += 1
            continue
        linked[patient_id].append(resource)

    cases = []
    skipped_no_time = Counter()
    for patient_id, patient in sorted(patients.items()):
        events = []
        for resource in linked.get(patient_id, []):
            event = _event_from_resource(resource)
            if event is None:
                skipped_no_time[str(resource.get("resourceType") or "unknown")] += 1
            else:
                events.append(event)
        events.sort(key=lambda event: (event["occurred_at"], event["event_id"]))
        inferred_as_of = as_of or (max((e["occurred_at"] for e in events), default="")[:10]) \
            or str(patient.get("birthDate") or datetime.now().date())
        patient_age = _age(str(patient.get("birthDate") or ""), inferred_as_of)
        if min_age is not None and (patient_age is None or patient_age < min_age):
            continue
        conditions = []
        for resource in linked.get(patient_id, []):
            if resource.get("resourceType") != "Condition":
                continue
            status = _status_code(resource.get("clinicalStatus")) or "unknown"
            conditions.append({
                "display": _concept_text(resource.get("code")),
                "code": _first_code(resource.get("code")),
                "clinical_status": status,
                "resource_id": resource.get("id"),
            })
        cases.append({
            "schema_version": SCHEMA_VERSION,
            "source": {
                "format": "FHIR R4",
                "transport": "Bulk NDJSON" if Path(source).is_dir() or Path(source).suffix == ".ndjson"
                else "FHIR JSON/Bundle",
                "dataset": "Synthea/SMART sample" if "sample-bulk-fhir" in str(source) else "external FHIR",
            },
            "patient": {
                "id": patient_id,
                "gender": patient.get("gender") or "unknown",
                "birth_date": patient.get("birthDate"),
                "age": patient_age,
                "deceased": bool(patient.get("deceasedBoolean") or patient.get("deceasedDateTime")),
                "deceased_at": patient.get("deceasedDateTime"),
            },
            "reference_date": inferred_as_of,
            "events": events,
            "expected_facts": {"conditions": conditions},
        })
        if limit and len(cases) >= limit:
            break

    report = {
        "source": str(source),
        "resource_count": len(resources),
        "resource_types": dict(sorted(Counter(
            str(r.get("resourceType") or "unknown") for r in resources).items())),
        "patients_available": len(patients),
        "patients_exported": len(cases),
        "events_exported": sum(len(case["events"]) for case in cases),
        "unsupported_resources": dict(sorted(unsupported.items())),
        "unlinked_supported_resources": dict(sorted(unlinked.items())),
        "skipped_supported_without_time": dict(sorted(skipped_no_time.items())),
        "structured_direct_identifiers_exported": False,
        "clinical_free_text_may_contain_identifiers": any(
            r.get("resourceType") == "DocumentReference" for r in resources),
        "deidentification_notice": (
            "适配器会排除Patient姓名、地址、电话和identifier等结构化直接标识；"
            "DocumentReference等临床自由文本可能仍含标识，真实数据必须在导入前完成合规脱敏。"
        ),
    }
    return cases, report
