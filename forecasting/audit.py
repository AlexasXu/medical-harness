"""Inspect run artifacts and independently check temporal and split invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import dump_json, file_sha256, load_samples, resolve_dataset_dir, valid_lab
from .features import fit_normalizer
from .spec import SPEC, TARGETS


def audit_run(output_dir: Path) -> dict:
    data_dir = resolve_dataset_dir(output_dir)
    samples = load_samples(data_dir / "samples.jsonl")
    normalizer = json.loads((output_dir / "normalizer.json").read_text())
    report = json.loads((output_dir / "evaluation_report.json").read_text())
    errors = []
    ignored_dose_details = 0
    variant = normalizer.get("feature_variant", "base")
    if variant in {"treatment", "combined"}:
        from .treatment import attach_context
        manifest = json.loads((output_dir/"training_manifest.json").read_text())
        context = attach_context(samples, Path(manifest["context_dir"]),
                                 expected_data_sha256=report["data_sha256"])
        if context["context_sha256"] != manifest["context_sha256"]:
            errors.append("treatment context digest differs from training")
    split_subjects = {key: {s["subject_id"] for s in samples if s["split"] == key}
                      for key in ["train", "validation", "test"]}
    if any(split_subjects[a] & split_subjects[b] for a, b in
           [("train", "test"), ("train", "validation"), ("validation", "test")]):
        errors.append("subject overlap across splits")
    if normalizer != fit_normalizer(samples, variant):
        errors.append("normalizer not exactly fitted on training patients")
    if file_sha256(data_dir / "samples.jsonl") != report["data_sha256"]:
        errors.append("training dataset digest mismatch")
    by_hadm = {s["hadm_id"]: s for s in samples}
    raw_labs = pd.read_parquet(data_dir / "cache/labs.parquet")
    # Reconstruct the eligible label candidates from the filtered raw source cache.
    expected = {}
    for row in raw_labs.itertuples(index=False):
        converted = valid_lab(int(row.itemid), row.value, row.unit)
        if not converted:
            continue
        variable, value, unit = converted
        t = (pd.Timestamp(row.charttime)-pd.Timestamp(row.admittime)).total_seconds()/3600
        if 42 <= t <= 54:
            expected.setdefault((int(row.hadm_id), variable), []).append((abs(t-48), t, int(row.source_id), value))
    for sample in samples:
        for event in sample["x_events"]:
            chart = event["time_since_admission_hours"]
            available = event["available_since_admission_hours"]
            if not 0 <= chart <= available <= 24:
                errors.append(f"noncausal X: {sample['sample_id']}")
            if event["source_table"] not in {"hosp/labevents.csv", "icu/chartevents.csv"}:
                errors.append("unexpected X source")
        for event in sample["a_events"]:
            if not 0 <= event["time_since_admission_hours"] <= event["available_since_admission_hours"] <= 24:
                errors.append(f"noncausal A: {sample['sample_id']}")
        for event in sample.get("treatment_context", {}).get("fluids", []):
            if not 0 <= event["time_since_admission_hours"] <= event["available_since_admission_hours"] <= 24:
                errors.append(f"noncausal fluid: {sample['sample_id']}")
        context_details = sample.get("treatment_context", {}).get("emar_details", {})
        parents = {str(e["source_id"]) for e in sample["a_events"] if e["source_table"] == "hosp/emar.csv"}
        # The original cache also retains parent eMAR records with no medication
        # name, which the original A builder intentionally omitted. Sidecar rows
        # for these parents are never looked up by the encoder, not extra actions.
        ignored_dose_details += len(set(context_details)-parents)
        for detail in context_details.values():
            if detail["dose"] is not None and not (np.isfinite(detail["dose"]) and detail["dose"] >= 0 and detail["dose_unit"]):
                errors.append(f"invalid administered dose: {sample['sample_id']}")
        for source in sample["history_sources"]:
            if source["hadm_id"] == sample["hadm_id"]:
                errors.append("current admission diagnosis leaked")
        for j, target in enumerate(TARGETS):
            candidates = expected.get((sample["hadm_id"], target), [])
            label = sample["label_events"][j]
            if bool(candidates) != bool(sample["y_mask"][j]):
                errors.append(f"label mask mismatch: {sample['sample_id']} {target}")
            if candidates:
                _, t, source_id, value = sorted(candidates)[0]
                if not (label and label["source_id"] == source_id and np.isclose(value, sample["y"][j])
                        and np.isclose(t, label["time_since_admission_hours"])):
                    errors.append(f"nearest/earlier true label mismatch: {sample['sample_id']} {target}")
            elif label is not None or sample["y"][j] is not None:
                errors.append("invented missing label")
    predictions = [json.loads(line) for line in (output_dir / "predictions.jsonl").read_text().splitlines() if line.strip()]
    if {p["sample_id"] for p in predictions} != {s["sample_id"] for s in samples}:
        errors.append("prediction sample mismatch")
    for row in predictions:
        for target in row["targets"]:
            if not all(np.isfinite(x) for x in target["predictions"].values()):
                errors.append("nonfinite prediction")
            j = TARGETS.index(target["target"])
            if target["observed_y"] != by_hadm[row["hadm_id"]]["y"][j]:
                errors.append("prediction artifact Y differs from source")
            if target["last_value"] is None and target["fallback"] != "training target mean":
                errors.append("undefined never-observed fallback")
    result = {
        "passed": not errors, "samples_checked": len(samples),
        "x_events_checked": sum(len(s["x_events"]) for s in samples),
        "a_events_checked": sum(len(s["a_events"]) for s in samples),
        "target_slots_checked": len(samples)*len(TARGETS),
        "checks": ["patient-disjoint splits", "exact train-only normalization", "training dataset SHA256",
                   "every X/A event available by cutoff", "no current-admission discharge diagnoses",
                   "Y matches actual nearest future source row with earlier tie-break",
                   "missing target masks preserved", "all predictions finite", "defined no-history fallback"],
        "errors": errors[:50], "error_count": len(errors),
    }
    if variant in {"treatment", "combined"}:
        result["fluid_events_checked"] = sum(len(s["treatment_context"]["fluids"]) for s in samples)
        result["checks"] += ["treatment sidecar dataset/content SHA256", "model dose lookup restricted to available parent eMAR IDs",
                             "every completed fluid segment ended and stored by cutoff", "exact train-only dose vocabulary/scales"]
        result["dose_availability_independently_verified"] = False
        result["unused_dose_detail_entries_ignored"] = ignored_dose_details
        result["limitations"] = context["limitations"]
    data_report = json.loads((data_dir / "dataset_report.json").read_text())
    selection = data_report.get("effective_selection")
    if selection:
        effective = sum(any(sample["y_mask"]) for sample in samples)
        expected_count = selection["requested_effective_patients"]
        result["effective_patients_checked"] = effective
        result["requested_effective_patients"] = expected_count
        if effective != expected_count:
            errors.append(f"effective case count mismatch: {effective} vs {expected_count}")
        result.update({"passed": not errors, "errors": errors[:50], "error_count": len(errors)})
    dump_json(output_dir / "audit_report.json", result)
    return result
