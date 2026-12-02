"""Validation-only error slices; thresholds fitted on training changes, not clinical cutoffs."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .dataset import dump_json, resolve_dataset_dir
from .spec import TARGETS, UNITS


def read_prediction_rows(directory, split):
    result = {}
    with (directory/"predictions.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == split:
                result[row["sample_id"]] = row
    return result


def fit_change_thresholds(training_rows, normalizer):
    thresholds = {}
    for target in TARGETS:
        changes = [abs(t["observed_y"]-t["last_value"]) for row in training_rows.values()
                   for t in row["targets"] if t["target"] == target and t["y_mask"] and t["has_history"]]
        thresholds[target] = max(float(np.median(changes)) if changes else 0.0,
                                 normalizer["targets"][target]["std"]*.1)
    return thresholds


def change_class(delta, threshold):
    return "up" if delta > threshold else "down" if delta < -threshold else "stable"


def _slice_metrics(rows, model, threshold):
    if not rows:
        return {"n": 0, "mae": None, "bias": None, "direction_accuracy": None,
                "balanced_direction_accuracy": None, "change_amplitude_ratio": None}
    errors = [r["predictions"][model]-r["observed_y"] for r in rows]
    seen = [r for r in rows if r["has_history"]]
    true_classes = [change_class(r["observed_y"]-r["last_value"], threshold) for r in seen]
    pred_classes = [change_class(r["predictions"][model]-r["last_value"], threshold) for r in seen]
    counts = Counter(true_classes)
    correct = Counter(t for t, p in zip(true_classes, pred_classes) if t == p)
    true_amplitude = sum(abs(r["observed_y"]-r["last_value"]) for r in seen)
    pred_amplitude = sum(abs(r["predictions"][model]-r["last_value"]) for r in seen)
    return {"n": len(rows), "mae": float(np.abs(errors).mean()), "bias": float(np.mean(errors)),
            "direction_n": len(seen), "direction_accuracy": sum(correct.values())/len(seen) if seen else None,
            "balanced_direction_accuracy": float(np.mean([correct[c]/n for c, n in counts.items()])) if counts else None,
            "direction_support": dict(counts),
            "change_amplitude_ratio": pred_amplitude/true_amplitude if true_amplitude else None}


def diagnose_run(directory: Path):
    normalizer = json.loads((directory/"normalizer.json").read_text())
    train = read_prediction_rows(directory, "train")
    thresholds = fit_change_thresholds(train, normalizer)
    del train
    rows = read_prediction_rows(directory, "validation")
    histories = {}
    with (resolve_dataset_dir(directory)/"samples.jsonl").open() as f:
        for line in f:
            sample = json.loads(line)
            if sample["sample_id"] in rows:
                histories[sample["sample_id"]] = {
                    target: len({e["time_since_admission_hours"] for e in sample["x_events"]
                                 if e["variable"] == target}) for target in TARGETS}
    first = next(iter(rows.values()))
    models = list(first["targets"][0]["predictions"])
    focus_model = next((m for m in ["transformer_xa", "gru_xa", "transformer_x", "gru_x"] if m in models), None)
    targets, worst = {}, {}
    for target in TARGETS:
        labels = []
        for sample_id, row in rows.items():
            label = next(t for t in row["targets"] if t["target"] == target)
            if label["y_mask"]:
                labels.append({**label, "sample_id": sample_id, "subject_id": row["subject_id"],
                               "history_count": histories[sample_id][target]})
        threshold = thresholds[target]
        slices = {"all": labels,
                  "no_history": [r for r in labels if r["history_count"] == 0],
                  "sparse_history_1_2": [r for r in labels if 1 <= r["history_count"] <= 2],
                  "dense_history_3_plus": [r for r in labels if r["history_count"] >= 3]}
        for direction in ["up", "down", "stable"]:
            slices[direction] = [r for r in labels if r["has_history"] and
                                 change_class(r["observed_y"]-r["last_value"], threshold) == direction]
        targets[target] = {"unit": UNITS[target], "change_threshold": threshold,
                           "slices": {name: {m: _slice_metrics(group, m, threshold) for m in models}
                                      for name, group in slices.items()}}
        if focus_model:
            ranked = sorted(labels, key=lambda r: (-abs(r["predictions"][focus_model]-r["observed_y"]), r["sample_id"]))[:10]
            worst[target] = [{"sample_id": r["sample_id"], "last_value": r["last_value"],
                              "observed_y": r["observed_y"], "prediction": r["predictions"][focus_model],
                              "absolute_error": abs(r["predictions"][focus_model]-r["observed_y"]),
                              "history_count": r["history_count"]} for r in ranked]
    result = {"split": "validation", "patients": len(rows), "targets": targets, "focus_model": focus_model,
              "threshold_fit_split": "train", "threshold_rule": "max(median absolute training change, 0.1 * training target std)",
              "interpretation": "data-driven change slices, not clinical abnormality/diagnostic thresholds; direction unavailable without history",
              "case_selection": "top 10 absolute validation errors per target, deterministic ties; not representative performance",
              "worst_cases": worst}
    dump_json(directory/"diagnostic_report.json", result)
    return result


def paired_bootstrap(reference_rows, candidate_rows, normalizer, model="gru_xa", repeats=1000, seed=20261020,
                     reference_model=None):
    """Paired patient bootstrap of macro-MAE difference, candidate minus reference."""
    if set(reference_rows) != set(candidate_rows):
        raise ValueError("配对比较要求完全相同的验证病例")
    keys = sorted(reference_rows)
    old, new, masks, subjects = [], [], [], []
    for key in keys:
        a, b = reference_rows[key], candidate_rows[key]
        if a["subject_id"] != b["subject_id"] or a["split"] != b["split"]:
            raise ValueError("患者或集合发生变化")
        subjects.append(a["subject_id"])
        old_row, new_row, mask = [], [], []
        for ta, tb in zip(a["targets"], b["targets"]):
            if any(ta[k] != tb[k] for k in ["target", "unit", "y_mask", "observed_y"]):
                raise ValueError("配对标签或单位发生变化")
            observed = bool(ta["y_mask"])
            std = normalizer["targets"][ta["target"]]["std"]
            old_row.append(abs(ta["predictions"][reference_model or model]-ta["observed_y"])/std if observed else 0)
            new_row.append(abs(tb["predictions"][model]-tb["observed_y"])/std if observed else 0)
            mask.append(observed)
        old.append(old_row); new.append(new_row); masks.append(mask)
    if len(subjects) != len(set(subjects)):
        raise ValueError("当前bootstrap要求每位患者一个样本，不能把同一患者当独立样本")
    delta = np.array(new)-np.array(old)
    masks = np.array(masks)
    valid = masks.any(axis=1)
    delta, masks = delta[valid], masks[valid]
    def metric(indices):
        counts = masks[indices].sum(axis=0)
        return float(np.mean(delta[indices].sum(axis=0)[counts > 0]/counts[counts > 0]))
    if not len(delta):
        raise ValueError("没有配对真实标签")
    rng = np.random.default_rng(seed)
    draws = [metric(rng.integers(0, len(delta), len(delta))) for _ in range(repeats)]
    return {"effective_patients": int(valid.sum()), "candidate_minus_reference": metric(np.arange(len(delta))),
            "ci95": np.quantile(draws, [.025, .975]).tolist(), "bootstrap_repeats": repeats,
            "interpretation": "paired patient bootstrap on fixed validation set; negative favors candidate; not an independent confirmation set"}
