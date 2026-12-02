"""Train-only normalization and missingness-aware structured sequence encoding."""
from __future__ import annotations

import numpy as np

from .spec import SPEC, STATIC_FEATURES, TARGETS, TREATMENTS, VARIABLES

FEATURE_VARIANTS = ("base", "trend", "treatment", "combined")


def has_trends(variant):
    return variant in {"trend", "combined"}


def has_treatment(variant):
    return variant in {"treatment", "combined"}


def _known(events):
    return [e for e in events if e.get("time_since_admission_hours") is not None
            and e.get("available_since_admission_hours") is not None
            and 0 <= e["time_since_admission_hours"] <=
            e["available_since_admission_hours"] <= SPEC.history_hours]


def _action_step(event):
    return min(23, max(0, int(np.ceil(event["available_since_admission_hours"]))-1))


def _stats(values):
    if not values:
        return {"mean": 0.0, "std": 1.0, "count": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "std": max(float(a.std()), 1e-6), "count": len(a)}


def fit_normalizer(samples: list[dict], feature_variant: str = "base") -> dict:
    if feature_variant not in FEATURE_VARIANTS:
        raise ValueError("未知特征版本")
    train = [s for s in samples if s["split"] == "train"]
    if not train:
        raise ValueError("训练集为空")
    variable_stats = {name: _stats([e["value"] for s in train for e in _known(s["x_events"])
                                    if e["variable"] == name]) for name in VARIABLES}
    target_stats = {name: _stats([s["y"][j] for s in train if s["y_mask"][j]])
                    for j, name in enumerate(TARGETS)}
    empty = [name for name in TARGETS if not target_stats[name]["count"]]
    if empty:
        raise ValueError(f"训练集没有这些目标的真实标签：{empty}；请扩大队列")
    static_stats = {name: _stats([float(s["static"][name]) for s in train])
                    for name in STATIC_FEATURES}
    # Binary flags and admission counts can be constant in a small training set.
    # A new positive flag must remain order-one, not be divided by 1e-6.
    for stats in static_stats.values():
        stats["std"] = max(stats["std"], 1.0)
    result = {"fit_split": "train", "train_subject_ids": sorted(s["subject_id"] for s in train),
            "variables": variable_stats, "targets": target_stats, "static": static_stats,
            "fallback": "training target mean when no historical measurement"}
    if feature_variant != "base":
        result["feature_variant"] = feature_variant
    if has_treatment(feature_variant):
        from collections import defaultdict
        from .treatment import dose_key
        doses = defaultdict(list)
        for sample in train:
            if "treatment_context" not in sample:
                raise ValueError("治疗增强需要真实侧车，不能静默使用空剂量")
            bins = defaultdict(float)
            for event in _known(sample["a_events"]):
                detail = sample["treatment_context"]["emar_details"].get(str(event["source_id"]), {})
                key = dose_key(event, detail)
                if key:
                    bins[(key, _action_step(event))] += detail["dose"]
            for (key, _), amount in bins.items():
                doses[key].append(float(np.log1p(amount)))
        # Vocabulary and scale never inspect validation/test medication frequency.
        vocabulary = sorted((key for key in doses if len(doses[key]) >= 20),
                            key=lambda key: (-len(doses[key]), key))[:24]
        result["dose_features"] = {key: _stats(doses[key]) for key in vocabulary}
        for stats in result["dose_features"].values():
            stats["std"] = max(stats["std"], 1.0)
        result["treatment_limitations"] = "detail availability inherits parent eMAR; completed ICU fluid context only"
    return result


def encode_sample(sample: dict, normalizer: dict) -> dict[str, np.ndarray]:
    variant = normalizer.get("feature_variant", "base")
    n_steps = int(SPEC.history_hours / SPEC.bin_hours)
    sequence = np.zeros((n_steps, len(VARIABLES), 4), dtype=np.float32)
    actions = np.zeros((n_steps, len(TREATMENTS)), dtype=np.float32)
    baseline = np.zeros(len(TARGETS), dtype=np.float32)
    last_mask = np.zeros(len(TARGETS), dtype=np.float32)
    last_values = np.zeros(len(TARGETS), dtype=np.float32)
    trends = np.zeros((n_steps, len(VARIABLES), 4), dtype=np.float32)
    for i, variable in enumerate(VARIABLES):
        events = sorted([e for e in _known(sample["x_events"]) if e["variable"] == variable],
                        key=lambda e: (e["available_since_admission_hours"],
                                       e["time_since_admission_hours"], str(e["source_id"])))
        latest = None
        cursor = 0
        stats = normalizer["variables"][variable]
        for step in range(n_steps):
            end = (step + 1) * SPEC.bin_hours
            newly_known = []
            while cursor < len(events) and events[cursor]["available_since_admission_hours"] <= end:
                event = events[cursor]
                if event["time_since_admission_hours"] <= end:
                    newly_known.append(event)
                cursor += 1
            if newly_known:
                known = newly_known + ([latest] if latest else [])
                latest = max(known, key=lambda e: (e["time_since_admission_hours"],
                                                  e["available_since_admission_hours"], str(e["source_id"])))
            # Forward fill in causal order; training mean before the first observation.
            value = (latest["value"] - stats["mean"]) / stats["std"] if latest else 0.0
            gap = (end - latest["time_since_admission_hours"]) / SPEC.history_hours if latest else 1.0
            sequence[step, i] = [value, float(bool(newly_known)), np.log1p(len(newly_known)), gap]
            if has_trends(variant):
                # Only observations available at this step, dated in its last 6h.
                window = [e for e in events[:cursor] if end-6 <= e["time_since_admission_hours"] <= end]
                distinct = {}
                for event in window:
                    distinct[event["time_since_admission_hours"]] = event["value"]
                if len(distinct) >= 2:
                    times = np.array(sorted(distinct), dtype=np.float64)
                    values = np.array([distinct[t] for t in times]) / stats["std"]
                    centered = times-times.mean()
                    slope = np.dot(centered, values-values.mean())/np.dot(centered, centered)
                    trends[step, i] = [slope*6, np.ptp(values), values.std(), 1.0]
        if variable in TARGETS:
            j = TARGETS.index(variable)
            target_stats = normalizer["targets"][variable]
            base = latest["value"] if latest else target_stats["mean"]
            baseline[j] = (base - target_stats["mean"]) / target_stats["std"]
            last_values[j] = base
            last_mask[j] = float(latest is not None)

    for event in _known(sample["a_events"]):
        step = min(n_steps - 1, max(0, int(np.ceil(event["available_since_admission_hours"] / SPEC.bin_hours)) - 1))
        actions[step, TREATMENTS.index(event["category"])] += 1
    actions = np.log1p(actions)
    if has_treatment(variant):
        actions = np.concatenate([actions, _enhanced_actions(sample, normalizer)], axis=1)
    static = np.array([(sample["static"][key] - normalizer["static"][key]["mean"]) /
                       normalizer["static"][key]["std"] for key in STATIC_FEATURES], dtype=np.float32)
    y = np.array([((sample["y"][j] - normalizer["targets"][name]["mean"]) /
                   normalizer["targets"][name]["std"]) if sample["y_mask"][j] else 0.0
                  for j, name in enumerate(TARGETS)], dtype=np.float32)
    sequence = sequence.reshape(n_steps, -1)
    if has_trends(variant):
        sequence = np.concatenate([sequence, trends.reshape(n_steps, -1)], axis=1)
    return {"sequence": sequence, "actions": actions, "static": static,
            "baseline": baseline, "last_mask": last_mask, "last_values": last_values,
            "y": y, "mask": np.array(sample["y_mask"], dtype=np.float32)}


def _enhanced_actions(sample, normalizer):
    from .treatment import FLUID_TYPES, dose_key, route_group
    if "treatment_context" not in sample:
        raise ValueError("该模型需要治疗侧车")
    context = sample["treatment_context"]
    vocabulary = list(normalizer["dose_features"])
    # Per category: causal recency, seen flag, and missing-dose count.
    recency = np.ones((24, len(TREATMENTS)), dtype=np.float32)
    seen = np.zeros_like(recency)
    missing = np.zeros_like(recency)
    routes = np.zeros((24, 4), dtype=np.float32)
    doses = np.zeros((24, len(vocabulary)), dtype=np.float32)
    dose_seen = np.zeros_like(doses)
    for event in _known(sample["a_events"]):
        step = _action_step(event)
        category = TREATMENTS.index(event["category"])
        # Late-entered older administration must not replace a newer known one.
        age = np.array([(hour+1-event["time_since_admission_hours"])/24 for hour in range(step, 24)])
        recency[step:, category] = np.minimum(recency[step:, category], age)
        seen[step:, category] = 1
        if event["source_table"] != "hosp/emar.csv":
            continue
        detail = context["emar_details"].get(str(event["source_id"]), {})
        missing[step, category] += detail.get("dose") is None
        routes[step, ["iv", "enteral", "other_known", "unknown"].index(route_group(detail.get("route")))] += 1
        key = dose_key(event, detail)
        if key in vocabulary:
            j = vocabulary.index(key)
            doses[step, j] += detail["dose"]
            dose_seen[step, j] = 1
    for j, key in enumerate(vocabulary):
        stats = normalizer["dose_features"][key]
        doses[:, j] = np.where(dose_seen[:, j],
                                (np.log1p(doses[:, j])-stats["mean"])/stats["std"], 0)
    fluids = np.zeros((24, len(FLUID_TYPES)), dtype=np.float32)
    fluid_seen = np.zeros_like(fluids)
    for event in _known(context.get("fluids", [])):
        step, j = _action_step(event), FLUID_TYPES.index(event["type"])
        fluids[step, j] += event["amount_ml"]
        fluid_seen[step, j] = 1
    return np.concatenate([recency, seen, np.log1p(missing), np.log1p(routes), doses,
                           dose_seen, np.log1p(fluids/100), fluid_seen], axis=1)


def encode_dataset(samples: list[dict], normalizer: dict) -> dict[str, np.ndarray]:
    encoded = [encode_sample(s, normalizer) for s in samples]
    return {key: np.stack([s[key] for s in encoded]) for key in encoded[0]}


def unnormalize(values: np.ndarray, normalizer: dict) -> np.ndarray:
    mean = np.array([normalizer["targets"][t]["mean"] for t in TARGETS])
    std = np.array([normalizer["targets"][t]["std"] for t in TARGETS])
    return values * std + mean
