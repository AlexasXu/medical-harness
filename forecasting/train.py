"""Patient-disjoint local training, baselines, treatment ablation and evaluation."""
from __future__ import annotations

import copy
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import dump_json, file_sha256, load_samples, resolve_dataset_dir
from .features import encode_dataset, fit_normalizer, unnormalize
from .model import build_model, masked_huber
from .spec import SPEC, TARGETS, UNITS


def _linear_features(encoded, include_actions=False):
    parts = [encoded["sequence"][:, -1], encoded["sequence"].mean(axis=1),
             encoded["static"], encoded["baseline"], encoded["last_mask"]]
    if include_actions:
        parts.append(encoded["actions"].sum(axis=1))
    return np.concatenate(parts + [np.ones((len(encoded["static"]), 1))], axis=1)


def _fit_ridge(encoded, train_idx, include_actions=False):
    x = _linear_features(encoded, include_actions)
    prediction = encoded["baseline"].astype(np.float64).copy()
    weights = []
    for j in range(len(TARGETS)):
        idx = train_idx[encoded["mask"][train_idx, j] > 0]
        target = encoded["y"][idx, j] - encoded["baseline"][idx, j]
        regularizer = np.eye(x.shape[1]) * 20.0
        regularizer[-1, -1] = 1e-6
        coef = np.linalg.solve(x[idx].T @ x[idx] + regularizer, x[idx].T @ target)
        prediction[:, j] += x @ coef
        weights.append(coef.tolist())
    return prediction, weights


def _metric_row(pred, truth, mask, baseline, has_last, std):
    count = int(mask.sum())
    if count == 0:
        return {"n": 0, "mae": None, "rmse": None, "bias": None,
                "normalized_mae": None, "delta_mae": None}
    error = pred[mask] - truth[mask]
    delta_idx = mask & has_last
    # Algebraically equal to future-value error, reported explicitly for observed-last cases.
    delta_error = ((pred[delta_idx] - baseline[delta_idx]) -
                   (truth[delta_idx] - baseline[delta_idx]))
    return {"n": count, "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error ** 2).mean())), "bias": float(error.mean()),
            "normalized_mae": float(np.abs(error).mean() / std),
            "delta_mae": float(np.abs(delta_error).mean()) if len(delta_error) else None}


def evaluate_predictions(predictions, encoded, idx, normalizer):
    truth = unnormalize(encoded["y"], normalizer)
    baseline = unnormalize(encoded["baseline"], normalizer)
    result = {}
    for name, pred_z in predictions.items():
        pred = unnormalize(pred_z, normalizer)
        per_target = {}
        for j, target in enumerate(TARGETS):
            mask = encoded["mask"][idx, j].astype(bool)
            seen = encoded["last_mask"][idx, j].astype(bool)
            std = normalizer["targets"][target]["std"]
            def metrics(selected):
                return _metric_row(pred[idx, j], truth[idx, j], selected,
                                   baseline[idx, j], seen, std)
            row = metrics(mask)
            row["unit"] = UNITS[target]
            row["with_history"] = metrics(mask & seen)
            row["no_history"] = metrics(mask & ~seen)
            row["mean_absolute_predicted_change"] = (float(np.abs(pred[idx, j][mask & seen] - baseline[idx, j][mask & seen]).mean())
                                                       if (mask & seen).any() else None)
            row["mean_absolute_true_change"] = (float(np.abs(truth[idx, j][mask & seen] - baseline[idx, j][mask & seen]).mean())
                                                  if (mask & seen).any() else None)
            per_target[target] = row
        normalized = [r["normalized_mae"] for r in per_target.values() if r["n"]]
        result[name] = {"macro_normalized_mae": float(np.mean(normalized)) if normalized else None,
                        "targets": per_target}
    return result


def _fit_neural(encoded, train_idx, val_idx, use_actions: bool, epochs: int, output_dir: Path,
                num_layers: int = 1, training_seed: int = SPEC.seed,
                backbone: str = "gru", attention_heads: int = 4):
    random.seed(training_seed)
    np.random.seed(training_seed)
    torch.manual_seed(training_seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = build_model(backbone, use_actions=use_actions, num_layers=num_layers,
                         sequence_size=encoded["sequence"].shape[-1], action_size=encoded["actions"].shape[-1],
                         attention_heads=attention_heads)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    tensors = {k: torch.from_numpy(v).float() for k, v in encoded.items()}
    supervised = train_idx[encoded["mask"][train_idx].sum(axis=1) > 0]
    val = val_idx[encoded["mask"][val_idx].sum(axis=1) > 0]
    if len(supervised) < 10 or not len(val):
        raise ValueError("训练/验证标签不足；请扩大队列")
    def forward(idx):
        return model(*[tensors[k][idx] for k in ["sequence", "actions", "static", "baseline", "last_mask"]])
    def validation_loss():
        weighted = 0.0
        labels = 0
        with torch.no_grad():
            for start in range(0, len(val), 512):
                batch = val[start:start+512]
                count = int(tensors["mask"][batch].sum())
                weighted += float(masked_huber(forward(batch), tensors["y"][batch], tensors["mask"][batch])) * count
                labels += count
        return weighted / max(labels, 1)
    model.eval()
    initial = validation_loss()
    best_loss, best_epoch = initial, 0
    best = copy.deepcopy(model.state_dict())
    history = [{"epoch": 0, "validation_loss": initial, "training_loss": None}]
    generator = np.random.default_rng(training_seed)
    stale = 0
    name = backbone + ("_xa" if use_actions else "_x")
    for epoch in range(1, epochs + 1):
        model.train()
        order = generator.permutation(supervised)
        train_total = 0.0; train_labels = 0
        for start in range(0, len(order), 64):
            batch = order[start:start+64]
            optim.zero_grad()
            loss = masked_huber(forward(batch), tensors["y"][batch], tensors["mask"][batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            labels = int(tensors["mask"][batch].sum())
            train_total += float(loss.detach()) * labels
            train_labels += labels
        model.eval()
        val_loss = validation_loss()
        history.append({"epoch": epoch, "training_loss": train_total/max(train_labels, 1),
                        "validation_loss": val_loss})
        if val_loss < best_loss - 1e-6:
            best_loss, best_epoch = val_loss, epoch
            best = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(f"[train] {name} layers={num_layers} epoch={epoch} val={val_loss:.5f} best={best_epoch}", flush=True)
        if stale >= 12:
            break
    model.load_state_dict(best)
    checkpoint = {"state_dict": best, "use_actions": use_actions, "hidden_size": model.hidden_size,
                  "num_layers": num_layers, "best_epoch": best_epoch, "task_version": SPEC.version,
                  "sequence_size": model.sequence_size, "action_size": model.action_size,
                  "training_seed": training_seed, "backbone": backbone,
                  "normalizer_sha256": file_sha256(output_dir/"normalizer.json")}
    if backbone == "transformer":
        checkpoint.update({"attention_heads": model.attention_heads,
                           "feedforward_size": model.feedforward_size, "dropout": model.dropout,
                           "prediction_targets": TARGETS, "pooling": "last_history_token",
                           "position_encoding": "sinusoidal", "norm_first": True})
    torch.save(checkpoint, output_dir / f"{name}.pt")
    model.eval()
    with torch.no_grad():
        prediction = np.concatenate([
            forward(np.arange(start, min(start+512, len(encoded["static"])))).numpy()
            for start in range(0, len(encoded["static"]), 512)])
    metadata = {"best_epoch": best_epoch, "best_validation_loss": best_loss,
                         "num_layers": num_layers, "hidden_size": model.hidden_size, "dropout": 0.0,
                         "history": history, "parameters": sum(p.numel() for p in model.parameters()),
                         "backbone": backbone}
    if backbone == "transformer":
        metadata.update({"attention_heads": attention_heads, "feedforward_size": model.feedforward_size,
                         "independent_prediction_heads": len(TARGETS), "head_hidden_size": model.hidden_size//2})
    return prediction, metadata


def _fit_gru(encoded, train_idx, val_idx, use_actions, epochs, output_dir,
             num_layers=1, training_seed=SPEC.seed):
    """Backward-compatible internal entry point for older experiments."""
    return _fit_neural(encoded, train_idx, val_idx, use_actions, epochs, output_dir,
                       num_layers, training_seed)


def train_and_evaluate(output_dir: Path, epochs: int = 50, num_layers: int = 1,
                       dataset_dir: Path = None, feature_variant: str = "base",
                       context_dir: Path = None, training_seed: int = SPEC.seed,
                       models=None, validation_only: bool = False,
                       feature_cache_dir: Path = None, backbone: str = "gru",
                       attention_heads: int = 4) -> dict:
    started = time.monotonic()
    if num_layers < 1:
        raise ValueError("层数必须至少为1")
    if backbone not in {"gru", "transformer"}:
        raise ValueError("不支持的模型主干")
    if backbone == "transformer" and (attention_heads < 1 or 48 % attention_heads):
        raise ValueError("48维Transformer需能被注意力头数整除")
    model_names = [backbone+"_x", backbone+"_xa"]
    if models and not set(models) <= set(model_names):
        raise ValueError("--models与--backbone不匹配")
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = resolve_dataset_dir(dataset_dir or output_dir)
    data_digest = file_sha256(data_dir / "samples.jsonl")
    manifest = {"dataset_dir": str(data_dir.resolve()), "data_sha256": data_digest,
                "num_layers": num_layers, "hidden_size": 48, "dropout": 0.0,
                "batch_size": 64, "learning_rate": 0.001, "weight_decay": 0.01,
                "max_epochs": epochs, "early_stop_patience": 12,
                "seed": SPEC.seed, "task_version": SPEC.version}
    from .features import has_treatment
    if feature_variant != "base" or context_dir or training_seed != SPEC.seed or models:
        manifest.update({"feature_variant": feature_variant, "training_seed": training_seed,
                         "models": models or model_names})
    if backbone != "gru":
        manifest.update({"backbone": backbone, "attention_heads": attention_heads,
                         "feedforward_size": 96, "independent_prediction_heads": len(TARGETS),
                         "prediction_targets": TARGETS, "pooling": "last_history_token",
                         "position_encoding": "sinusoidal", "norm_first": True})
    if has_treatment(feature_variant):
        if context_dir is None:
            raise ValueError("治疗增强必须提供 --context-dir")
        manifest["context_dir"] = str(context_dir.resolve())
        manifest["context_sha256"] = file_sha256(context_dir/"treatment_context.jsonl")
    if validation_only:
        manifest["validation_only"] = True
    manifest_path = output_dir / "training_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError("该训练目录的层数/数据/超参数已不同，请使用新的输出目录以保留原实验")
    dump_json(manifest_path, manifest)
    print("[features] loading structured cases and fitting training-only normalization…", flush=True)
    samples = load_samples(data_dir / "samples.jsonl")
    if has_treatment(feature_variant):
        from .treatment import attach_context
        attach_context(samples, context_dir, expected_data_sha256=data_digest)
    normalizer = fit_normalizer(samples, feature_variant)
    dump_json(output_dir / "normalizer.json", normalizer)
    print(f"[features] encoding {len(samples)} histories…", flush=True)
    if feature_cache_dir:
        feature_cache_dir.mkdir(parents=True, exist_ok=True)
        signature = {"data_sha256": data_digest, "normalizer": normalizer,
                     "context_sha256": manifest.get("context_sha256"), "encoder_version": "v2.1"}
        cache_digest = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
        cache_path = feature_cache_dir/f"{cache_digest}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as stored:
                encoded = {key: stored[key] for key in stored.files}
            print("[features] reused digest-keyed feature cache", flush=True)
        else:
            encoded = encode_dataset(samples, normalizer)
            temporary_cache = cache_path.with_suffix(".tmp.npz")
            np.savez(temporary_cache, **encoded)
            temporary_cache.replace(cache_path)
    else:
        encoded = encode_dataset(samples, normalizer)
    idx = {split: np.array([i for i, s in enumerate(samples) if s["split"] == split], dtype=np.int64)
           for split in ["train", "validation", "test"]}
    for split in idx:
        if not len(idx[split]):
            raise ValueError(f"{split}为空；请扩大队列")
    predictions = {"train_mean": np.zeros_like(encoded["y"]),
                   "last_value": encoded["baseline"].copy()}
    predictions["ridge_x"], ridge_weights = _fit_ridge(encoded, idx["train"])
    dump_json(output_dir / "ridge_x.json", {"weights": ridge_weights, "l2": 20.0})
    training = {}
    for use_actions in [False, True]:
        name = backbone + ("_xa" if use_actions else "_x")
        if models and name not in models:
            continue
        predictions[name], training[name] = _fit_neural(encoded, idx["train"], idx["validation"], use_actions, epochs, output_dir,
                                                        num_layers=num_layers, training_seed=training_seed,
                                                        backbone=backbone, attention_heads=attention_heads)
    evaluations = {split: evaluate_predictions(predictions, encoded, idx[split], normalizer)
                   for split in (["validation"] if validation_only else ["validation", "test"])}
    split_subjects = {split: set(samples[i]["subject_id"] for i in values) for split, values in idx.items()}
    overlap = any(split_subjects[a] & split_subjects[b]
                  for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")])
    if overlap:
        raise AssertionError("患者跨集合泄漏")
    report = {
        "experiment": SPEC.version, "task": SPEC.to_dict(), "seed": SPEC.seed,
        "architecture": (f"shared Transformer encoder with four independent residual prediction heads; layers={num_layers}, hidden=48"
                         if backbone == "transformer" else
                         f"hourly missingness-aware residual GRU, layers={num_layers}, hidden=48; independent X vs X+A"),
        "backbone": backbone,
        "num_layers": num_layers, "hidden_size": 48, "dropout": 0.0,
        "feature_variant": feature_variant, "training_seed": training_seed,
        "test_metrics_withheld": validation_only,
        "sequence_size": encoded["sequence"].shape[-1], "action_size": encoded["actions"].shape[-1],
        "split_patients": {k: len(v) for k, v in split_subjects.items()},
        "split_effective_patients": {
            split: sum(any(samples[i]["y_mask"]) for i in values) for split, values in idx.items()},
        "patient_overlap": False, "normalization_fit_split": "train",
        "target_units": {t: UNITS[t] for t in TARGETS}, "training": training,
        "evaluation": evaluations, "selection": "best validation masked Huber checkpoint including epoch0 baseline",
        "elapsed_seconds": time.monotonic()-started,
        "data_sha256": data_digest,
        "treatment_interpretation": "predictive association ablation, not treatment causal effect",
        "missing_y": "excluded per target from loss and metrics; all-no-label samples kept in coverage",
        "delta_note": "Delta MAE equals future-value MAE on cases with observed last value; predicted/true change magnitude is also reported.",
    }
    if backbone == "transformer":
        report.update({"attention_heads": attention_heads, "feedforward_size": 96,
                       "independent_prediction_heads": len(TARGETS), "prediction_targets": TARGETS,
                       "attention_scope": "bidirectional only within known input history; no future tokens",
                       "pooling": "last_history_token", "norm_first": True})
    # Save honest test-only comparison; model selection must never inspect test errors.
    dump_json(output_dir / "evaluation_report.json", report)
    pred_real = {name: unnormalize(values, normalizer) for name, values in predictions.items()}
    path = output_dir / "predictions.jsonl"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as f:
        for i, sample in enumerate(samples):
            labels = []
            for j, target in enumerate(TARGETS):
                known = bool(encoded["last_mask"][i, j])
                labels.append({
                    "target": target, "unit": UNITS[target],
                    "last_value": float(encoded["last_values"][i, j]) if known else None,
                    "has_history": known, "fallback": None if known else "training target mean",
                    "observed_y": sample["y"][j], "y_mask": sample["y_mask"][j],
                    "label_time_hours": sample["label_events"][j]["time_since_admission_hours"] if sample["y_mask"][j] else None,
                    "predictions": {name: float(values[i, j]) for name, values in pred_real.items()},
                })
            f.write(json.dumps({"sample_id": sample["sample_id"], "subject_id": sample["subject_id"],
                                "hadm_id": sample["hadm_id"], "split": sample["split"],
                                "targets": labels}, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)
    dump_json(output_dir / "training_history.json", training)
    print(f"[done] trained/evaluated {len(samples)} samples in {report['elapsed_seconds']:.1f}s", flush=True)
    display_split = "validation" if validation_only else "test"
    for name, metrics in report["evaluation"][display_split].items():
        print(f"[{display_split}] {name}: macro_normalized_mae={metrics['macro_normalized_mae']}", flush=True)
    return report
