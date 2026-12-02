"""Reload a local checkpoint and predict a case from X/A only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .features import encode_sample, unnormalize
from .model import build_model
from .dataset import file_sha256
from .spec import SPEC, TARGETS, UNITS


def predict_case(directory: Path, sample: dict, model_name: str = None) -> dict:
    if model_name is None:
        manifest = json.loads((directory/"training_manifest.json").read_text()) if (directory/"training_manifest.json").exists() else {}
        family = manifest.get("backbone", "gru")
        model_name = next((name for name in [family+"_xa", family+"_x"] if (directory/f"{name}.pt").exists()), family+"_xa")
    if model_name not in {"gru_x", "gru_xa", "transformer_x", "transformer_xa"}:
        raise ValueError("只支持已保存的GRU/Transformer时序模型")
    normalizer = json.loads((directory/"normalizer.json").read_text())
    # Remove future labels before any inference encoding, even if the case file has Y.
    input_only = {**sample, "y": [None]*len(TARGETS), "y_mask": [0]*len(TARGETS),
                  "label_events": [None]*len(TARGETS)}
    if normalizer.get("feature_variant") in {"treatment", "combined"}:
        from .treatment import attach_context
        manifest = json.loads((directory/"training_manifest.json").read_text())
        context = attach_context([input_only], Path(manifest["context_dir"]))
        if context["context_sha256"] != manifest["context_sha256"]:
            raise ValueError("推理治疗侧车与训练不一致")
    encoded = encode_sample(input_only, normalizer)
    checkpoint = torch.load(directory/f"{model_name}.pt", map_location="cpu", weights_only=True)
    if checkpoint["task_version"] != SPEC.version:
        raise ValueError("模型任务版本不匹配")
    if checkpoint.get("normalizer_sha256") and checkpoint["normalizer_sha256"] != file_sha256(directory/"normalizer.json"):
        raise ValueError("模型与归一化/特征配置不匹配")
    backbone = checkpoint.get("backbone", "gru")
    if model_name != backbone + ("_xa" if checkpoint["use_actions"] else "_x"):
        raise ValueError("模型名称与checkpoint实际架构不匹配")
    if backbone == "transformer" and checkpoint.get("prediction_targets") != TARGETS:
        raise ValueError("预测头顺序与目标定义不匹配")
    layers = checkpoint.get("num_layers", 1)
    model = build_model(backbone, use_actions=checkpoint["use_actions"], hidden_size=checkpoint["hidden_size"], num_layers=layers,
                         sequence_size=checkpoint.get("sequence_size"), action_size=checkpoint.get("action_size"),
                         attention_heads=checkpoint.get("attention_heads", 4),
                         feedforward_size=checkpoint.get("feedforward_size"), dropout=checkpoint.get("dropout", 0.0))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    with torch.no_grad():
        values = model(*[torch.from_numpy(encoded[k]).float().unsqueeze(0)
                         for k in ["sequence", "actions", "static", "baseline", "last_mask"]]).numpy()
    real = unnormalize(values, normalizer)[0]
    return {"sample_id": sample["sample_id"], "model": model_name,
            "backbone": backbone,
            "num_layers": layers, "checkpoint_epoch": checkpoint["best_epoch"], "future_y_used": False,
            "feature_variant": normalizer.get("feature_variant", "base"),
            "predictions": [{"target": target, "value": float(real[j]), "unit": UNITS[target]}
                            for j, target in enumerate(TARGETS)]}
