"""Summarize a fixed-data GRU depth ablation; select depth using validation only."""
from __future__ import annotations

import json
from pathlib import Path

from .dataset import dump_json, file_sha256


def summarize_depth_runs(run_dirs: list[Path], output_path: Path) -> dict:
    rows = []
    reference = None
    for directory in run_dirs:
        report = json.loads((directory/"evaluation_report.json").read_text())
        audit = json.loads((directory/"audit_report.json").read_text())
        if not audit.get("passed"):
            raise ValueError(f"实验尚未通过数据审计：{directory}")
        contract = {"data_sha256": report["data_sha256"], "task": report["task"],
                    "seed": report["seed"], "split_patients": report["split_patients"],
                    "normalizer_sha256": file_sha256(directory/"normalizer.json")}
        if reference is None:
            reference = contract
        elif contract != reference:
            raise ValueError("层数实验的数据、标签、切分、归一化或随机种子不一致")
        layers = report.get("num_layers", 1)
        models = {}
        for name in ["gru_x", "gru_xa"]:
            training = report["training"][name]
            epoch = training["best_epoch"]
            best = next(h for h in training["history"] if h["epoch"] == epoch)
            train_loss = best.get("training_loss")
            metrics = report["evaluation"]["test"][name]
            models[name] = {
                "parameters": training["parameters"], "best_epoch": epoch,
                "epochs_executed": training["history"][-1]["epoch"],
                "training_loss_at_selected_epoch": train_loss,
                "validation_loss": training["best_validation_loss"],
                "validation_train_gap": (training["best_validation_loss"]-train_loss) if train_loss is not None else None,
                "test_macro_normalized_mae": metrics["macro_normalized_mae"],
                "test_targets": metrics["targets"],
            }
        rows.append({"num_layers": layers, "run_dir": str(directory.resolve()),
                     "hidden_size": report.get("hidden_size", 48),
                     "dropout": report.get("dropout", 0.0), "models": models})
    rows.sort(key=lambda r: r["num_layers"])
    if not rows or len({r["num_layers"] for r in rows}) != len(rows):
        raise ValueError("层数列表为空或包含重复层数")
    selected = {}
    for name in ["gru_x", "gru_xa"]:
        winner = min(rows, key=lambda r: (r["models"][name]["validation_loss"], r["num_layers"]))
        selected[name] = {"num_layers": winner["num_layers"], **winner["models"][name]}
    result = {
        **reference, "runs": rows, "selected_by_validation": selected,
        "selection_rule": "minimum validation masked Huber; never select depth from test MAE",
        "fixed_controls": {"hidden_size": 48, "dropout": 0.0, "batch_size": 64,
                           "learning_rate": 0.001, "weight_decay": 0.01,
                           "max_epochs": 50, "early_stop_patience": 12},
        "interpretation": "single-seed depth ablation, no statistical significance claim",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(output_path, result)
    return result
