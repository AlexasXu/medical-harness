"""Matched-seed GRU vs shared-Transformer/multi-head validation comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import dump_json, file_sha256
from .diagnostics import paired_bootstrap, read_prediction_rows
from .spec import TARGETS


def summarize_architecture_runs(run_dirs, output_path: Path):
    groups, rows, signature = {}, [], None
    for directory in run_dirs:
        report = json.loads((directory/"evaluation_report.json").read_text())
        audit = json.loads((directory/"audit_report.json").read_text())
        if not audit["passed"]:
            raise ValueError(f"架构实验数据审计失败：{directory}")
        manifest = json.loads((directory/"training_manifest.json").read_text())
        normalizer = json.loads((directory/"normalizer.json").read_text())
        common = {"data": report["data_sha256"], "task": report["task"],
                  "split_patients": report["split_patients"], "num_layers": report["num_layers"],
                  "hidden_size": report["hidden_size"], "targets": normalizer["targets"],
                  "optimizer": {k: manifest[k] for k in ["batch_size", "learning_rate", "weight_decay", "max_epochs", "early_stop_patience"]}}
        if signature is not None and signature != common:
            raise ValueError("架构比较要求同队列、任务、患者切分、层数、隐藏维度及训练规则")
        signature = common
        backbone, feature = report.get("backbone", "gru"), report.get("feature_variant", "base")
        seed = report.get("training_seed", report["seed"])
        model = backbone+"_xa"
        if backbone == "transformer" and (report.get("attention_heads") != 4 or report.get("independent_prediction_heads") != 4):
            raise ValueError("Transformer配置不符合固定的4注意力头/4预测头设计")
        key = backbone+"_"+feature
        if seed in groups.setdefault(key, {}):
            raise ValueError("重复架构/特征/种子")
        metrics = report["evaluation"]["validation"][model]
        record = {"run_dir": str(directory.resolve()), "backbone": backbone, "feature_variant": feature,
                  "training_seed": seed, "model": model,
                  "validation_macro_normalized_mae": metrics["macro_normalized_mae"],
                  "validation_huber": report["training"][model]["best_validation_loss"],
                  "best_epoch": report["training"][model]["best_epoch"],
                  "parameters": report["training"][model]["parameters"],
                  "normalizer_sha256": file_sha256(directory/"normalizer.json"),
                  "context_sha256": manifest.get("context_sha256"),
                  "target_mae": {t: metrics["targets"][t]["mae"] for t in TARGETS}}
        groups[key][seed] = record
        rows.append(record)
    if not groups:
        raise ValueError("没有架构实验")
    seeds = set(next(iter(groups.values())))
    if any(set(group) != seeds for group in groups.values()):
        raise ValueError("所有架构/特征组合必须具备相同训练种子")
    summaries = {}
    for key, group in groups.items():
        values = list(group.values())
        summaries[key] = {
            "backbone": values[0]["backbone"], "feature_variant": values[0]["feature_variant"],
            "seeds": sorted(seeds), "runs": len(values), "parameters": values[0]["parameters"],
            "mean_validation_macro_mae": float(np.mean([r["validation_macro_normalized_mae"] for r in values])),
            "std_validation_macro_mae": float(np.std([r["validation_macro_normalized_mae"] for r in values])),
            "mean_validation_huber": float(np.mean([r["validation_huber"] for r in values])),
            "mean_target_mae": {t: float(np.mean([r["target_mae"][t] for r in values])) for t in TARGETS}}
        if values[0]["backbone"] == "transformer":
            reference_key = "gru_"+values[0]["feature_variant"]
            if reference_key not in groups:
                raise ValueError("每组Transformer必须有同特征的GRU对照")
            pairs = []
            for seed, run in sorted(group.items()):
                reference = groups[reference_key][seed]
                if any(reference[k] != run[k] for k in ["normalizer_sha256", "context_sha256"]):
                    raise ValueError("同特征的架构比较不能改变归一化/剂量词表/治疗侧车")
                old_dir, new_dir = Path(reference["run_dir"]), Path(run["run_dir"])
                normalization = json.loads((old_dir/"normalizer.json").read_text())
                comparison = paired_bootstrap(read_prediction_rows(old_dir, "validation"),
                                               read_prediction_rows(new_dir, "validation"), normalization,
                                               model="transformer_xa", reference_model="gru_xa")
                pairs.append({"training_seed": seed, **comparison})
            summaries[key]["paired_comparisons"] = pairs
            summaries[key]["mean_paired_mae_difference"] = float(np.mean([p["candidate_minus_reference"] for p in pairs]))
    selected = min(summaries, key=lambda key: (summaries[key]["mean_validation_huber"], key))
    result = {"data_sha256": signature["data"], "split": "validation", "runs": rows,
              "groups": summaries, "selected_by_validation": selected,
              "selection_rule": "minimum mean best-validation masked Huber over fixed training seeds, never test error",
              "architecture_comparison": "GRU joint-output MLP versus shared Transformer plus four independent heads; does not isolate backbone-only or head-only effect",
              "interpretation": "development validation, not independent clinical confirmation; bootstrap is paired patient-sampling uncertainty per seed",
              "test_metrics": "withheld for all new Transformer experiments"}
    dump_json(output_path, result)
    return result
