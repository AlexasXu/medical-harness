"""Fixed-cohort, seed-paired feature ablation; validation is the only selection set."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import dump_json, file_sha256
from .diagnostics import paired_bootstrap, read_prediction_rows
from .spec import TARGETS


def summarize_feature_runs(run_dirs, output_path: Path):
    runs, by_variant, reference_signature = [], {}, None
    for directory in run_dirs:
        report = json.loads((directory/"evaluation_report.json").read_text())
        if not json.loads((directory/"audit_report.json").read_text())["passed"]:
            raise ValueError(f"数据审计失败：{directory}")
        normalizer = json.loads((directory/"normalizer.json").read_text())
        signature = {"data": report["data_sha256"], "task": report["task"],
                     "splits": report["split_patients"], "layers": report["num_layers"],
                     "hidden_size": report["hidden_size"],
                     "target_normalization": normalizer["targets"]}
        if reference_signature is not None and signature != reference_signature:
            raise ValueError("特征消融要求同数据、同任务、同切分、同层数和目标归一化")
        reference_signature = signature
        variant = report.get("feature_variant", "base")
        seed = report.get("training_seed", report["seed"])
        if seed in by_variant.setdefault(variant, {}):
            raise ValueError("同一特征版本/种子重复")
        val = report["evaluation"]["validation"]["gru_xa"]
        run = {"run_dir": str(directory.resolve()), "feature_variant": variant, "training_seed": seed,
               "validation_macro_normalized_mae": val["macro_normalized_mae"],
               "validation_huber": report["training"]["gru_xa"]["best_validation_loss"],
               "best_epoch": report["training"]["gru_xa"]["best_epoch"],
               "parameters": report["training"]["gru_xa"]["parameters"],
               "target_mae": {t: val["targets"][t]["mae"] for t in TARGETS}}
        runs.append(run)
        by_variant[variant][seed] = run
    if "base" not in by_variant:
        raise ValueError("必须提供基准实验")
    seeds = set(by_variant["base"])
    if any(set(group) != seeds for group in by_variant.values()):
        raise ValueError("各版本必须有完全相同的训练种子，避免选择有利种子")
    aggregates = {}
    for variant, group in by_variant.items():
        values = list(group.values())
        aggregates[variant] = {
            "seeds": sorted(seeds), "runs": len(values),
            "mean_validation_macro_mae": float(np.mean([r["validation_macro_normalized_mae"] for r in values])),
            "std_validation_macro_mae": float(np.std([r["validation_macro_normalized_mae"] for r in values])),
            "mean_validation_huber": float(np.mean([r["validation_huber"] for r in values])),
            "mean_target_mae": {t: float(np.mean([r["target_mae"][t] for r in values])) for t in TARGETS}}
        if variant != "base":
            comparisons = []
            for seed, run in sorted(group.items()):
                base_dir = Path(by_variant["base"][seed]["run_dir"])
                normalization = json.loads((base_dir/"normalizer.json").read_text())
                paired = paired_bootstrap(read_prediction_rows(base_dir, "validation"),
                                           read_prediction_rows(Path(run["run_dir"]), "validation"),
                                           normalization)
                comparisons.append({"training_seed": seed, **paired})
            aggregates[variant]["paired_validation_comparisons"] = comparisons
            aggregates[variant]["mean_paired_mae_difference"] = float(np.mean(
                [c["candidate_minus_reference"] for c in comparisons]))
    # This rule is fixed before inspecting any new experiment results.
    selected = min(aggregates, key=lambda v: (aggregates[v]["mean_validation_huber"], v))
    result = {"data_sha256": reference_signature["data"], "split": "validation",
              "num_layers": reference_signature["layers"], "hidden_size": reference_signature["hidden_size"],
              "runs": runs, "variants": aggregates, "selected_by_validation": selected,
              "selection_rule": "lowest mean best-validation masked Huber across all predeclared seeds; never test MAE",
              "normalization": "same training target means/stds; train-only dose vocabulary",
              "interpretation": "development ablation, not independent clinical validation; bootstrap intervals are per-seed, patient-sampling uncertainty only",
              "test_policy": "new runs withhold test metrics; previously inspected test set is not a new confirmation set"}
    dump_json(output_path, result)
    return result
