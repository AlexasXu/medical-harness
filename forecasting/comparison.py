"""Compare sample-size runs on identical patient-disjoint test cases."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import dump_json
from .spec import TARGETS, UNITS


def compare_runs(old_dir: Path, new_dir: Path) -> dict:
    def test_predictions(directory):
        rows = {}
        with (directory/"predictions.jsonl").open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["split"] == "test":
                    rows[row["sample_id"]] = row
        return rows
    old, new = test_predictions(old_dir), test_predictions(new_dir)
    common = sorted(old.keys() & new.keys())
    if not common:
        raise ValueError("两个实验没有相同的测试病例")
    old_norm = json.loads((old_dir/"normalizer.json").read_text())
    names = list(old[common[0]]["targets"][0]["predictions"])
    models = {}
    for name in names:
        targets = {}
        for j, target in enumerate(TARGETS):
            old_errors, new_errors = [], []
            for sample_id in common:
                a, b = old[sample_id]["targets"][j], new[sample_id]["targets"][j]
                if a["target"] != target or b["target"] != target or a["unit"] != b["unit"]:
                    raise ValueError("两个实验的目标或单位不一致")
                if a["y_mask"] != b["y_mask"] or a["observed_y"] != b["observed_y"]:
                    raise ValueError(f"病例{sample_id}的真实Y发生变化，不能当作同任务扩容比较")
                if a["y_mask"]:
                    old_errors.append(a["predictions"][name]-a["observed_y"])
                    new_errors.append(b["predictions"][name]-b["observed_y"])
            targets[target] = {"n": len(old_errors), "unit": UNITS[target],
                               "old_mae": float(np.abs(old_errors).mean()) if old_errors else None,
                               "new_mae": float(np.abs(new_errors).mean()) if new_errors else None}
        old_macro = np.mean([row["old_mae"]/old_norm["targets"][target]["std"]
                             for target, row in targets.items() if row["n"]])
        new_macro = np.mean([row["new_mae"]/old_norm["targets"][target]["std"]
                             for target, row in targets.items() if row["n"]])
        models[name] = {"targets": targets, "old_macro_reference_normalized_mae": float(old_macro),
                        "new_macro_reference_normalized_mae": float(new_macro),
                        "relative_mae_improvement_percent": float((old_macro-new_macro)/old_macro*100) if old_macro else None}
    result = {"old_run": str(old_dir), "new_run": str(new_dir),
              "common_test_patients": len(common),
              "common_effective_patients": sum(any(t["y_mask"] for t in old[key]["targets"]) for key in common),
              "reference_normalization": "old training split target std, fixed for both models on common cases",
              "models": models, "sample_ids": common,
              "interpretation": "paired test-case comparison; small original test subset; not a confidence interval"}
    dump_json(new_dir/"comparison_report.json", result)
    return result
