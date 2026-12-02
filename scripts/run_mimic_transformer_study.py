#!/usr/bin/env python3
"""Fixed shared-Transformer/four-head experiment, compared with existing GRU runs."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forecasting.architecture_study import summarize_architecture_runs
from forecasting.dataset import dump_json
from forecasting.spec import TARGETS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_effective_10000")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_transformer")
    parser.add_argument("--v2-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_v2")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_depths/layers_2")
    parser.add_argument("--variants", choices=["base", "treatment"], nargs="+", default=["base", "treatment"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261020, 20261021, 20261022])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.variants)) != len(args.variants):
        parser.error("种子和特征不能重复")
    plan = {"variants": args.variants, "training_seeds": args.seeds, "num_layers": 2, "hidden_size": 48,
            "attention_heads": 4, "prediction_heads": TARGETS, "feedforward_size": 96,
            "dropout": 0.0, "max_epochs": args.epochs, "pooling": "last_history_token",
            "head_hidden_size": 24, "selection_rule": "mean best-validation masked Huber",
            "test_metrics": "withheld", "comparison": "complete architecture, not backbone-only causal attribution"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plan_path = args.output_dir/"study_plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("已存在不同实验计划，请使用新输出目录")
    dump_json(plan_path, plan)
    runs = []
    for variant in args.variants:
        for seed in args.seeds:
            reference = (args.baseline_dir if variant == "base" and seed == 20261020 else
                         args.v2_dir/f"{variant}_seed_{seed}")
            if not (reference/"audit_report.json").exists():
                raise ValueError(f"缺少固定种子的既有GRU对照：{reference}")
            directory = args.output_dir/f"{variant}_seed_{seed}"
            runs.extend([reference, directory])
            if args.summarize_only:
                continue
            complete = all((directory/name).exists() for name in ["evaluation_report.json", "training_history.json",
                           "predictions.jsonl", "normalizer.json", "training_manifest.json", "transformer_xa.pt"])
            if not complete:
                command = [sys.executable, str(ROOT/"scripts/run_mimic_forecast.py"), "--stage", "train",
                           "--dataset-dir", str(args.dataset_dir), "--output-dir", str(directory),
                           "--backbone", "transformer", "--layers", "2", "--attention-heads", "4",
                           "--features", variant, "--training-seed", str(seed), "--models", "transformer_xa",
                           "--validation-only", "--epochs", str(args.epochs),
                           "--feature-cache-dir", str(args.v2_dir/"feature_cache")]
                if variant == "treatment":
                    command += ["--context-dir", str(args.v2_dir/"context")]
                subprocess.run(command, check=True, cwd=ROOT)
            audit = directory/"audit_report.json"
            if not audit.exists() or not json.loads(audit.read_text())["passed"]:
                subprocess.run([sys.executable, str(ROOT/"scripts/run_mimic_forecast.py"),
                                "--stage", "audit", "--output-dir", str(directory)], check=True, cwd=ROOT)
            if not (directory/"diagnostic_report.json").exists():
                subprocess.run([sys.executable, str(ROOT/"scripts/diagnose_mimic_forecast.py"),
                                "--run-dir", str(directory)], check=True, cwd=ROOT)
    result = summarize_architecture_runs(runs, args.output_dir/"architecture_report.json")
    for group, values in result["groups"].items():
        print(f"[architecture] {group}: validation MAE={values['mean_validation_macro_mae']:.6f}, "
              f"Huber={values['mean_validation_huber']:.6f}", flush=True)
    print(f"[architecture] selected by validation: {result['selected_by_validation']}", flush=True)


if __name__ == "__main__":
    main()
