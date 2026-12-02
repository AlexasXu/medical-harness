#!/usr/bin/env python3
"""Run predeclared 2-layer base/trend/treatment ablations with paired model seeds."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from forecasting.dataset import dump_json
from forecasting.feature_study import summarize_feature_runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_effective_10000")
    parser.add_argument("--output-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_v2")
    parser.add_argument("--baseline-dir", type=Path, default=ROOT/"simulation_data/mimic_forecast_depths/layers_2")
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261020, 20261021, 20261022])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    plan = {"variants": ["base", "trend", "treatment"], "seeds": args.seeds,
            "num_layers": 2, "hidden_size": 48, "max_epochs": args.epochs,
            "selection": "lowest mean best-validation masked Huber across all predeclared seeds",
            "test_metrics": "withheld for new experiments"}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir/"study_plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("实验计划已存在且不同，请使用新目录")
    dump_json(path, plan)
    runs = []
    for variant in plan["variants"]:
        for seed in args.seeds:
            directory = (args.baseline_dir if variant == "base" and seed == 20261020
                         else args.output_dir/f"{variant}_seed_{seed}")
            runs.append(directory)
            if args.summarize_only:
                continue
            if not (directory/"evaluation_report.json").exists():
                command = [sys.executable, str(ROOT/"scripts/run_mimic_forecast.py"),
                           "--stage", "train", "--dataset-dir", str(args.dataset_dir),
                           "--output-dir", str(directory), "--layers", "2", "--features", variant,
                           "--training-seed", str(seed), "--models", "gru_xa", "--validation-only",
                           "--epochs", str(args.epochs), "--feature-cache-dir", str(args.output_dir/"feature_cache")]
                if variant == "treatment":
                    command += ["--context-dir", str(args.output_dir/"context")]
                subprocess.run(command, check=True, cwd=ROOT)
            if (not (directory/"audit_report.json").exists() or
                    not json.loads((directory/"audit_report.json").read_text())["passed"]):
                subprocess.run([sys.executable, str(ROOT/"scripts/run_mimic_forecast.py"),
                                "--stage", "audit", "--output-dir", str(directory)], check=True, cwd=ROOT)
            if not (directory/"diagnostic_report.json").exists():
                subprocess.run([sys.executable, str(ROOT/"scripts/diagnose_mimic_forecast.py"),
                                "--run-dir", str(directory)], check=True, cwd=ROOT)
    result = summarize_feature_runs(runs, args.output_dir/"feature_report.json")
    for variant, values in result["variants"].items():
        print(f"[study] {variant}: validation MAE={values['mean_validation_macro_mae']:.6f}, "
              f"Huber={values['mean_validation_huber']:.6f}", flush=True)
    print(f"[study] selected by validation: {result['selected_by_validation']}", flush=True)


if __name__ == "__main__":
    main()
