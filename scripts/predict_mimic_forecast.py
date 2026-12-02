#!/usr/bin/env python3
"""Reload a trained local model and predict a single admission (without future Y)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from forecasting.dataset import load_one_sample, resolve_dataset_dir
from forecasting.inference import predict_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("simulation_data/mimic_forecast_v1"))
    parser.add_argument("--sample-id", help="不填选择首个有标签病例：开发实验用验证集，其余用测试集")
    parser.add_argument("--model", choices=["gru_x", "gru_xa", "transformer_x", "transformer_xa"],
                        help="默认按训练manifest自动选择主干的X+A模型")
    args = parser.parse_args()
    manifest_path = args.output_dir/"training_manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    default_split = "validation" if manifest.get("validation_only") else "test"
    selected = load_one_sample(resolve_dataset_dir(args.output_dir)/"samples.jsonl", sample_id=args.sample_id,
                               split=None if args.sample_id else default_split,
                               require_label=not bool(args.sample_id))
    if selected is None:
        parser.error("未找到病例")
    print(json.dumps(predict_case(args.output_dir, selected, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
