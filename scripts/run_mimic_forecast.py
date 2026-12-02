#!/usr/bin/env python3
"""Reproducible local MIMIC-IV v3.1 structured X/A -> observed future Y demo."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=Path("data/open_ehr/mimic-iv-3.1"))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "simulation_data/mimic_forecast_v1")
    parser.add_argument("--patients", type=int, default=1000)
    parser.add_argument("--effective-patients", type=int,
                        help="沿固定候选顺序扩展至指定数量有真实Y的病例；--patients为候选上限")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--layers", type=int, default=1, help="主干堆叠层数，默认1")
    parser.add_argument("--backbone", choices=["gru", "transformer"], default="gru")
    parser.add_argument("--attention-heads", type=int, default=4, help="Transformer内部注意力头数，不是输出指标个数")
    parser.add_argument("--dataset-dir", type=Path,
                        help="训练/审计时复用既有数据，模型产物写入单独的output-dir")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--features", choices=["base", "trend", "treatment", "combined"], default="base")
    parser.add_argument("--context-dir", type=Path, help="真实给药明细/补液侧车目录")
    parser.add_argument("--training-seed", type=int, default=20261020,
                        help="只改变模型随机性，不改变患者切分")
    parser.add_argument("--models", nargs="+", choices=["gru_x", "gru_xa", "transformer_x", "transformer_xa"],
                        help="可只训练一个神经模型；原有统计基线始终保留")
    parser.add_argument("--validation-only", action="store_true", help="开发实验仅计算验证集指标，不查看测试误差")
    parser.add_argument("--feature-cache-dir", type=Path, help="按数据/归一化/侧车摘要缓存确定性编码，供不同种子复用")
    parser.add_argument("--stage", choices=["all", "build", "train", "audit"], default="all")
    parser.add_argument("--compare-to", type=Path, help="可选：在相同测试病例上与此前实验比较")
    args = parser.parse_args()
    if args.patients < 10 or args.epochs < 1 or args.threads < 1 or args.layers < 1:
        parser.error("patients>=10, epochs>=1, threads>=1, layers>=1")
    if not 0 <= args.training_seed < 2**32:
        parser.error("training-seed需在[0,2**32)内")
    if args.dataset_dir and args.stage in ["all", "build"]:
        parser.error("--dataset-dir用于复用数据，请搭配 --stage train")
    if args.effective_patients is not None and not 1 <= args.effective_patients <= args.patients:
        parser.error("effective-patients需在1到patients之间")
    if args.stage in ["all", "build"]:
        from forecasting.dataset import build_dataset
        build_dataset(args.source_dir, args.output_dir, args.patients, args.threads,
                      args.effective_patients)
    if args.stage in ["all", "train"]:
        from forecasting.train import train_and_evaluate
        train_and_evaluate(args.output_dir, args.epochs, num_layers=args.layers,
                           dataset_dir=args.dataset_dir, feature_variant=args.features,
                           context_dir=args.context_dir, training_seed=args.training_seed,
                           models=args.models, validation_only=args.validation_only,
                           feature_cache_dir=args.feature_cache_dir, backbone=args.backbone,
                           attention_heads=args.attention_heads)
    if args.stage in ["all", "audit"]:
        from forecasting.audit import audit_run
        report = audit_run(args.output_dir)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if not report["passed"]:
            raise SystemExit(1)
    if args.compare_to and args.stage in ["all", "train", "audit"]:
        from forecasting.comparison import compare_runs
        comparison = compare_runs(args.compare_to, args.output_dir)
        print(f"[compare] {comparison['common_effective_patients']} labeled cases on the same original test patients")


if __name__ == "__main__":
    main()
