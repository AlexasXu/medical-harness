#!/usr/bin/env python3
"""Run clinical summarization and compare outputs with held-out references."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_client import LLMClient  # noqa: E402


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[.'/-][a-z0-9]+)*", text.lower())


def _ngram_f1(reference: str, prediction: str, n: int) -> float:
    ref_tokens, pred_tokens = _tokens(reference), _tokens(prediction)
    ref = Counter(tuple(ref_tokens[i:i + n]) for i in range(len(ref_tokens) - n + 1))
    pred = Counter(tuple(pred_tokens[i:i + n]) for i in range(len(pred_tokens) - n + 1))
    overlap = sum((ref & pred).values())
    if not ref or not pred or not overlap:
        return 0.0
    precision, recall = overlap / sum(pred.values()), overlap / sum(ref.values())
    return 2 * precision * recall / (precision + recall)


def _rouge_l_f1(reference: str, prediction: str) -> float:
    a, b = _tokens(reference), _tokens(prediction)
    if not a or not b:
        return 0.0
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for index, token_b in enumerate(b, 1):
            current.append(previous[index - 1] + 1 if token_a == token_b
                           else max(previous[index], current[-1]))
        previous = current
    lcs = previous[-1]
    if not lcs:
        return 0.0
    precision, recall = lcs / len(b), lcs / len(a)
    return 2 * precision * recall / (precision + recall)


def _numeric_source_support(source: str, prediction: str) -> tuple[float, int]:
    """Lightweight audit: how many generated numeric strings occur in source."""
    numbers = re.findall(r"(?<![A-Za-z])\d+(?:\.\d+)?%?", prediction)
    if not numbers:
        return 1.0, 0
    supported = sum(1 for number in numbers if number in source)
    return supported / len(numbers), len(numbers)


def build_messages(case: dict, system_prompt: str) -> list[dict]:
    """Build model input exclusively from source events, never benchmark_target."""
    source_text = "\n\n".join(
        str(event.get("raw") or "") for event in case.get("events") or []
        if str(event.get("raw") or "").strip()
    )
    if not source_text:
        raise ValueError("case does not contain source clinical text")
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Clinical record:\n\n{source_text}"},
    ]


def evaluate_case(path: Path, *, mode: str, model: str | None,
                  system_prompt: str) -> dict:
    case = json.loads(path.read_text(encoding="utf-8"))
    target = case.get("benchmark_target") or {}
    reference = str(target.get("reference_summary") or "")
    if target.get("task") != "clinical_document_summarization" or not reference:
        raise ValueError(f"{path} is not a clinical summarization benchmark case")
    messages = build_messages(case, system_prompt)
    client = LLMClient(model=model, mode=mode, mock_on_error=False)
    result = client.chat(
        messages, temperature=0.1, max_tokens=5000, json_mode=False,
        task_type="clinical_document_summarization",
        prompt_version="mimic_clinical_summary_v1",
    )
    prediction = result.text.strip()
    source_text = "\n\n".join(str(event.get("raw") or "")
                                for event in case.get("events") or [])
    numeric_support, numeric_count = _numeric_source_support(source_text, prediction)
    return {
        "case_id": case["patient"]["id"],
        "source_file": path.name,
        "source_row": case["source"]["source_row"],
        "model": result.model,
        "mode": result.mode,
        "run_id": result.run_id,
        "input_chars": sum(len(m.get("content", "")) for m in messages),
        "reference_chars": len(reference),
        "prediction_chars": len(prediction),
        "source_compression_ratio": round(len(prediction) / max(1, len(source_text)), 4),
        "reference_length_ratio": round(len(prediction) / max(1, len(reference)), 4),
        "numeric_source_support": round(numeric_support, 4),
        "predicted_numeric_count": numeric_count,
        "rouge_1_f1": round(_ngram_f1(reference, prediction, 1), 4),
        "rouge_2_f1": round(_ngram_f1(reference, prediction, 2), 4),
        "rouge_l_f1": round(_rouge_l_f1(reference, prediction), 4),
        "prediction": prediction,
    }


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _atomic_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _report(results: list[dict], errors: list[dict], requested: int,
            output_path: Path) -> dict:
    metric_names = (
        "rouge_1_f1", "rouge_2_f1", "rouge_l_f1",
        "source_compression_ratio", "reference_length_ratio",
        "numeric_source_support",
    )
    metrics = {
        name: round(sum(float(item.get(name, 0.0)) for item in results) / len(results), 4)
        if results else 0.0
        for name in metric_names
    }
    return {
        "dataset": "mehrnooshazizi/mimic-iv-dataset",
        "requested_cases": requested,
        "evaluated_cases": len(results),
        "completed_cases": len(results),
        "failed_cases": len(errors),
        "pending_cases": max(0, requested - len(results)),
        "model": sorted({item["model"] for item in results}),
        "metrics": metrics,
        "limitations": [
            "ROUGE measures lexical overlap, not clinical factuality or safety.",
            "Numeric source support is string matching, not full factuality verification.",
            "The Kaggle dataset license and provenance are reported as unknown.",
            "Rows are independent documents and cannot validate longitudinal patient memory.",
        ],
        "predictions": str(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default="data/mimic_summary_import")
    parser.add_argument("--output-dir", default="simulation_data/mimic_summary_eval")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--llm", choices=["remote", "mock"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="保留输出目录中已成功病例，仅运行未完成病例")
    parser.add_argument("--resume-from", action="append", default=[],
                        help="复用其它 predictions.jsonl；可重复指定")
    parser.add_argument(
        "--prompt", default="prompts/mimic_clinical_summary.md")
    args = parser.parse_args()

    paths = sorted(Path(args.input_dir).glob("*.json"))
    paths = [path for path in paths if path.name != "import_report.json"][:args.limit]
    if not paths:
        raise SystemExit(f"没有找到可评测病例：{args.input_dir}")
    system_prompt = Path(args.prompt).read_text(encoding="utf-8")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "predictions.jsonl"
    error_path = output_dir / "errors.jsonl"
    report_path = output_dir / "evaluation_report.json"

    path_by_row = {
        int(json.loads(path.read_text(encoding="utf-8"))["source"]["source_row"]): path
        for path in paths
    }
    selected_rows = set(path_by_row)
    prior_paths = [Path(value) for value in args.resume_from]
    if args.resume:
        prior_paths.insert(0, output_path)
    reused: dict[int, dict] = {}
    for prior_path in prior_paths:
        for item in _read_jsonl(prior_path):
            row = item.get("source_row")
            if row in selected_rows and item.get("prediction") and not item.get("error"):
                row = int(row)
                case = json.loads(path_by_row[row].read_text(encoding="utf-8"))
                source_text = "\n\n".join(str(event.get("raw") or "")
                                            for event in case.get("events") or [])
                reference = str((case.get("benchmark_target") or {}).get(
                    "reference_summary") or "")
                item = dict(item)
                numeric_support, numeric_count = _numeric_source_support(
                    source_text, str(item["prediction"]))
                item.setdefault("source_compression_ratio", round(
                    len(item["prediction"]) / max(1, len(source_text)), 4))
                item.setdefault("reference_length_ratio", round(
                    len(item["prediction"]) / max(1, len(reference)), 4))
                item.setdefault("numeric_source_support", round(numeric_support, 4))
                item.setdefault("predicted_numeric_count", numeric_count)
                reused[row] = item
    results = list(reused.values())
    completed_rows = set(reused)
    pending_paths = [path for row, path in path_by_row.items() if row not in completed_rows]
    errors: list[dict] = []
    if reused:
        print(f"[resume] 复用已完成病例 {len(reused)} 条，待运行 {len(pending_paths)} 条")

    def checkpoint() -> None:
        results.sort(key=lambda item: item["source_row"])
        _atomic_jsonl(output_path, results)
        _atomic_jsonl(error_path, sorted(errors, key=lambda item: item["source_row"]))
        report_path.write_text(json.dumps(
            _report(results, errors, len(paths), output_path),
            ensure_ascii=False, indent=2), encoding="utf-8")

    checkpoint()
    with ThreadPoolExecutor(max_workers=max(1, min(args.workers, 5))) as pool:
        futures = {
            pool.submit(evaluate_case, path, mode=args.llm, model=args.model,
                        system_prompt=system_prompt): path
            for path in pending_paths
        }
        for future in as_completed(futures):
            path = futures[future]
            source = json.loads(path.read_text(encoding="utf-8"))
            source_row = int(source["source"]["source_row"])
            try:
                results.append(future.result())
                print(f"[done] {len(results)}/{len(paths)} row={source_row}")
            except Exception as exc:
                errors.append({
                    "source_row": source_row,
                    "source_file": path.name,
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                })
                print(f"[failed] row={source_row}: {type(exc).__name__}: {exc}")
            checkpoint()
    report = _report(results, errors, len(paths), output_path)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
