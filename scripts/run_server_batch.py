#!/usr/bin/env python3
"""Bounded, resumable patient processing with exclusive patient-directory locks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adapters.fhir_r4 import SCHEMA_VERSION

STAGES = ("cga", "risk", "plan", "queries")


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_sources(raw_dir, annotations=None):
    """Use stable patient IDs from a FHIR export or stems for legacy JSON files."""
    wanted = None
    if annotations:
        with annotations.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            column = "center_id" if "center_id" in (reader.fieldnames or []) else "patient_id"
            if column not in (reader.fieldnames or []):
                raise ValueError("标注CSV需要center_id或patient_id列")
            wanted = {str(row[column]).strip() for row in reader if row[column].strip()}
    by_id = {}
    report_path = raw_dir / "import_report.json"
    use_manifest = report_path.is_file()
    sources = _fhir_manifest_sources(raw_dir, report_path) if use_manifest else (
        (path.stem, path) for path in sorted(raw_dir.rglob("*.json"))
    )
    for uid, path in sources:
        if wanted is not None and uid not in wanted:
            if use_manifest:
                continue
            # Compatible with the original export's numeric_prefix_residentid names.
            candidate = uid.split("_", 1)[-1]
            if candidate not in wanted:
                continue
            uid = candidate
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}", uid):
            raise ValueError(f"无法安全用作患者目录的文件名：{path.name}")
        by_id.setdefault(uid, []).append(path.resolve())
    duplicates = {uid: [str(p) for p in paths] for uid, paths in by_id.items() if len(paths) > 1}
    if duplicates:
        raise ValueError("发现重复患者ID，请先消歧：" + json.dumps(duplicates, ensure_ascii=False))
    return [(uid, paths[0]) for uid, paths in sorted(by_id.items())], sorted((wanted or set()) - set(by_id))


def _fhir_manifest_sources(raw_dir: Path, report_path: Path):
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or not isinstance(report.get("manifest"), list):
        raise ValueError("FHIR import_report.json 缺少 manifest 列表")
    for entry in report["manifest"]:
        if not isinstance(entry, dict):
            raise ValueError("FHIR manifest 条目必须是对象")
        uid, name = entry.get("patient_id"), entry.get("file")
        if not isinstance(uid, str) or not isinstance(name, str):
            raise ValueError("FHIR manifest 条目需要 patient_id 和 file")
        path = raw_dir / name
        if Path(name).name != name or path.suffix != ".json" or path.is_symlink():
            raise ValueError("FHIR manifest 只能引用同目录中的病例 JSON 文件")
        case = json.loads(path.read_text(encoding="utf-8"))
        patient = case.get("patient") if isinstance(case, dict) else None
        if (not isinstance(patient, dict) or patient.get("id") != uid
                or case.get("schema_version") != SCHEMA_VERSION):
            raise ValueError(f"FHIR manifest 中的病例身份或版本不一致：{path.name}")
        yield uid, path


def worker_env(embedder):
    env = dict(os.environ)
    env["LLM_MAX_CONCURRENCY"] = "1"  # Each of at most five child processes is serial.
    env["LLM_MAX_CONTEXT_CHARS"] = "0"
    env.setdefault("LLM_MAX_OUTPUT_TOKENS", "32000")
    if not env.get("LLM_REASONING_EFFORT", "").strip():
        env["LLM_REASONING_EFFORT"] = "low"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HARNESS_EMBEDDER"] = embedder
    return env


def stage_commands(uid, source, args, env):
    commands = {
        "cga": [sys.executable, "-u", "build_initial_cga.py", str(source), "--patient", uid,
                "--data-dir", str(args.data_dir), "--today", args.today,
                "--embedder", args.embedder, "--extractor", "llm", "--chunk-size", "0"],
        "risk": [sys.executable, "-u", "scripts/run_risk_screening.py", "--patient", uid,
                 "--data-dir", str(args.data_dir), "--as-of", args.today, "--persist"],
        "plan": [sys.executable, "-u", "plan_review.py", "--patient", uid,
                 "--data-dir", str(args.data_dir), "--today", args.today,
                 "--embedder", args.embedder, "--llm", "remote", "--generate"],
        "queries": [sys.executable, "-u", "scripts/generate_patient_queries.py",
                    "--patient", uid, "--data-dir", str(args.data_dir),
                    "--output-root", str(args.run_dir / "scenarios"),
                    "--run-id", args.run_dir.name, "--count", str(args.query_count), "--llm", "remote"],
    }
    return commands


def verify_output(stage, pdir):
    """Zero process exit is not sufficient if a remote plan silently used a mock fallback."""
    if stage == "cga":
        data = json.loads((pdir / "cga_profile.json").read_text())
        if not isinstance(data.get("domains"), list):
            raise ValueError("CGA输出缺少domains")
    elif stage == "risk":
        data = json.loads((pdir / "risk_assessments.json").read_text())
        if not data.get("assessments"):
            raise ValueError("量表输出为空")
    elif stage == "plan":
        data = json.loads((pdir / "plan_versions.json").read_text())
        drafts = [row for row in data.get("versions", []) if row.get("status") == "draft"]
        if not drafts:
            raise ValueError("未生成管理计划草稿")
        latest = max(drafts, key=lambda row: row.get("generated_at", ""))
        if any(marker in latest.get("content", "") for marker in ("[离线生成草稿", "[离线模板兜底]")):
            raise ValueError("计划为离线兜底，不能按远程模型成功计数")


def process_patient(uid, source, args, env):
    import fcntl
    pdir = args.data_dir / uid
    pdir.mkdir(parents=True, exist_ok=True)
    work = args.run_dir / "patients" / uid
    work.mkdir(parents=True, exist_ok=True)
    state_path = work / "state.json"
    with (pdir / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"patient_id": uid, "status": "locked", "error": "患者目录正由另一批任务处理"}
        signature = {
            "source_sha256": file_digest(source), "today": args.today,
            "embedder": args.embedder, "query_count": args.query_count,
            "models": {key: env.get(key) for key in
                       ("LLM_MODEL", "LLM_FAST_MODEL", "LLM_STRONG_MODEL")},
            "code_sha256": args.code_sha256,
        }
        prior = json.loads(state_path.read_text()) if state_path.exists() else None
        if prior and not args.resume:
            return {"patient_id": uid, "status": "failed", "error": "已有检查点，请用--resume或新run-dir"}
        if prior and prior.get("signature") != signature:
            return {"patient_id": uid, "status": "failed", "error": "输入/日期/模型/代码变化，需新run-dir和新data-dir"}
        state = prior or {"patient_id": uid, "source": str(source), "signature": signature, "stages": {}}
        if "cga" in args.stages and (pdir / "cga_profile.json").exists() and not (
                prior and "cga" in prior.get("stages", {})):
            return {"patient_id": uid, "status": "failed", "error": "目标已有CGA且不属于当前检查点；请用新data-dir或只执行后续阶段"}
        commands = stage_commands(uid, source, args, env)
        for stage in args.stages:
            previous = state["stages"].get(stage, {})
            if previous.get("status") == "completed":
                continue
            if stage == "cga" and (pdir / "cga_profile.json").exists():
                state["status"] = "failed"
                state["error"] = "中断的CGA已部分落盘；为避免覆盖记忆，请使用新data-dir重跑该患者"
                atomic_json(state_path, state)
                return state
            began = time.perf_counter()
            state["status"] = "running"
            state["stages"][stage] = {"status": "running", "started_at": datetime.now().isoformat()}
            atomic_json(state_path, state)
            log_path = work / f"{stage}.log"
            try:
                with log_path.open("a", encoding="utf-8") as output:
                    proc = subprocess.run(commands[stage], cwd=ROOT, env=env, stdout=output,
                                          stderr=subprocess.STDOUT, timeout=args.timeout)
                if proc.returncode:
                    raise RuntimeError(f"{stage}退出码{proc.returncode}；详见{log_path}")
                if stage == "queries":
                    report = args.run_dir / "scenarios" / args.run_dir.name / "patients" / uid / "validation_report.json"
                    if json.loads(report.read_text()).get("accepted", 0) == 0:
                        raise ValueError("模型未生成任何通过校验的场景")
                else:
                    verify_output(stage, pdir)
                state["stages"][stage].update(status="completed", elapsed_seconds=round(time.perf_counter() - began, 2))
            except Exception as exc:
                state["status"] = "failed"
                state["stages"][stage].update(status="failed", error=str(exc))
                atomic_json(state_path, state)
                return state
            atomic_json(state_path, state)
        state["status"] = "completed"
        state.pop("error", None)
        atomic_json(state_path, state)
        return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--today", default=date.today().isoformat())
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="0=全部，按患者并行；单患者不分块、不合并问题")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=["cga", "risk", "plan"])
    parser.add_argument("--query-count", type=int, default=20)
    parser.add_argument("--embedder", choices=["compatible", "openai", "hash"], default="hash")
    parser.add_argument("--timeout", type=int, default=1800, help="每患者每阶段超时秒数")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="仅列出输入，不调用模型、不写患者数据")
    args = parser.parse_args()
    if not 1 <= args.workers <= 5 or not 1 <= args.query_count <= 50 or args.limit < 0 or args.timeout <= 0:
        parser.error("workers须为1—5，query-count须为1—50，limit>=0，timeout>0")
    date.fromisoformat(args.today)
    for key in ("raw_dir", "data_dir", "run_dir"):
        setattr(args, key, getattr(args, key).resolve())
    if not args.raw_dir.is_dir():
        parser.error("raw-dir目录不存在")
    if args.raw_dir == args.data_dir or args.raw_dir in args.data_dir.parents or args.raw_dir in args.run_dir.parents:
        parser.error("输出目录必须位于raw-dir之外，防止生成文件被再次选中")
    args.stages = [stage for stage in STAGES if stage in args.stages]
    try:
        selected, missing = select_sources(args.raw_dir, args.annotations)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    selected = selected[:args.limit] if args.limit else selected
    if not selected:
        parser.error("未选中输入JSON")
    if args.dry_run:
        print(json.dumps({"selected": [{"patient_id": uid, "source": str(path)} for uid, path in selected],
                          "missing_annotation_ids": missing, "workers": args.workers,
                          "stages": args.stages}, ensure_ascii=False, indent=2))
        return 0
    env = worker_env(args.embedder)
    if set(args.stages) & {"cga", "plan", "queries"} and not env.get("LLM_API_KEY"):
        parser.error("缺少LLM_API_KEY；仅列出任务可使用--dry-run")
    if set(args.stages) & {"cga", "plan"}:
        key = {"compatible": "EMBEDDING_API_KEY", "openai": "OPENAI_API_KEY"}.get(args.embedder)
        if key and not env.get(key):
            parser.error(f"缺少{key}")
    digest = hashlib.sha256()
    for path in sorted(list(ROOT.glob("*.py")) + list((ROOT / "scripts").glob("*.py")) +
                       list((ROOT / "prompts").glob("*")) + [ROOT / "config/model_routes.json"]):
        if path.is_file():
            digest.update(path.relative_to(ROOT).as_posix().encode())
            digest.update(path.read_bytes())
    args.code_sha256 = digest.hexdigest()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    import fcntl
    run_lock = (args.run_dir / ".run.lock").open("a")
    try:
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("run-dir已被另一批处理占用；请勿同时运行两份任务")
    report = {"started_at": datetime.now().isoformat(), "selected": len(selected),
              "missing_annotation_ids": missing, "workers": args.workers,
              "stages": args.stages, "results": []}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_patient, uid, path, args, env): uid for uid, path in selected}
        for future in as_completed(futures):
            uid = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {"patient_id": uid, "status": "failed", "error": str(exc)}
            report["results"].append(result)
            report["completed"] = sum(row["status"] == "completed" for row in report["results"])
            report["failed"] = sum(row["status"] != "completed" for row in report["results"])
            atomic_json(args.run_dir / "batch_report.json", report)
            print(json.dumps({"patient_id": uid, "status": result["status"],
                              "completed": report["completed"], "failed": report["failed"]}, ensure_ascii=False), flush=True)
    return 1 if report.get("failed") else 0


if __name__ == "__main__":
    raise SystemExit(main())
