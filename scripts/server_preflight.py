#!/usr/bin/env python3
"""Read-only deployment checks. Never prints keys or calls a remote model."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="不要求远程接口密钥")
    parser.add_argument("--forecast", action="store_true", help="额外检查torch和duckdb")
    parser.add_argument("--embedder", choices=["hash", "compatible", "openai"], default="hash",
                        help="检查选定向量服务的密钥；离线默认 hash")
    args = parser.parse_args()
    errors, warnings = [], []
    packages = ["numpy", "pydantic", "openai", "streamlit", "faiss", "pandas", "httpx", "requests", "jsonschema"]
    if args.forecast:
        packages += ["torch", "duckdb"]
    missing = [name for name in packages if importlib.util.find_spec(name) is None]
    if missing:
        errors.append("缺少依赖：" + ", ".join(missing))
    if sys.version_info < (3, 9):
        errors.append("Python版本过低；服务器使用Python 3.11")
    if not args.offline:
        keys = ["LLM_API_URL", "LLM_API_KEY", "LLM_MODEL"]
        if args.embedder == "compatible":
            keys.extend(("EMBEDDING_API_URL", "EMBEDDING_API_KEY", "EMBEDDING_MODEL"))
        elif args.embedder == "openai":
            keys.append("OPENAI_API_KEY")
        for key in keys:
            if not os.environ.get(key):
                errors.append(f"缺少 {key}")
        if not os.environ.get("LLM_REASONING_EFFORT", "low").strip():
            errors.append("LLM_REASONING_EFFORT为空，会关闭推理参数")
    for name in ("LLM_MAX_CONCURRENCY", "LLM_MAX_CONTEXT_CHARS"):
        try:
            value = int(os.environ.get(name, "5" if name.endswith("CONCURRENCY") else "0"))
            if name.endswith("CONCURRENCY") and not 1 <= value <= 5:
                errors.append("LLM_MAX_CONCURRENCY应为1—5")
            if name.endswith("CHARS") and value != 0:
                warnings.append("应用层上下文截断已启用；当前用户约定为0（完整上下文）")
        except ValueError:
            errors.append(f"{name}必须为整数")
    patients = Path(os.environ.get("HARNESS_DATA_DIR", ROOT / "patient_data"))
    knowledge = Path(os.environ.get("HARNESS_KNOWLEDGE_DIR", ROOT / "knowledge_base"))
    if not knowledge.exists() or not any(knowledge.glob("guideline*")):
        warnings.append("未发现指南索引；请迁移knowledge_base或从源文件构建")
    routes = Path(os.environ.get("MODEL_ROUTES_FILE", ROOT / "config/model_routes.json"))
    try:
        policy = json.loads(routes.read_text())
        if not isinstance(policy.get("routes"), dict):
            errors.append("路由配置缺少routes对象")
    except (OSError, ValueError):
        errors.append("模型路由文件缺失或JSON无效")
    medical_enabled = os.environ.get("MEDICAL_API_ENABLED", "0").lower() in {"1", "true", "yes"}
    medical_bindings = 0
    if medical_enabled:
        if not os.environ.get("MEDICAL_API_BASE_URL"):
            errors.append("启用在线档案工具但缺少MEDICAL_API_BASE_URL")
        if not os.environ.get("MEDICAL_API_ENDPOINTS_FILE"):
            errors.append("启用在线档案工具但缺少 MEDICAL_API_ENDPOINTS_FILE")
        mapping_file = os.environ.get("MEDICAL_API_PATIENT_MAP_FILE")
        if mapping_file:
            try:
                mappings = json.loads(Path(mapping_file).read_text())
                if not isinstance(mappings.get("patients"), dict):
                    raise ValueError()
                medical_bindings += len(mappings["patients"])
            except (OSError, ValueError, AttributeError):
                errors.append("在线居民映射文件缺失或格式无效")
        medical_bindings += len(list(patients.glob("*/medical_api.json")))
        if medical_bindings == 0:
            warnings.append("已启用在线工具但尚无居民center_id映射；聊天仍只使用本地数据")
    provider = urlsplit(os.environ.get("LLM_API_URL", ""))
    safe_provider = urlunsplit((provider.scheme, provider.netloc.rsplit("@", 1)[-1], provider.path, "", ""))
    print(json.dumps({
        "ok": not errors, "python": platform.python_version(),
        "platform": platform.system(), "offline": args.offline,
        "model": os.environ.get("LLM_MODEL", "configured-model"),
        "role_models": {"resident_simulator": os.environ.get("LLM_SIMULATOR_MODEL", os.environ.get("LLM_MODEL", "configured-model")),
                        "harness_agent": os.environ.get("LLM_AGENT_MODEL", os.environ.get("LLM_MODEL", "configured-model"))},
        "llm_api_url": safe_provider,
        "embedder": args.embedder,
        "key_configured": {k: bool(os.environ.get(k)) for k in ("LLM_API_KEY", "EMBEDDING_API_KEY", "OPENAI_API_KEY")},
        "patient_data_dir": str(patients), "knowledge_dir": str(knowledge),
        "patient_count": len(list(patients.glob("*/cga_profile.json"))),
        "medical_api": {"enabled": medical_enabled, "binding_entries": medical_bindings},
        "errors": errors, "warnings": warnings,
    }, ensure_ascii=False, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
