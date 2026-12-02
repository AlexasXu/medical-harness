"""In-process model routing policy for every LLM call.

The router is deliberately a Python module, not a separately deployed service.
It resolves ``task_type`` to a model/fallback chain and generation parameters.
``LLMClient`` remains the single execution gateway and writes the decision and
every attempt to the active trajectory episode.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional


DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "model_routes.json"


@dataclass(frozen=True)
class RouteDecision:
    route_id: str
    router_version: str
    task_type: str
    prompt_version: Optional[str]
    candidate_models: list[str]
    temperature: float
    max_tokens: int
    json_mode: bool
    reasoning_effort: Optional[str]
    policy_source: str

    @property
    def selected_model(self) -> str:
        return self.candidate_models[0]

    def as_payload(self) -> dict[str, Any]:
        return asdict(self)


class ModelRouter:
    """Resolve task-level model policies while preserving call-site overrides.

    Precedence for models:
    1. explicit ``LLMClient(model=...)`` override;
    2. ``MODEL_ROUTE_<TASK>_MODELS`` comma-separated environment override;
    3. route ``model_env`` / ``fallback_model_envs`` from the JSON policy;
    4. the normal ``LLM_MODEL`` / built-in default model.
    """

    def __init__(self, base_model: str, *, explicit_model: Optional[str] = None,
                 config_path: Optional[str | Path] = None):
        self.base_model = base_model
        self.explicit_model = explicit_model
        configured = config_path or os.environ.get("MODEL_ROUTES_FILE")
        self.config_path = Path(configured) if configured else DEFAULT_CONFIG_PATH
        self.config, self.policy_source = self._load_config()

    def _load_config(self) -> tuple[dict, str]:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("routes", {}), dict):
                raise ValueError("模型路由配置必须是含 routes 对象的 JSON")
            return data, str(self.config_path)
        except FileNotFoundError:
            return {"router_version": "model_router_v1", "default": {}, "routes": {}}, \
                "built_in_default"
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            # 路由配置故障不能阻断医疗业务；错误会通过 policy_source 进入轨迹。
            return {
                "router_version": "model_router_v1",
                "default": {},
                "routes": {},
                "config_error": f"{type(exc).__name__}: {exc}",
            }, f"invalid:{self.config_path}"

    @staticmethod
    def _task_env_key(task_type: str) -> str:
        return "MODEL_ROUTE_" + re.sub(r"[^A-Z0-9]+", "_", task_type.upper()) + "_MODELS"

    @staticmethod
    def _dedupe(values: list[str]) -> list[str]:
        return list(dict.fromkeys(v.strip() for v in values if isinstance(v, str) and v.strip()))

    def _models(self, task_type: str, policy: dict) -> list[str]:
        if self.explicit_model:
            return [self.explicit_model]

        direct = os.environ.get(self._task_env_key(task_type), "")
        if direct.strip():
            return self._dedupe(direct.split(","))

        models: list[str] = []
        model_env = str(policy.get("model_env") or "").strip()
        if model_env and os.environ.get(model_env):
            models.append(os.environ[model_env])
        for env_name in policy.get("fallback_model_envs") or []:
            if isinstance(env_name, str) and os.environ.get(env_name):
                models.append(os.environ[env_name])
        for literal in policy.get("models") or []:
            if literal == "$default":
                models.append(self.base_model)
            elif isinstance(literal, str):
                models.append(literal)
        models.extend(x for x in os.environ.get("LLM_FALLBACK_MODELS", "").split(",") if x.strip())
        models.append(self.base_model)
        return self._dedupe(models)

    def resolve(
        self,
        task_type: Optional[str],
        *,
        prompt_version: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
    ) -> RouteDecision:
        task = task_type or "unclassified"
        defaults = self.config.get("default") or {}
        task_policy = (self.config.get("routes") or {}).get(task) or {}
        policy = {**defaults, **task_policy}

        if reasoning_effort is None:
            # Presence (including an empty value) is an explicit deployment override.
            # This matters for endpoints where reasoning consumes the entire output
            # budget: ``LLM_REASONING_EFFORT=""`` must be able to disable it.
            if "LLM_REASONING_EFFORT" in os.environ:
                reasoning_effort = os.environ.get("LLM_REASONING_EFFORT")
            else:
                reasoning_effort = policy.get("reasoning_effort", "low")
        reasoning_effort = str(reasoning_effort).strip() if reasoning_effort else None

        return RouteDecision(
            route_id=f"rte_{uuid.uuid4().hex}",
            router_version=str(self.config.get("router_version") or "model_router_v1"),
            task_type=task,
            prompt_version=prompt_version or policy.get("prompt_version"),
            candidate_models=self._models(task, policy),
            temperature=float(policy.get("temperature", 0.3) if temperature is None else temperature),
            max_tokens=int(policy.get("max_tokens", 2048) if max_tokens is None else max_tokens),
            json_mode=bool(policy.get("json_mode", False) if json_mode is None else json_mode),
            reasoning_effort=reasoning_effort,
            policy_source=self.policy_source,
        )


def route_catalog(base_model: str) -> list[RouteDecision]:
    """Return resolved routes for inspection scripts and deployment checks."""
    router = ModelRouter(base_model)
    tasks = sorted((router.config.get("routes") or {}).keys())
    return [router.resolve(task) for task in tasks]
