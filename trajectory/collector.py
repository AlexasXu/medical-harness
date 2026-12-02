"""Lightweight patient-level trajectory store.

The business service owns episodes and outcomes. Model calls append ``model_run``
events to the active episode through a context variable, so nested modules do not
need to pass trace identifiers through every function signature.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional


_TRACE_CONTEXT: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "harness_trace_context", default=None
)
_WRITE_LOCK = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _redact(value: Any) -> Any:
    """Best-effort log redaction; source patient records remain in the business store."""
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    if not isinstance(value, str):
        return value
    value = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "[手机号已脱敏]", value)
    value = re.sub(r"(?<!\w)\d{17}[\dXx](?!\w)", "[身份证已脱敏]", value)
    return value


class TrajectoryCollector:
    """Append-only JSONL trajectory storage scoped to one pseudonymous patient key."""

    def __init__(self, patient_key: str, data_dir: str | Path = "patient_data"):
        self.patient_key = patient_key
        self.root = Path(data_dir) / patient_key / "trajectory"
        self.root.mkdir(parents=True, exist_ok=True)
        self.episodes_path = self.root / "episodes.jsonl"
        self.events_path = self.root / "events.jsonl"
        self.feedback_path = self.root / "human_feedback.jsonl"
        self.outcomes_path = self.root / "outcomes.jsonl"

    def append_episode(self, episode: dict) -> None:
        self._append(self.episodes_path, episode)

    def append_event(self, event: dict) -> None:
        self._append(self.events_path, event)

    def record_human_feedback(self, episode_id: str, *, reviewer_key: str,
                              decision: str, feedback: str = "",
                              score: Optional[float] = None,
                              metadata: Optional[dict] = None) -> str:
        feedback_id = _id("fb")
        self._append(self.feedback_path, {
            "schema_version": "1.0", "feedback_id": feedback_id,
            "episode_id": episode_id, "patient_key": self.patient_key,
            "reviewer_key": reviewer_key, "decision": decision,
            "feedback": feedback, "score": score,
            "metadata": metadata or {}, "created_at": _now(),
        })
        return feedback_id

    def record_outcome(self, episode_id: str, *, outcome_type: str,
                       value: Any, observed_at: Optional[str] = None,
                       metadata: Optional[dict] = None) -> str:
        outcome_id = _id("out")
        self._append(self.outcomes_path, {
            "schema_version": "1.0", "outcome_id": outcome_id,
            "episode_id": episode_id, "patient_key": self.patient_key,
            "outcome_type": outcome_type, "value": value,
            "observed_at": observed_at or _now(), "metadata": metadata or {},
        })
        return outcome_id

    @staticmethod
    def _append(path: Path, payload: dict) -> None:
        line = json.dumps(_redact(payload), ensure_ascii=False, separators=(",", ":"))
        with _WRITE_LOCK, path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def current_trace_context() -> Optional[dict]:
    ctx = _TRACE_CONTEXT.get()
    return dict(ctx) if ctx else None


def record_event(event_type: str, payload: Optional[dict] = None, **fields: Any) -> Optional[str]:
    """Append an event to the active episode. No active context means a safe no-op."""
    ctx = _TRACE_CONTEXT.get()
    if not ctx:
        return None
    event_id = _id("evt")
    event = {
        "schema_version": "1.0",
        "event_id": event_id,
        "trace_id": ctx["trace_id"],
        "episode_id": ctx["episode_id"],
        "conversation_id": ctx.get("conversation_id"),
        "patient_key": ctx["patient_key"],
        "event_type": event_type,
        "occurred_at": _now(),
        "payload": payload or {},
        **fields,
    }
    ctx["collector"].append_event(event)
    return event_id


@contextmanager
def start_episode(
    patient_key: str,
    episode_type: str,
    *,
    data_dir: str | Path = "patient_data",
    conversation_id: Optional[str] = None,
    episode_id: Optional[str] = None,
    metadata: Optional[dict] = None,
) -> Iterator[dict]:
    """Create an episode and make its identifiers available to all nested model calls."""
    collector = TrajectoryCollector(patient_key, data_dir)
    ctx = {
        "patient_key": patient_key,
        "trace_id": _id("trc"),
        "episode_id": episode_id or _id("ep"),
        "conversation_id": conversation_id,
        "episode_type": episode_type,
        "collector": collector,
    }
    collector.append_episode({
        "schema_version": "1.0",
        "trace_id": ctx["trace_id"],
        "episode_id": ctx["episode_id"],
        "conversation_id": conversation_id,
        "patient_key": patient_key,
        "episode_type": episode_type,
        "status": "started",
        "started_at": _now(),
        "metadata": metadata or {},
    })
    token = _TRACE_CONTEXT.set(ctx)
    try:
        yield dict(ctx)
    except Exception as exc:
        record_event("episode_error", {"error_type": type(exc).__name__, "message": str(exc)[:1000]})
        collector.append_episode({
            "schema_version": "1.0", "trace_id": ctx["trace_id"],
            "episode_id": ctx["episode_id"], "conversation_id": conversation_id,
            "patient_key": patient_key, "episode_type": episode_type,
            "status": "failed", "ended_at": _now(),
        })
        raise
    else:
        collector.append_episode({
            "schema_version": "1.0", "trace_id": ctx["trace_id"],
            "episode_id": ctx["episode_id"], "conversation_id": conversation_id,
            "patient_key": patient_key, "episode_type": episode_type,
            "status": "completed", "ended_at": _now(),
        })
    finally:
        _TRACE_CONTEXT.reset(token)


def content_record(text: str) -> dict:
    """Store content locally by default; allow privacy-sensitive deployments to keep hashes only."""
    result = {"chars": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()}
    if os.environ.get("TRAJECTORY_STORE_CONTENT", "1") not in {"0", "false", "False"}:
        result["content"] = text
    return result
