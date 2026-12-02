"""LLM 客户端：默认走 compatible configured-model（OpenAI 兼容接口），
调用失败/不可达时降级为离线 Mock 模式（不产生真实推理，仅验证检索→拼prompt→guardrail→写回链路）。

端点可通过环境变量覆盖：LLM_API_URL / LLM_API_KEY / LLM_MODEL
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

from model_router import ModelRouter, RouteDecision

# ---- 默认端点配置（用户指定）----
DEFAULT_LLM = {
    "api_url": "",
    "api_key": "",
    "model": "configured-model",
}

# 输入上下文默认不做应用层字符截断；由目标模型自身的上下文窗口负责限制。
# 如生产部署需要保护成本，可显式设置 LLM_MAX_CONTEXT_CHARS 为正整数。
MAX_CONTEXT_CHARS = int(os.environ.get("LLM_MAX_CONTEXT_CHARS", "0"))

_CONCURRENCY_LOCK = threading.Lock()
_CONCURRENCY_LIMIT = None
_CONCURRENCY_SEMAPHORE = None


@contextmanager
def model_call_slot():
    """Bound concurrent remote requests in this process (default 5)."""
    global _CONCURRENCY_LIMIT, _CONCURRENCY_SEMAPHORE
    limit = max(1, int(os.environ.get("LLM_MAX_CONCURRENCY", "5")))
    with _CONCURRENCY_LOCK:
        if _CONCURRENCY_SEMAPHORE is None or _CONCURRENCY_LIMIT != limit:
            _CONCURRENCY_LIMIT = limit
            _CONCURRENCY_SEMAPHORE = threading.BoundedSemaphore(limit)
        semaphore = _CONCURRENCY_SEMAPHORE
    semaphore.acquire()
    try:
        yield limit
    finally:
        semaphore.release()


def cap_messages(messages: list[dict], limit: int = MAX_CONTEXT_CHARS) -> list[dict]:
    """按字符上限收口消息列表：system 永远保留，从最旧的非 system 消息开始截断/丢弃。"""
    if limit <= 0:
        return messages
    def message_size(message: dict) -> int:
        content = message.get("content")
        size = len(content) if isinstance(content, str) else 0
        if message.get("tool_calls"):
            size += len(json.dumps(message["tool_calls"], ensure_ascii=False))
        return size

    total = sum(message_size(m) for m in messages)
    if total <= limit:
        return messages
    kept: list[tuple[int, dict]] = [
        (i, m) for i, m in enumerate(messages) if m["role"] == "system"]
    budget = limit - sum(message_size(m) for _, m in kept)
    if budget <= 0:
        budget = 2000
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m["role"] == "system":
            continue
        if budget <= 0:
            break
        size = message_size(m)
        c = m.get("content") if isinstance(m.get("content"), str) else ""
        if size <= budget:
            kept.append((i, m))
            budget -= size
        else:
            # Do not split assistant/tool protocol messages; an incomplete tool-call
            # pair is invalid for OpenAI-compatible endpoints.
            if m["role"] not in ("assistant", "tool") and budget > 0:
                truncated = dict(m)
                truncated["content"] = c[:budget] + "…[上下文截断]"
                kept.append((i, truncated))
            budget = 0
    return [m for _, m in sorted(kept, key=lambda item: item[0])]


@dataclass
class LLMResult:
    text: str
    mode: str  # "remote" | "mock" | "error"
    model: str
    error: str | None = None
    run_id: str | None = None
    usage: dict | None = None
    route_id: str | None = None
    tool_calls: list[dict] = field(default_factory=list)
    tool_calling_supported: bool = True


class LLMClient:
    def __init__(self, model: str | None = None, mode: str = "auto", mock_on_error: bool = True,
                 routes_file: str | None = None):
        self.api_url = os.environ.get("LLM_API_URL", DEFAULT_LLM["api_url"]) if mode != "mock" else ""
        self.api_key = os.environ.get("LLM_API_KEY", DEFAULT_LLM["api_key"]) if mode != "mock" else ""
        self.model = model or os.environ.get("LLM_MODEL", DEFAULT_LLM["model"])
        self.mock_on_error = mock_on_error
        self.mode = mode  # auto | remote | mock；auto 失败后降级并置为 mock
        if mode != "mock" and not (self.api_url and self.api_key):
            if mode != "auto" or not mock_on_error:
                raise ValueError("远程模型需要显式设置 LLM_API_URL 和 LLM_API_KEY")
            self.mode = "mock"
            self.api_url = self.api_key = ""
        self.router = ModelRouter(self.model, explicit_model=model, config_path=routes_file)

    # ---------- 主入口 ----------
    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None, json_mode: bool | None = None,
             reasoning_effort: str | None = None,
             task_type: str | None = None,
             prompt_version: str | None = None,
             tools: list[dict] | None = None,
             tool_choice: str | dict | None = None) -> LLMResult:
        """Resolve one task route, execute its model chain and persist the full trace.

        Call-site parameters override the route policy. Unspecified values come from
        ``config/model_routes.json``. ``reasoning_effort`` defaults to ``low`` and
        may be disabled with an empty ``LLM_REASONING_EFFORT``.
        """
        started = time.perf_counter()
        run_id = f"run_{uuid.uuid4().hex}"
        decision = self.router.resolve(
            task_type,
            prompt_version=prompt_version,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            reasoning_effort=reasoning_effort,
        )
        self._record_route_decision(decision, run_id)
        attempts: list[dict] = []

        if self.mode == "mock":
            result = self._mock_reply(messages, decision.json_mode, decision.selected_model)
            attempt = self._attempt_payload(
                decision, run_id, 1, decision.selected_model, "mock", 0.0,
                reasoning_effort=decision.reasoning_effort,
            )
            attempts.append(attempt)
            self._record_attempt(attempt)
            return self._record_run(result, run_id, started, messages, decision, attempts)

        messages = cap_messages(messages)  # 上下文窗口上限收口（50000 字符）

        try:
            from openai import OpenAI
            client = OpenAI(base_url=self.api_url, api_key=self.api_key, timeout=180)
            client_error = None
        except Exception as exc:
            client = None
            client_error = exc

        last_e: Exception | None = client_error
        attempt_no = 0
        for model_index, routed_model in enumerate(decision.candidate_models):
            active_reasoning = decision.reasoning_effort
            active_tools = tools
            active_tool_choice = tool_choice
            tools_downgraded = False
            for retry in range(3):
                attempt_no += 1
                attempt_started = time.perf_counter()
                try:
                    if client_error is not None:
                        raise client_error
                    result = self._call_once(
                        client, routed_model, messages, decision.temperature,
                        decision.max_tokens, decision.json_mode, active_reasoning,
                        active_tools, active_tool_choice,
                    )
                    result.tool_calling_supported = not tools_downgraded
                    attempt = self._attempt_payload(
                        decision, run_id, attempt_no, routed_model, "success",
                        (time.perf_counter() - attempt_started) * 1000,
                        reasoning_effort=active_reasoning,
                    )
                    attempts.append(attempt)
                    self._record_attempt(attempt)
                    return self._record_run(result, run_id, started, messages, decision, attempts)
                except Exception as exc:
                    last_e = exc
                    msg = str(exc)
                    lower_msg = msg.lower()
                    retry_without_tools = bool(active_tools and any(
                        token in lower_msg for token in ("tool", "function")
                    ) and any(token in lower_msg for token in (
                        "unexpected", "unknown", "not supported", "unsupported",
                        "invalid parameter", "extra inputs",
                    )))
                    retry_without_reasoning = bool(active_reasoning and retry == 0 and any(
                        k in lower_msg for k in (
                            "reasoning_effort", "unexpected", "unknown parameter",
                            "not supported", "invalid parameter",
                        )))
                    retry_connection = exc.__class__.__name__ == "APIConnectionError" and retry == 0
                    will_retry = retry_without_tools or retry_without_reasoning or retry_connection
                    next_model = routed_model if will_retry else (
                        decision.candidate_models[model_index + 1]
                        if model_index + 1 < len(decision.candidate_models) else None
                    )
                    attempt = self._attempt_payload(
                        decision, run_id, attempt_no, routed_model, "failed",
                        (time.perf_counter() - attempt_started) * 1000,
                        reasoning_effort=active_reasoning,
                        error=exc, will_retry=will_retry,
                        fallback_to=next_model or ("mock" if self.mock_on_error else None),
                    )
                    attempts.append(attempt)
                    self._record_attempt(attempt)
                    if retry_without_tools:
                        print("[llm] 端点可能不支持原生 tool calling，切换兼容模式…")
                        active_tools = None
                        active_tool_choice = None
                        tools_downgraded = True
                        continue
                    if retry_without_reasoning:
                        print("[llm] 端点可能不支持 reasoning_effort，去掉该参数重试…")
                        active_reasoning = None
                        continue
                    if retry_connection:
                        print(f"[llm] 模型 {routed_model} 连接失败，2 秒后重试…")
                        time.sleep(2)
                        continue
                    break

        e = last_e or RuntimeError("模型路由没有可执行候选模型")
        if not self.mock_on_error:
            failed = LLMResult(text="", mode="error", model=decision.candidate_models[-1],
                               error=f"{e.__class__.__name__}: {e}")
            self._record_run(failed, run_id, started, messages, decision, attempts)
            raise e
        print(f"\n[llm] 远端调用失败（{e.__class__.__name__}: {e}），降级为 mock 模式")
        self.mode = "mock"
        result = self._mock_reply(messages, decision.json_mode, decision.candidate_models[-1])
        result.error = f"{e.__class__.__name__}: {e}"
        attempt_no += 1
        attempt = self._attempt_payload(
            decision, run_id, attempt_no, result.model, "mock_fallback", 0.0,
            reasoning_effort=None, error=e,
        )
        attempts.append(attempt)
        self._record_attempt(attempt)
        return self._record_run(result, run_id, started, messages, decision, attempts)

    def _record_route_decision(self, decision: RouteDecision, run_id: str) -> None:
        try:
            from trajectory.collector import record_event
            record_event("model_route_decision", {"run_id": run_id, **decision.as_payload()})
        except Exception as trace_error:
            print(f"[trajectory] model_route_decision 记录失败，不影响业务：{trace_error}")

    def _attempt_payload(self, decision: RouteDecision, run_id: str, attempt_no: int,
                         model: str, status: str, latency_ms: float, *,
                         reasoning_effort: str | None, error: Exception | None = None,
                         will_retry: bool = False, fallback_to: str | None = None) -> dict:
        return {
            "attempt_id": f"att_{uuid.uuid4().hex}",
            "run_id": run_id,
            "route_id": decision.route_id,
            "attempt_no": attempt_no,
            "provider": "" if status in {"mock", "mock_fallback"} else self.api_url,
            "model": model,
            "status": status,
            "reasoning_effort": reasoning_effort,
            "latency_ms": round(latency_ms, 2),
            "will_retry": will_retry,
            "fallback_to": fallback_to,
            "error_type": type(error).__name__ if error else None,
            "error": str(error)[:1000] if error else None,
        }

    @staticmethod
    def _record_attempt(attempt: dict) -> None:
        try:
            from trajectory.collector import record_event
            record_event("model_attempt", attempt)
        except Exception as trace_error:
            print(f"[trajectory] model_attempt 记录失败，不影响业务：{trace_error}")

    def _record_run(self, result, run_id, started, messages,
                    decision: RouteDecision, attempts: list[dict]):
        """Model-gateway observability hook; no active episode is a no-op."""
        result.run_id = run_id
        result.route_id = decision.route_id
        try:
            from trajectory.collector import content_record, record_event
            prompt_text = json.dumps(messages, ensure_ascii=False)
            record_event("model_run", {
                "run_id": run_id,
                "route_id": decision.route_id,
                "router_version": decision.router_version,
                "task_type": decision.task_type,
                "prompt_version": decision.prompt_version,
                "provider": self.api_url,
                "model": result.model,
                "mode": result.mode,
                "parameters": {
                    "temperature": decision.temperature, "max_tokens": decision.max_tokens,
                    "json_mode": decision.json_mode,
                    "reasoning_effort": decision.reasoning_effort,
                },
                "candidate_models": decision.candidate_models,
                "attempt_ids": [a["attempt_id"] for a in attempts],
                "attempt_count": len(attempts),
                "prompt": content_record(prompt_text),
                "response": content_record(result.text),
                "tool_calls": result.tool_calls,
                "tool_calling_supported": result.tool_calling_supported,
                "usage": result.usage or {},
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": result.error,
            })
        except Exception as trace_error:
            print(f"[trajectory] model_run 记录失败，不影响业务：{trace_error}")
        return result

    def _call_once(self, client, model, messages, temperature, max_tokens,
                   json_mode, reasoning_effort, tools=None, tool_choice=None) -> LLMResult:
        output_ceiling = max(max_tokens, int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "32000")))
        kwargs = dict(model=model, messages=messages, temperature=temperature,
                      max_tokens=max_tokens, stream=False)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice or "auto"
        for _ in range(3):
            with model_call_slot():
                resp = client.chat.completions.create(**kwargs)
            message = resp.choices[0].message
            text = (message.content or "").strip()
            tool_calls = []
            for call in (getattr(message, "tool_calls", None) or []):
                function = getattr(call, "function", None)
                tool_calls.append({
                    "id": getattr(call, "id", "") or f"call_{uuid.uuid4().hex}",
                    "type": getattr(call, "type", "function") or "function",
                    "function": {
                        "name": getattr(function, "name", "") if function else "",
                        "arguments": getattr(function, "arguments", "{}") if function else "{}",
                    },
                })
            fr = getattr(resp.choices[0], "finish_reason", None)
            if (text or tool_calls) and fr != "length":
                usage = getattr(resp, "usage", None)
                usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else {}
                return LLMResult(text=text, mode="remote", model=model,
                                 usage=usage_dict, tool_calls=tool_calls)
            if fr == "length" and kwargs["max_tokens"] < output_ceiling:
                # 推理模型可能吃满 max_tokens 导致输出为空或被截断：放大重试
                kwargs["max_tokens"] = min(kwargs["max_tokens"] * 2, output_ceiling)
                print("[llm] 输出被截断/为空（finish=length），max_tokens 放大重试…")
                continue
            if not text and not tool_calls:
                raise RuntimeError(f"远端返回空内容（finish_reason={fr}）")
            usage = getattr(resp, "usage", None)
            usage_dict = usage.model_dump() if hasattr(usage, "model_dump") else {}
            return LLMResult(text=text, mode="remote", model=model,
                             usage=usage_dict)
        raise RuntimeError(f"max_tokens 已放大到上限 {output_ceiling} 仍被截断")

    # ---------- 离线兜底 ----------
    def _mock_reply(self, messages: list[dict], json_mode: bool,
                    model: str | None = None) -> LLMResult:
        """不调用任何模型：把已拼装好的上下文内容反射出来，便于人工检查检索质量。"""
        user_msg = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if json_mode:
            return LLMResult(
                text=json.dumps({"mock": True, "note": "offline", "user": user_msg[:200]},
                                ensure_ascii=False),
                mode="mock", model=model or self.model,
            )
        # 提取结果块（用户信息检索结果 / 医学知识检索结果）里的条目，展示召回是否相关
        recall_lines = []
        for line in user_msg.splitlines():
            line = line.strip()
            if line.startswith("•") or line.startswith("## "):
                recall_lines.append(line)
        head = recall_lines[:8]
        return LLMResult(
            text=(
                "【离线 Mock 回复 —— 远端 LLM 不可达，以下仅展示本次检索→prompt 管线结果，非真实推理】\n\n"
                "本轮检索召回的相关既往事件：\n"
                + ("\n".join(head) if head else "  （无召回）")
                + "\n\n请在配置好网络/端点后重跑以获得真实管理方案。"
            ),
            mode="mock", model=model or self.model,
        )


# ==================== Guardrail（demo 保留两条最基本规则） ====================

# 1) 禁止确定性诊断表述
DIAGNOSIS_PATTERNS = [
    r"确诊[为]?\s*[^，。；,.、\s]{2,14}(症|病|癌|综合征)",
    r"诊断为\s*[^，。；,.、\s]{2,14}(症|病|癌|综合征)",
    r"(?:患有|罹患)\s*[^，。；,.、\s]{2,14}(症|病|癌|综合征)",
]

def check_diagnosis_statements(text: str) -> list[str]:
    """扫描输出中的确定性诊断表述，返回命中的原文片段（含上下文）。"""
    hits: list[str] = []
    for pat in DIAGNOSIS_PATTERNS:
        for m in re.finditer(pat, text):
            ctx = text[max(0, m.start() - 10):m.end() + 10].replace("\n", " ")
            if ctx not in hits:
                hits.append(ctx)
    return hits


def soften_output(text: str, hits: list[str]) -> str:
    """对命中确定性诊断表述的输出追加复核提示（不改写原文）。"""
    if not hits:
        return text
    flagged = "\n".join(f"  - 「{h}」" for h in hits[:5])
    return text + (
        "\n\n---\n⚠️ Guardrail：以下表述属于确定性诊断，超出原始记录证据范围，已标记待人工复核：\n" + flagged
    )


# 2) 低 confidence 信息不作为决策依据
def low_confidence_entries(entries: list[dict], threshold: float = 0.6) -> list[dict]:
    return [e for e in entries if e.get("confidence", 1.0) < threshold]


def guardrail_system_note() -> str:
    return (
        "# 安全边界（必须遵守）\n"
        "1. 禁止确定性诊断表述：不得输出「确诊」「诊断为」「患有…」等结论，只能复述和归纳原始记录中的客观事实。\n"
        "2. 低置信度信息（confidence < 0.6）不得作为决策依据，只能标注「信息可信度较低」后转述。\n"
        "3. 引用既往事件时必须注明日期与来源（随访/评估/就诊），不得编造证据。\n"
        "4. 内容涉及紧急情况（意识障碍、严重缺氧、剧烈疼痛等）时，必须附加「建议立即联系家属并就医 / 呼叫120」的行动提示。\n"
        "5. 仅患者档案中标注为「当前生效（已确认）」的管理方案可作为照护执行依据；任何草稿/未确认/已淘汰方案一律不得作为执行依据。\n"
    )


# ==================== 事件分层摘要（层①：事件级摘要，供 build / 增量录入复用） ====================

EVENT_SUMMARIES_PROMPT = (
    "你是老年医养机构的护理记录摘要员。把下列原始事件记录逐条压缩为结构化摘要。\n"
    "要求：\n"
    "- summary：一句话概括（≤40字），保留关键时间、数值、状态变化\n"
    "- key_points：2-4 条要点（含具体数值/时间/处置）\n"
    "- category：简短类型标签（如 随访/评估/急诊/体征/用药/死亡/基本信息，≤4字）\n"
    "只输出一个 JSON 对象，key 为事件id："
    '{"<event_id>": {"summary": "...", "key_points": ["..."], "category": "..."}}'
)


def summarize_events(llm, events: list[dict]) -> dict:
    """批量给事件生成分层摘要（单次调用，key=event_id）。LLM 不可达/解析失败返回 {}（调用方回退）。"""
    listing = "\n".join(
        f"[{e['event_id']} {e['occurred_at'][:10]} {e['event_type']}] {(e['raw'] or '')[:600]}"
        for e in events)
    msgs = [
        {"role": "system", "content": EVENT_SUMMARIES_PROMPT},
        {"role": "user", "content": f"事件列表（共 {len(events)} 条）：\n{listing}"},
    ]
    res = llm.chat(msgs, temperature=0.2, max_tokens=8000, json_mode=True,
                   task_type="event_summarization", prompt_version="event_summary_v1")
    if res.mode == "mock":
        return {}
    data = extract_json(res.text)
    if not isinstance(data, dict):
        return {}
    out = {}
    for k, v in data.items():
        if isinstance(v, dict) and v.get("summary"):
            out[k] = {
                "summary": str(v["summary"]).strip()[:80],
                "key_points": [str(p).strip()[:120] for p in (v.get("key_points") or [])][:4],
                "category": str(v.get("category") or "").strip()[:6],
            }
    return out


def extract_json(text: str):
    """从 LLM 输出中宽松提取第一个 JSON 对象（容忍 ```json 围栏 / 前后杂文）。"""
    if not text:
        return None
    text = text.strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if m:
        text = m.group(1).strip()
    # 找第一个 { 到最后一个 }（平衡括号）
    start, end, depth = -1, -1, 0
    for i, ch in enumerate(text):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                end = i
                break
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
