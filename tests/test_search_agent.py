import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import httpx

from llm_client import LLMResult
from search_agent import answer_with_search_tools
from search_tool import SearchResult, validate_search_arguments
from medical_api_tools import MedicalAPITools, PatientBinding


class FakeEngine:
    def __init__(self):
        self.calls = []

    def search(self, keywords, domain):
        self.calls.append({"keywords": keywords, "domain": domain})
        return [SearchResult(
            domain=domain, kind="episodic" if domain == "user" else "knowledge",
            title="最近血压" if domain == "user" else "高血压家庭监测",
            content="2026-08-10 血压152/94 mmHg" if domain == "user" else "规范测量并记录",
            source="event_bp_001" if domain == "user" else "guide_htn_001",
            confidence=0.9, score=0.8, occurred_at="2026-08-10" if domain == "user" else "",
        )]


class NativeToolLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if len(self.calls) == 1:
            return LLMResult(
                text="", mode="remote", model="test-model",
                tool_calls=[{
                    "id": "call_search_1", "type": "function",
                    "function": {
                        "name": "search_health_context",
                        "arguments": json.dumps({
                            "keywords": ["最近血压", "家庭记录"], "domain": "user"},
                            ensure_ascii=False),
                    },
                }],
            )
        return LLMResult(text="根据2026-08-10的记录……", mode="remote", model="test-model")


class CompatibilityLLM:
    def __init__(self):
        self.calls = []

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, "kwargs": kwargs})
        if kwargs.get("tools"):
            return LLMResult(
                text="未使用工具的回答", mode="remote", model="legacy-model",
                tool_calling_supported=False,
            )
        if kwargs.get("json_mode"):
            return LLMResult(text=json.dumps({
                "searches": [{"keywords": ["血压记录"], "domain": "user"}]
            }, ensure_ascii=False), mode="remote", model="legacy-model")
        return LLMResult(text="兼容模式最终回答", mode="remote", model="legacy-model")


class SearchAgentTests(unittest.TestCase):
    def medical_tools(self, handler=None):
        return MedicalAPITools(PatientBinding("local-a", "upstream-a"),
                               "https://ehr.example/", as_of="2026-10-22",
                               config_path=Path(__file__).resolve().parents[1] / "config/medical_api_endpoints.example.json",
                               transport=httpx.MockTransport(handler or (lambda _: httpx.Response(200, json={
                                   "code": "0", "data": [{"visit_id": "v1", "visit_time": "2026-10-01", "ill_names": "高血压"}]}))))

    def test_search_arguments_are_allowlisted_and_bounded(self):
        parsed = validate_search_arguments({
            "domain": "user",
            "keywords": [" 血压  ", "血压", "a" * 80, 123, "体征", "多余"],
            "ignored": "must not pass through",
        })
        self.assertEqual(parsed["domain"], "user")
        self.assertEqual(parsed["keywords"][0], "血压")
        self.assertLessEqual(len(parsed["keywords"]), 5)
        self.assertTrue(all(len(keyword) <= 40 for keyword in parsed["keywords"]))
        self.assertNotIn("ignored", parsed)
        with self.assertRaises(ValueError):
            validate_search_arguments({"domain": "internet", "keywords": ["血压"]})

    def test_native_tool_call_is_executed_and_returned_as_tool_message(self):
        llm, engine = NativeToolLLM(), FakeEngine()
        turn = answer_with_search_tools(
            llm, engine, "system", [], "我最近血压怎么样？", ["高血压"])

        self.assertTrue(turn.native_tools)
        self.assertEqual(engine.calls, [{
            "keywords": ["最近血压", "家庭记录"], "domain": "user"}])
        self.assertEqual(turn.result.text, "根据2026-08-10的记录……")
        second_messages = llm.calls[1]["messages"]
        assistant = next(m for m in second_messages if m["role"] == "assistant")
        tool = next(m for m in second_messages if m["role"] == "tool")
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_search_1")
        self.assertEqual(tool["tool_call_id"], "call_search_1")
        self.assertIn("event_bp_001", tool["content"])
        self.assertEqual(turn.model_messages[-1]["content"], turn.result.text)
        self.assertTrue(turn.tool_definitions)
        execution = turn.tool_executions[0]
        self.assertEqual(execution["tool_call_id"], "call_search_1")
        self.assertEqual(execution["name"], "search_health_context")
        self.assertEqual(execution["arguments"]["domain"], "user")
        self.assertEqual(execution["result"]["results"][0]["source"], "event_bp_001")
        self.assertEqual(execution["status"], "success")
        self.assertTrue(execution["executed"])
        self.assertEqual(execution["execution_mode"], "native_tool_calling")
        self.assertGreaterEqual(execution["latency_ms"], 0)

    def test_unsupported_endpoint_uses_json_planner_compatibility(self):
        llm, engine = CompatibilityLLM(), FakeEngine()
        turn = answer_with_search_tools(
            llm, engine, "system", [], "血压如何？", ["高血压"])

        self.assertFalse(turn.native_tools)
        self.assertIn("不支持", turn.fallback_reason)
        self.assertEqual(engine.calls[0]["domain"], "user")
        self.assertEqual(turn.result.text, "兼容模式最终回答")
        self.assertEqual(turn.tool_executions[0]["execution_mode"], "json_compatibility")
        self.assertEqual(turn.tool_executions[0]["result"]["results"][0]["source"], "event_bp_001")
        self.assertFalse(any(m["role"] == "tool" for m in turn.model_messages))

    def test_medical_tool_is_registered_executed_and_returned_with_correct_name(self):
        class LLM:
            def __init__(self):
                self.calls = []

            def chat(self, messages, **kwargs):
                self.calls.append((list(messages), kwargs))
                if len(self.calls) == 1:
                    return LLMResult(text="", mode="remote", model="fake", tool_calls=[{
                        "id": "medical-1", "type": "function", "function": {
                            "name": "query_encounters", "arguments": '{"limit":1}'}}])
                return LLMResult(text="已查询到就诊记录", mode="remote", model="fake")
        llm = LLM()
        turn = answer_with_search_tools(llm, FakeEngine(), "system", [], "最近一次就诊？", [],
                                         medical_tools=self.medical_tools())
        names = [t["function"]["name"] for t in llm.calls[0][1]["tools"]]
        self.assertIn("query_encounters", names)
        self.assertIn("search_health_context", names)
        tool = next(m for m in llm.calls[1][0] if m["role"] == "tool")
        self.assertEqual(tool["name"], "query_encounters")
        self.assertEqual(tool["tool_call_id"], "medical-1")
        self.assertEqual(json.loads(tool["content"])["records"][0]["visit_id"], "v1")
        self.assertEqual(turn.tool_results[0]["name"], "query_encounters")
        execution = turn.tool_executions[0]
        self.assertEqual(execution["name"], "query_encounters")
        self.assertEqual(execution["arguments"], {"limit": 1})
        self.assertEqual(execution["result"]["records"][0]["visit_id"], "v1")

    def test_compatibility_endpoint_still_executes_bound_medical_query(self):
        class LLM:
            def chat(self, messages, **kwargs):
                if kwargs.get("tools"):
                    return LLMResult(text="", mode="remote", model="old", tool_calling_supported=False)
                if kwargs.get("json_mode"):
                    return LLMResult(text=json.dumps({"calls": [{"name": "query_encounters", "arguments": {"limit": 1}}]}), mode="remote", model="old")
                self.final = messages
                return LLMResult(text="兼容查询结果", mode="remote", model="old")
        llm = LLM()
        turn = answer_with_search_tools(llm, FakeEngine(), "system", [], "最近一次就诊？", [],
                                         medical_tools=self.medical_tools())
        self.assertFalse(turn.native_tools)
        self.assertEqual(turn.tool_results[0]["result"]["records"][0]["visit_id"], "v1")
        self.assertIn("medical_api:encounters:v1", llm.final[-1]["content"])
        self.assertEqual(turn.tool_executions[0]["name"], "query_encounters")
        self.assertEqual(turn.tool_executions[0]["execution_mode"], "json_compatibility")
        self.assertEqual(turn.tool_executions[0]["result"]["records"][0]["visit_id"], "v1")

    def test_failed_calls_consume_budget_and_return_error_not_empty_history(self):
        class LLM:
            def __init__(self):
                self.n = 0

            def chat(self, messages, **kwargs):
                self.n += 1
                if self.n == 1:
                    return LLMResult(text="", mode="remote", model="fake", tool_calls=[{
                        "id": f"call-{i}", "type": "function", "function": {
                            "name": "query_encounters", "arguments": '{}'}} for i in range(4)])
                self.final = messages
                return LLMResult(text="接口失败", mode="remote", model="fake")
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(503)
        llm = LLM()
        turn = answer_with_search_tools(llm, FakeEngine(), "system", [], "最近就诊？", [],
                                         max_tool_calls=1, medical_tools=self.medical_tools(handler))
        self.assertEqual(len(requests), 1)
        self.assertFalse(turn.tool_results[0]["result"]["ok"])
        self.assertEqual(turn.tool_results[0]["result"]["error"]["code"], "upstream_http_error")
        tools = [m for m in llm.final if m["role"] == "tool"]
        self.assertEqual(len(tools), 4)
        self.assertTrue(all(not json.loads(m["content"])["ok"] for m in tools))
        self.assertEqual(len(turn.tool_executions), 4)
        self.assertEqual(turn.tool_executions[0]["status"], "error")
        self.assertTrue(turn.tool_executions[0]["executed"])
        self.assertTrue(all(t["status"] == "blocked" and not t["executed"]
                            for t in turn.tool_executions[1:]))
        self.assertEqual(len({t["span_id"] for t in turn.tool_executions}), 4)

    def test_unknown_tool_and_invalid_arguments_are_retained_without_execution(self):
        class LLM:
            def __init__(self):
                self.calls = 0
            def chat(self, messages, **kwargs):
                self.calls += 1
                if self.calls == 1:
                    return LLMResult(text="", mode="remote", model="test", run_id="decision-1", tool_calls=[
                        {"id": "unknown-1", "type": "function", "function": {
                            "name": "delete_patient", "arguments": "{}"}},
                        {"id": "bad-args", "type": "function", "function": {
                            "name": "search_health_context", "arguments": '{"domain":"internet"}'}}])
                return LLMResult(text="资料不足", mode="remote", model="test")
        engine = FakeEngine()
        turn = answer_with_search_tools(LLM(), engine, "system", [], "查询", [])
        self.assertEqual(engine.calls, [])
        self.assertEqual(len(turn.tool_executions), 2)
        self.assertTrue(all(t["status"] == "error" and not t["executed"] for t in turn.tool_executions))
        self.assertTrue(all(t["model_run_id"] == "decision-1" for t in turn.tool_executions))

    def test_tool_trace_content_policy_keeps_hashes_not_arguments_or_results(self):
        for value in ("0", "false", "False"):
            with self.subTest(value=value), patch.dict(os.environ, {"TRAJECTORY_STORE_CONTENT": value}):
                turn = answer_with_search_tools(NativeToolLLM(), FakeEngine(), "system", [], "血压", [])
            execution = turn.tool_executions[0]
            self.assertNotIn("arguments", execution)
            self.assertNotIn("arguments_raw", execution)
            self.assertNotIn("result", execution)
            self.assertIn("sha256", execution["result_record"])
            self.assertNotIn("content", execution["result_record"])


if __name__ == "__main__":
    unittest.main()
