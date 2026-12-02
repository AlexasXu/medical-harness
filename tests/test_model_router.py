import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_client import LLMClient, LLMResult, model_call_slot
from model_router import ModelRouter
from trajectory import start_episode


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


class ModelRouterTests(unittest.TestCase):
    def test_task_route_uses_environment_model_chain(self):
        with patch.dict(os.environ, {
            "LLM_STRONG_MODEL": "medical-strong",
            "LLM_MODEL": "general-model",
        }, clear=False):
            decision = ModelRouter("general-model").resolve("management_plan_generation")
        self.assertEqual(decision.candidate_models, ["medical-strong", "general-model"])
        self.assertTrue(decision.json_mode)
        self.assertEqual(decision.prompt_version, "management_plan_v2")

    def test_call_site_parameters_override_policy(self):
        decision = ModelRouter("base-model").resolve(
            "search_planning", temperature=0.7, max_tokens=99,
            json_mode=False, prompt_version="experiment_v2",
        )
        self.assertEqual(decision.temperature, 0.7)
        self.assertEqual(decision.max_tokens, 99)
        self.assertFalse(decision.json_mode)
        self.assertEqual(decision.prompt_version, "experiment_v2")

    def test_empty_reasoning_environment_disables_reasoning(self):
        with patch.dict(os.environ, {"LLM_REASONING_EFFORT": ""}, clear=False):
            decision = ModelRouter("base-model").resolve("cga_problem_extraction")
        self.assertIsNone(decision.reasoning_effort)

    def test_concurrency_limit_accepts_five(self):
        with patch.dict(os.environ, {"LLM_MAX_CONCURRENCY": "5"}, clear=False):
            with model_call_slot() as limit:
                self.assertEqual(limit, 5)

    def test_route_attempt_and_run_share_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            with start_episode("sim_router", "resident_chat", data_dir=tmp):
                result = LLMClient(mode="mock").chat(
                    [{"role": "user", "content": "今天可以散步吗？"}],
                    task_type="resident_answer",
                )
            events = _rows(Path(tmp) / "sim_router" / "trajectory" / "events.jsonl")
        route = next(e for e in events if e["event_type"] == "model_route_decision")
        attempt = next(e for e in events if e["event_type"] == "model_attempt")
        run = next(e for e in events if e["event_type"] == "model_run")
        self.assertEqual(route["payload"]["route_id"], result.route_id)
        self.assertEqual(attempt["payload"]["route_id"], result.route_id)
        self.assertEqual(run["payload"]["route_id"], result.route_id)
        self.assertEqual(run["payload"]["attempt_ids"], [attempt["payload"]["attempt_id"]])
        self.assertEqual(run["payload"]["prompt_version"], "resident_chat_v1")

    def test_failed_primary_falls_back_to_second_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "MODEL_ROUTE_RESIDENT_ANSWER_MODELS": "primary-model,fallback-model",
            "LLM_API_URL": "https://llm.example.invalid/v1", "LLM_API_KEY": "test-only-not-a-credential",
        }, clear=False):
            client = LLMClient(mode="auto")

            def fake_call(_client, model, _messages, *_args):
                if model == "primary-model":
                    raise RuntimeError("primary failed")
                return LLMResult(text="fallback ok", mode="remote", model=model)

            with patch.object(client, "_call_once", side_effect=fake_call):
                with start_episode("sim_fallback", "resident_chat", data_dir=tmp):
                    result = client.chat(
                        [{"role": "user", "content": "测试"}],
                        task_type="resident_answer",
                    )
            events = _rows(Path(tmp) / "sim_fallback" / "trajectory" / "events.jsonl")
        attempts = [e["payload"] for e in events if e["event_type"] == "model_attempt"]
        self.assertEqual([a["model"] for a in attempts], ["primary-model", "fallback-model"])
        self.assertEqual([a["status"] for a in attempts], ["failed", "success"])
        self.assertEqual(attempts[0]["fallback_to"], "fallback-model")
        self.assertEqual(result.model, "fallback-model")

    def test_call_once_preserves_native_tool_calls(self):
        class Function:
            name = "search_health_context"
            arguments = '{"keywords":["血压"],"domain":"user"}'

        class ToolCall:
            id = "call_123"
            type = "function"
            function = Function()

        class Message:
            content = None
            tool_calls = [ToolCall()]

        class Choice:
            message = Message()
            finish_reason = "tool_calls"

        class Usage:
            def model_dump(self):
                return {"prompt_tokens": 10}

        class Response:
            choices = [Choice()]
            usage = Usage()

        class Completions:
            def create(self, **kwargs):
                self.kwargs = kwargs
                return Response()

        class Chat:
            completions = Completions()

        class Client:
            chat = Chat()

        client = Client()
        with patch.dict(os.environ, {"LLM_API_URL": "https://llm.example.invalid/v1", "LLM_API_KEY": "test-only-not-a-credential"}):
            result = LLMClient(mode="remote")._call_once(
                client, "model", [{"role": "user", "content": "查血压"}],
                0.0, 100, False, "low",
                [{"type": "function", "function": {"name": "search_health_context"}}],
                "auto",
            )
        self.assertEqual(result.text, "")
        self.assertEqual(result.tool_calls[0]["id"], "call_123")
        self.assertIn("tools", client.chat.completions.kwargs)


if __name__ == "__main__":
    unittest.main()
