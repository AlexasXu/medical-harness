import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from llm_client import LLMClient
from trajectory import TrajectoryCollector, record_event, start_episode
from trajectory.exporter import load_patient_trajectory


def _rows(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


class TrajectoryTests(unittest.TestCase):
    def test_episode_and_model_run_are_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            with start_episode("sim_p001", "resident_chat", data_dir=tmp,
                               conversation_id="conv_test") as trace:
                record_event("user_message", {"content": "最近怎么样？"})
                result = LLMClient(mode="mock").chat(
                    [{"role": "user", "content": "最近怎么样？"}],
                    task_type="resident_answer", prompt_version="test_v1",
                )
            root = Path(tmp) / "sim_p001" / "trajectory"
            episodes = _rows(root / "episodes.jsonl")
            events = _rows(root / "events.jsonl")
            self.assertEqual(episodes[0]["status"], "started")
            self.assertEqual(episodes[-1]["status"], "completed")
            self.assertTrue(all(e["episode_id"] == trace["episode_id"] for e in events))
            model_run = next(e for e in events if e["event_type"] == "model_run")
            self.assertEqual(model_run["payload"]["run_id"], result.run_id)
            self.assertEqual(model_run["payload"]["prompt_version"], "test_v1")

    def test_redaction_feedback_outcome_and_export(self):
        synthetic_phone = "13" + "0" * 9
        with tempfile.TemporaryDirectory() as tmp:
            with start_episode("sim_p002", "followup_ingestion", data_dir=tmp) as trace:
                record_event("followup_submitted", {"phone": synthetic_phone})
            collector = TrajectoryCollector("sim_p002", tmp)
            collector.record_human_feedback(trace["episode_id"], reviewer_key="doctor_1",
                                            decision="revise", feedback="补充护理")
            collector.record_outcome(trace["episode_id"], outcome_type="plan_changed", value=True)
            root = Path(tmp) / "sim_p002" / "trajectory"
            self.assertNotIn(synthetic_phone, (root / "events.jsonl").read_text())
            self.assertEqual(_rows(root / "human_feedback.jsonl")[0]["decision"], "revise")
            self.assertTrue(_rows(root / "outcomes.jsonl")[0]["value"])
            exported = load_patient_trajectory("sim_p002", tmp)
            self.assertEqual(exported[0]["episode"]["status"], "completed")

    def test_mock_trace_ignores_configured_provider(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
            "LLM_API_URL": "https://llm.example.invalid/v1?token=synthetic-url-marker",
            "LLM_API_KEY": "synthetic-key-marker",
        }):
            client = LLMClient(mode="mock")
            with start_episode("demo-resident", "resident_chat", data_dir=tmp):
                client.chat([{"role": "user", "content": "演示问题"}])
            events = _rows(Path(tmp) / "demo-resident" / "trajectory" / "events.jsonl")
        self.assertEqual(client.api_url, "")
        self.assertEqual(client.api_key, "")
        attempt = next(event for event in events if event["event_type"] == "model_attempt")
        self.assertEqual(attempt["payload"]["provider"], "")


if __name__ == "__main__":
    unittest.main()
