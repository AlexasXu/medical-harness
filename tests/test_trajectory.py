import json
import tempfile
import unittest
from pathlib import Path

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
        with tempfile.TemporaryDirectory() as tmp:
            with start_episode("sim_p002", "followup_ingestion", data_dir=tmp) as trace:
                record_event("followup_submitted", {"phone": "13812345678"})
            collector = TrajectoryCollector("sim_p002", tmp)
            collector.record_human_feedback(trace["episode_id"], reviewer_key="doctor_1",
                                            decision="revise", feedback="补充护理")
            collector.record_outcome(trace["episode_id"], outcome_type="plan_changed", value=True)
            root = Path(tmp) / "sim_p002" / "trajectory"
            self.assertNotIn("13812345678", (root / "events.jsonl").read_text())
            self.assertEqual(_rows(root / "human_feedback.jsonl")[0]["decision"], "revise")
            self.assertTrue(_rows(root / "outcomes.jsonl")[0]["value"])
            exported = load_patient_trajectory("sim_p002", tmp)
            self.assertEqual(exported[0]["episode"]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
