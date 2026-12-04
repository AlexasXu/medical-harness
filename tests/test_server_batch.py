"""Deployment tests: patient isolation, checkpoints and no silent mock success."""
import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_server_batch import process_patient, select_sources, verify_output, worker_env


class ServerBatchTests(unittest.TestCase):
    def test_exact_resident_filenames_and_annotation_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a_b.json").write_text("{}")
            rows, _ = select_sources(root)
            self.assertEqual(rows[0][0], "a_b")
            annotations = root / "annotations.csv"
            annotations.write_text("center_id\nb\nmissing\n")
            rows, missing = select_sources(root, annotations)
            self.assertEqual(rows[0][0], "b")
            self.assertEqual(missing, ["missing"])

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a").mkdir()
            (root / "b").mkdir()
            for dirname in ("a", "b"):
                (root / dirname / "resident.json").write_text("{}")
            with self.assertRaises(ValueError):
                select_sources(root)

    def test_fhir_manifest_uses_case_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / "001_sample-a.json"
            report = root / "import_report.json"
            report.write_text(json.dumps({"manifest": [{"patient_id": "sample-a", "file": case.name}]}))
            (root / "stale_export.json").write_text("{}")
            case.write_text(json.dumps({"schema_version": "harness-ehr-v1", "patient": {"id": "sample-a"}}))
            self.assertEqual(select_sources(root), ([("sample-a", case.resolve())], []))

            case.write_text(json.dumps({"schema_version": "harness-ehr-v1", "patient": {"id": "sample-b"}}))
            with self.assertRaisesRegex(ValueError, "身份"):
                select_sources(root)

    def test_worker_preserves_reasoning_and_limits_each_process(self):
        with patch.dict(os.environ, {"HTTPS_PROXY": "http://example.invalid",
                                    "LLM_REASONING_EFFORT": "low"}, clear=True):
            env = worker_env("compatible")
        self.assertEqual(env["HTTPS_PROXY"], "http://example.invalid")
        self.assertEqual(env["LLM_MAX_CONCURRENCY"], "1")
        self.assertEqual(env["LLM_MAX_CONTEXT_CHARS"], "0")
        self.assertEqual(env["LLM_REASONING_EFFORT"], "low")
        self.assertNotIn("LLM_MODEL", env)

    def test_offline_plan_does_not_count_as_remote_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "plan_versions.json").write_text(json.dumps({"versions": [
                {"status": "draft", "generated_at": "2026-10-21", "content": "[离线生成草稿：待医生审核]"}
            ]}))
            with self.assertRaises(ValueError):
                verify_output("plan", pdir)

    def test_risk_stage_checkpoint_resume_and_no_overwrite_on_signature_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "resident.json"
            source.write_text("{}")
            args = argparse.Namespace(data_dir=root / "patients", run_dir=root / "runs",
                                      today="2026-10-21", embedder="hash", query_count=20,
                                      code_sha256="fixed", stages=["risk"], resume=False, timeout=30)
            pdir = args.data_dir / "resident"
            pdir.mkdir(parents=True)
            (pdir / "cga_profile.json").write_text(json.dumps({
                "patient_id": "resident", "age": 50, "gender": "女", "deceased": False, "domains": []
            }))
            env = worker_env("hash")
            result = process_patient("resident", source, args, env)
            self.assertEqual(result["status"], "completed")
            self.assertTrue((pdir / "risk_assessments.json").exists())
            args.resume = True
            with patch("scripts.run_server_batch.subprocess.run") as run:
                result = process_patient("resident", source, args, env)
            run.assert_not_called()
            self.assertEqual(result["status"], "completed")
            source.write_text('{"changed":true}')
            result = process_patient("resident", source, args, env)
            self.assertEqual(result["status"], "failed")
            self.assertIn("输入", result["error"])


if __name__ == "__main__":
    unittest.main()
