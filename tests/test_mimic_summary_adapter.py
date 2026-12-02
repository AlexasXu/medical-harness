import csv
import json
import tempfile
import unittest
from pathlib import Path

from adapters.mimic_summary import import_mimic_summary_csv
from build_initial_cga import build_event_listing, load_case_input
from scripts.evaluate_mimic_summary import (
    _ngram_f1,
    _numeric_source_support,
    _rouge_l_f1,
    build_messages,
)


class MimicSummaryAdapterTests(unittest.TestCase):
    def _write_csv(self, root: str) -> Path:
        path = Path(root) / "summary.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["text", "summary"])
            writer.writeheader()
            writer.writerow({
                "text": "HISTORY: Patient presented with cough. " + "x" * 600,
                "summary": "REFERENCE GOLD SUMMARY MUST STAY HIDDEN",
            })
        return path

    def test_import_creates_independent_case_without_target_in_event(self):
        with tempfile.TemporaryDirectory() as root:
            cases, report = import_mimic_summary_csv(self._write_csv(root))

        self.assertEqual(report["cases_exported"], 1)
        case = cases[0]
        self.assertEqual(case["patient"]["id_semantics"],
                         "benchmark_case_id_not_mimic_subject_id")
        self.assertNotIn("REFERENCE GOLD", json.dumps(case["events"]))
        self.assertIn("REFERENCE GOLD", case["benchmark_target"]["reference_summary"])
        self.assertEqual(case["events"][0]["date_status"], "unknown_placeholder")

    def test_canonical_loader_preserves_long_prompt_detail(self):
        with tempfile.TemporaryDirectory() as root:
            cases, _ = import_mimic_summary_csv(self._write_csv(root))
            path = Path(root) / "case.json"
            path.write_text(json.dumps(cases[0]), encoding="utf-8")
            _, _, _, events, canonical = load_case_input(path)

        listing = build_event_listing(events)
        self.assertTrue(canonical)
        self.assertIn("x" * 500, listing)
        self.assertNotIn("REFERENCE GOLD", listing)

    def test_summary_messages_never_include_benchmark_target(self):
        with tempfile.TemporaryDirectory() as root:
            cases, _ = import_mimic_summary_csv(self._write_csv(root))
        messages = build_messages(cases[0], "SYSTEM")
        serialized = json.dumps(messages)
        self.assertIn("Patient presented with cough", serialized)
        self.assertNotIn("REFERENCE GOLD", serialized)

    def test_rouge_metrics_have_expected_bounds(self):
        self.assertEqual(_ngram_f1("a b c", "a b c", 1), 1.0)
        self.assertEqual(_rouge_l_f1("a b c", "a b c"), 1.0)
        self.assertEqual(_ngram_f1("a b", "x y", 1), 0.0)
        self.assertEqual(_rouge_l_f1("a b", "x y"), 0.0)
        self.assertEqual(_numeric_source_support("BP 120/80", "BP 120/80"), (1.0, 2))
        self.assertEqual(_numeric_source_support("BP 120/80", "BP 130/80"), (0.5, 2))


if __name__ == "__main__":
    unittest.main()
