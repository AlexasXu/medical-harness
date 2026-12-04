import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from adapters.longitudinal import load_longitudinal_cases
from memory_store import EpisodicMemoryStore
from search_tool import validate_search_arguments


ROOT = Path(__file__).resolve().parents[1]


class LongitudinalTests(unittest.TestCase):
    def run_script(self, script, *args):
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / script), *map(str, args)],
            cwd=ROOT, capture_output=True, encoding="utf-8", timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_import_and_query_shuffled_histories(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, archive = root / "events.csv", root / "archive"
            raw = "首次家庭血压合成记录" + "。后续记录" * 100
            with source.open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle).writerows([
                    ["patient_id", "occurred_at", "event_type", "raw", "event_id"],
                    ["sample-a", "2025-01-01", "vital", "最近一次血压合成记录", "new"],
                    ["sample-b", "2019-12-31", "vital", "另一位居民的血压合成记录", "other"],
                    ["sample-a", "2019-12-31T23:30:00-05:00", "vital", raw, "old"],
                ])
            preview = self.run_script("import_longitudinal.py", source, "--data-dir", archive, "--dry-run")
            self.assertFalse(archive.exists())
            patients = {record["patient_id"]: record for record in preview["patients"]}
            self.assertEqual(patients["sample-a"]["events_by_year"], {"2019": 1, "2025": 1})
            self.assertEqual(patients["sample-b"]["first_date"], "2019-12-31")

            self.run_script("import_longitudinal.py", source, "--data-dir", archive)
            patient_dir = archive / "sample-a"
            first_event = json.loads((patient_dir / "raw_events/event_0001.json").read_text(encoding="utf-8"))
            self.assertEqual((first_event["event_id"], first_event["raw_text"], first_event["source_row"]),
                             ("old", raw, 4))
            profile = json.loads((patient_dir / "cga_profile.json").read_text(encoding="utf-8"))
            self.assertEqual(profile["domains"], [])

            results = self.run_script("search_history.py", "血压", "--patient", "sample-a",
                                      "--data-dir", archive, "--start-date", "2019-01-01",
                                      "--end-date", "2019-12-31")
            self.assertEqual([(row["occurred_at"], row["source"]) for row in results], [
                ("2019-12-31T23:30:00-05:00", "raw_events/event_0001.json"),
            ])

    def test_rejects_invalid_date_or_duplicate_event_id(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "events.csv"
            header = "patient_id,occurred_at,event_type,raw,event_id\n"
            source.write_text(header + "sample,2024-02-30,vital,synthetic,one\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "occurred_at"):
                load_longitudinal_cases(source)
            source.write_text(header + "sample,2024-02-29,vital,synthetic,one\n"
                              "sample,2025-01-01,vital,synthetic,one\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "event_id"):
                load_longitudinal_cases(source)

    def test_date_range_applies_before_top_k(self):
        with tempfile.TemporaryDirectory() as directory:
            store = EpisodicMemoryStore(2, directory)
            store.add_many([
                {"entry_id": "first", "occurred_at": "2019-12-31T21:00:00+08:00"},
                {"entry_id": "second", "occurred_at": "2025-01-01"},
            ], [[0.8, 0.6], [1.0, 0.0]])
            self.assertEqual(store.retrieve([1.0, 0.0], top_k=1, search_n=1)[0]["entry_id"], "second")
            results = store.retrieve([1.0, 0.0], since="2019-12-31", until="2019-12-31", top_k=1, search_n=1)
            self.assertEqual([row["entry_id"] for row in results], ["first"])

    def test_date_arguments_are_validated_and_forwarded(self):
        request = {"keywords": ["血压"], "domain": "user", "end_date": "2019-12-31"}
        self.assertEqual(validate_search_arguments(json.dumps(request)), request)
        for updates in ({"domain": "knowledge"}, {"end_date": "20191231"}, {"start_date": "2020-01-01"}):
            with self.subTest(updates=updates), self.assertRaises(ValueError):
                validate_search_arguments({**request, **updates})
