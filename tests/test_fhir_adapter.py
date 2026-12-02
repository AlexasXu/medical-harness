import json
import tempfile
import unittest
from pathlib import Path

from adapters.fhir_r4 import import_fhir_source, load_fhir_resources
from build_initial_cga import load_case_input


class FHIRAdapterTests(unittest.TestCase):
    def _write_bulk(self, root: str) -> Path:
        path = Path(root)
        patient = {
            "resourceType": "Patient", "id": "patient-1", "gender": "female",
            "birthDate": "1940-01-02",
            "name": [{"family": "SensitiveName"}],
            "identifier": [{"system": "ssn", "value": "999-00-0000"}],
            "address": [{"line": ["Sensitive Address"]}],
        }
        active = {
            "resourceType": "Condition", "id": "condition-active",
            "subject": {"reference": "Patient/patient-1"},
            "clinicalStatus": {"coding": [{"code": "active"}]},
            "verificationStatus": {"coding": [{"code": "confirmed"}]},
            "code": {"coding": [{"system": "http://snomed.info/sct",
                                     "code": "38341003", "display": "Hypertension"}]},
            "recordedDate": "2025-02-01T09:00:00Z",
        }
        resolved = {
            "resourceType": "Condition", "id": "condition-resolved",
            "subject": {"reference": "Patient/patient-1"},
            "clinicalStatus": {"coding": [{"code": "resolved"}]},
            "code": {"text": "Old infection"},
            "recordedDate": "2020-01-01",
        }
        observation = {
            "resourceType": "Observation", "id": "observation-bp",
            "subject": {"reference": "Patient/patient-1"}, "status": "final",
            "category": [{"coding": [{"code": "vital-signs"}]}],
            "code": {"coding": [{"system": "http://loinc.org", "code": "85354-9",
                                     "display": "Blood pressure panel"}]},
            "effectiveDateTime": "2025-03-01T08:00:00Z",
            "component": [
                {"code": {"text": "Systolic"}, "valueQuantity": {"value": 152, "unit": "mmHg"}},
                {"code": {"text": "Diastolic"}, "valueQuantity": {"value": 94, "unit": "mmHg"}},
            ],
        }
        medication = {
            "resourceType": "MedicationRequest", "id": "medication-1",
            "subject": {"reference": "Patient/patient-1"}, "status": "active",
            "medicationCodeableConcept": {"text": "Amlodipine 5 MG"},
            "authoredOn": "2025-02-02", "dosageInstruction": [{"text": "Once daily"}],
        }
        for name, rows in {
            "Patient.000.ndjson": [patient],
            "Condition.000.ndjson": [active, resolved],
            "Observation.000.ndjson": [observation],
            "MedicationRequest.000.ndjson": [medication],
        }.items():
            (path / name).write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
        return path

    def test_bulk_import_is_traceable_and_excludes_direct_identifiers(self):
        with tempfile.TemporaryDirectory() as root:
            source = self._write_bulk(root)
            cases, report = import_fhir_source(source)

        self.assertEqual(report["resource_count"], 5)
        self.assertEqual(report["patients_exported"], 1)
        self.assertFalse(report["structured_direct_identifiers_exported"])
        case = cases[0]
        self.assertEqual(case["patient"]["age"], 85)
        self.assertEqual(case["reference_date"], "2025-03-01")
        self.assertEqual(len(case["events"]), 4)
        self.assertEqual(
            {event["event_type"] for event in case["events"]},
            {"assessment", "vital", "medication"},
        )
        serialized = json.dumps(case, ensure_ascii=False)
        self.assertNotIn("SensitiveName", serialized)
        self.assertNotIn("999-00-0000", serialized)
        self.assertNotIn("Sensitive Address", serialized)
        self.assertIn("sct:38341003", serialized)
        self.assertIn("152 mmHg", serialized)

    def test_canonical_loader_only_promotes_active_conditions_to_labels(self):
        with tempfile.TemporaryDirectory() as root:
            source = self._write_bulk(root)
            cases, _ = import_fhir_source(source)
            case_path = Path(root) / "canonical.json"
            case_path.write_text(json.dumps(cases[0]), encoding="utf-8")
            _, _, parsed, events, canonical = load_case_input(case_path)

        self.assertTrue(canonical)
        self.assertEqual(parsed["labels"], ["Hypertension"])
        self.assertEqual(parsed["age"], 85)
        self.assertEqual(len(events), 4)
        self.assertTrue(all(event["event_id"].startswith("fhir-") for event in events))

    def test_fhir_bundle_is_supported(self):
        with tempfile.TemporaryDirectory() as root:
            bundle = Path(root) / "bundle.json"
            bundle.write_text(json.dumps({
                "resourceType": "Bundle", "type": "collection",
                "entry": [{"resource": {"resourceType": "Patient", "id": "p1"}}],
            }), encoding="utf-8")
            resources = load_fhir_resources(bundle)
        self.assertEqual(resources, [{"resourceType": "Patient", "id": "p1"}])


if __name__ == "__main__":
    unittest.main()
