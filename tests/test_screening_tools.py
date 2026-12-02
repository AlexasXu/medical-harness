import json
import tempfile
import unittest
from pathlib import Path

from memory_store import RiskAssessmentStore
from schemas import PatientCGAProfile
from screening_tools import (calculate_cdrs, calculate_china_par,
                             calculate_crc_legacy, calculate_gc_rss,
                             resolve_patient_facts)


AS_OF = "2026-09-10"


class ScreeningToolTests(unittest.TestCase):
    def test_cdrs_exact_score_and_trace(self):
        facts = {
            "deceased": False, "known_diabetes": False, "age": 65, "sex": "女",
            "systolic_bp": 150, "waist_cm": 90, "bmi": 30,
            "diabetes_family_history": True,
        }
        result = calculate_cdrs("p", facts, AS_OF)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.score, 47)
        self.assertEqual(result.risk_level, "high")
        self.assertTrue(any("总分47分" in row for row in result.rule_trace))

    def test_cdrs_known_diabetes_is_ineligible_not_high_risk(self):
        result = calculate_cdrs("p", {"known_diabetes": True, "age": 71}, AS_OF)
        self.assertEqual(result.status, "ineligible")
        self.assertIsNone(result.score)
        self.assertIn("已有糖尿病诊断", result.eligibility_reasons[0])

    def test_cdrs_unknown_is_not_zero(self):
        result = calculate_cdrs("p", {
            "known_diabetes": False, "age": 45, "sex": "男", "systolic_bp": 120,
            "bmi": 24, "waist_cm": None, "diabetes_family_history": None,
        }, AS_OF)
        self.assertEqual(result.status, "incomplete")
        self.assertEqual(set(result.missing_fields), {"waist_cm", "diabetes_family_history"})
        self.assertIsNone(result.score)

    def test_gc_rss_high_and_ambiguous_40_to_44_guard(self):
        high = calculate_gc_rss("p", {
            "deceased": False, "age": 70, "sex": "男", "bmi": 17,
            "gastric_cancer_family_history": True, "smoking_18_pack_years": True,
            "high_proof_alcohol_twice_weekly": True, "high_salt_weekly": True,
            "irregular_meals": True, "preserved_food_weekly": True,
            "alarm_gi_symptoms": False,
        }, AS_OF)
        self.assertEqual(high.score, 13)
        self.assertEqual(high.risk_level, "high")
        guarded = calculate_gc_rss("p", {"age": 42}, AS_OF)
        self.assertEqual(guarded.status, "not_implemented")

    def test_crc_can_be_high_before_irrelevant_missing_answers(self):
        result = calculate_crc_legacy("p", {"crc_family_history": True}, AS_OF)
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.risk_level, "high")
        result = calculate_crc_legacy("p", {
            "chronic_constipation": True, "chronic_diarrhea": True,
        }, AS_OF)
        self.assertEqual(result.risk_level, "high")

    def test_china_par_never_invents_percentage(self):
        result = calculate_china_par("p", {"established_ascvd": False}, AS_OF)
        self.assertEqual(result.status, "not_implemented")
        self.assertIsNone(result.score)
        secondary = calculate_china_par("p", {"established_ascvd": True}, AS_OF)
        self.assertEqual(secondary.status, "ineligible")

    def test_resolver_uses_latest_dated_measurement_before_as_of(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdir = Path(tmp)
            (pdir / "raw_events").mkdir()
            (pdir / "raw_events" / "event_0001.json").write_text(json.dumps({
                "occurred_at": "2026-04-09 00:00:00",
                "raw_text": "BMI：2026-04-09:31.7(kg/㎡)\n"
                            "血压：2026-07-06:150/96(mmHg)；2026-06-29:149/104(mmHg)",
            }, ensure_ascii=False))
            profile = PatientCGAProfile(patient_id="p", age=71, gender="女")
            facts = resolve_patient_facts(pdir, profile, as_of=AS_OF)
            self.assertEqual(facts["bmi"], 31.7)
            self.assertEqual(facts["systolic_bp"], 150)
            self.assertEqual(facts["diastolic_bp"], 96)
            self.assertEqual(facts["_meta"]["systolic_bp"]["observed_at"], "2026-07-06")

    def test_store_is_idempotent_per_tool_and_as_of(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RiskAssessmentStore(tmp)
            first = calculate_cdrs("p", {"known_diabetes": True}, AS_OF)
            store.append([first])
            store.append([first])
            loaded = store.load()
            self.assertEqual(len(loaded.assessments), 1)
            self.assertEqual(loaded.latest("CDRS").status, "ineligible")


if __name__ == "__main__":
    unittest.main()
