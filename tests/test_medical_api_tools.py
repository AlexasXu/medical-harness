import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from medical_api_tools import (MedicalAPIError, MedicalAPITools, PatientBinding,
                               load_medical_tools, validate_medical_arguments)


AS_OF = "2026-10-22"


def make_tools(handler):
    return MedicalAPITools(PatientBinding("resident-a", "upstream-a", "example-site", "2020-01-01"),
                           "https://ehr.example/", as_of=AS_OF,
                           config_path=Path(__file__).resolve().parents[1] / "config/medical_api_endpoints.example.json",
                           transport=httpx.MockTransport(handler))


def ok(rows, **extra):
    return httpx.Response(200, json={"code": "0", "data": rows, **extra})


class MedicalAPIToolTests(unittest.TestCase):
    def test_web_conversation_history_is_isolated_per_resident(self):
        from streamlit.testing.v1 import AppTest
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {
                "HARNESS_DATA_DIR": tmp, "MEDICAL_API_ENABLED": "0"}):
            for uid in ("a", "b"):
                pdir = Path(tmp) / uid
                pdir.mkdir()
                (pdir / "cga_profile.json").write_text(json.dumps({"patient_id": uid, "domains": []}))
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"), default_timeout=30).run()
            app.sidebar.radio[0].set_value("对话").run()
            app.session_state["messages_a"] = [{"role": "user", "content": "only-resident-a-private-message"}]
            app.run()
            self.assertTrue(any("only-resident-a-private-message" in m.value for m in app.markdown))
            app.sidebar.selectbox[0].set_value("b").run()
            self.assertFalse(app.exception)
            self.assertFalse(any("only-resident-a-private-message" in m.value for m in app.markdown))

    def test_encounters_are_sorted_by_real_time_not_return_order(self):
        def handler(request):
            self.assertEqual(request.method, "POST")
            self.assertTrue(request.url.path.endswith("/encounters"))
            self.assertEqual(json.loads(request.content)["centerId"], "upstream-a")
            return ok([
                {"visit_id": "old", "visit_time": "2026-06-01", "ill_names": "高血压", "ill_codes": "CODE-A"},
                {"visit_id": "new", "visit_time": "2026-10-01", "ill_names": "高血压", "ill_codes": "CODE-A"},
            ], total=2)
        result = make_tools(handler).execute("query_encounters", {"disease": "高血压", "limit": 1})
        self.assertEqual(result["records"][0]["visit_id"], "new")
        self.assertEqual(result["latest_guarantee"], "within_complete_query_window")
        self.assertTrue(result["coverage"]["output_limited"])

    def test_diagnosis_codes_are_matched_and_history_text_is_not(self):
        def handler(_):
            return ok([
                {"visit_id": "a", "visit_time": "2026-10-01", "ill_names": "疾病甲##其他病", "ill_codes": "CODE-A##CODE-B", "is_main_diags": "1##0"},
                {"visit_id": "b", "visit_time": "2026-10-20", "ill_names": "其他病", "ill_codes": "CODE-B", "medical_case": {"history": "高血压"}},
            ])
        tools = make_tools(handler)
        result = tools.execute("query_encounters", {"diagnosis_codes": ["CODE-A"], "primary_only": True})
        self.assertEqual([r["visit_id"] for r in result["records"]], ["a"])
        self.assertEqual(result["records"][0]["matched_diagnoses"][0]["name"], "疾病甲")
        self.assertEqual(tools.execute("query_encounters", {"disease": "高血压"})["records"], [])

    def test_no_diagnosis_encounter_is_retained_and_future_is_excluded(self):
        tools = make_tools(lambda _: ok([
            {"visit_id": "no-diag", "visit_time": "2026-10-21"},
            {"visit_id": "future", "visit_time": "2026-11-01"},
            {"visit_id": "undated", "visit_time": None},
        ]))
        result = tools.execute("query_encounters", {"limit": 1})
        self.assertEqual(result["records"][0]["visit_id"], "no-diag")
        self.assertEqual(result["coverage"]["undated_records"], 1)
        self.assertNotEqual(result["latest_guarantee"], "within_complete_query_window")

    def test_empty_failure_and_unknown_coverage_are_different(self):
        result = make_tools(lambda _: ok([])).execute("query_encounters", {})
        self.assertTrue(result["ok"])
        self.assertEqual(result["coverage"]["source_complete"], "unknown")
        with self.assertRaises(MedicalAPIError) as ctx:
            make_tools(lambda _: httpx.Response(403)).execute("query_encounters", {})
        self.assertEqual(ctx.exception.code, "upstream_access_denied")
        with self.assertRaises(MedicalAPIError) as ctx:
            make_tools(lambda _: httpx.Response(200, json={"code": "1", "data": []})).execute("query_encounters", {})
        self.assertEqual(ctx.exception.code, "upstream_business_error")

    def test_pagination_metadata_prevents_complete_latest_claim(self):
        result = make_tools(lambda _: ok({"rows": [{"visit_id": "a", "visit_time": "2026-10-01"}], "total": 8, "pages": 2})).execute("query_encounters", {})
        self.assertIs(result["coverage"]["source_complete"], False)
        self.assertEqual(result["latest_guarantee"], "latest_among_returned_dated_records")

    def test_patient_injection_is_rejected_before_http(self):
        calls = []
        tools = make_tools(lambda req: calls.append(req))
        for field in ("centerId", "center_id", "patient_id", "url"):
            with self.assertRaises(MedicalAPIError):
                tools.execute("query_encounters", {field: "other-resident"})
        self.assertEqual(calls, [])

    def test_detail_links_visit_and_does_not_drop_older_than_first_hundred(self):
        calls = []
        def handler(request):
            calls.append(request.url.path)
            if request.url.path.endswith("/encounters"):
                return ok([{"visit_id": str(i), "visit_time": "2026-01-01"} for i in range(150)])
            return ok([{"visit_id": "0", "title": "病历", "medical_case": {"value": "原文"}},
                       {"visit_id": "1", "medical_case": {"value": "其他就诊"}}])
        result = make_tools(handler).execute("get_encounter_detail", {"visit_id": "0"})
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(result["records"]), 1)
        self.assertEqual(result["records"][0]["visit_id"], "0")

    def test_detail_unknown_visit_never_fetches_medical_record(self):
        calls = []
        def handler(request):
            calls.append(request.url.path)
            return ok([])
        with self.assertRaises(MedicalAPIError):
            make_tools(handler).execute("get_encounter_detail", {"visit_id": "other"})
        self.assertEqual(len(calls), 1)

    def test_observation_uses_original_get_parameter_names_and_code(self):
        def handler(request):
            self.assertEqual(request.method, "GET")
            self.assertEqual(request.url.params["center_id"], "upstream-a")
            self.assertEqual(request.url.params["service_cd"], "example-bp")
            self.assertEqual(request.url.params["begin_date"], "2020-01-01")
            return ok([{"service_cd": "example-bp", "result_value": "150/90", "begin_time": "2026-10-21", "result_unit_name": "mmHg"}])
        result = make_tools(handler).execute("query_observations", {"metric": "blood_pressure"})
        self.assertEqual(result["records"][0]["result_value"], "150/90")

    def test_medication_status_and_visit_filter(self):
        def handler(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["drugTakeStatusCd"], "2")
            return ok([{"visit_id": "v1", "drug_generic_nm": "药甲"}, {"visit_id": "v2", "drug_generic_nm": "药乙"}])
        result = make_tools(handler).execute("query_medications", {"status": "current", "visit_id": "v1"})
        self.assertEqual([r["drug_generic_nm"] for r in result["records"]], ["药甲"])

    def test_labs_followups_and_assessments_preserve_evidence_fields(self):
        rows = {
            "labs": [{"visit_id": "v", "reportid": "r", "testname_std": "检验甲", "result_std": "6.2", "testcode_final_unit_name": "unit"}],
            "followups": [{"execution_id": "f", "followup_time": "2026-10-01", "followup_content": "睡眠改善"}],
            "assessments": [{"execution_id": "e", "business_time": "2026-10-01", "doc_template_type_name": "跌倒", "page_score": "3"}],
        }
        tools = make_tools(lambda request: ok(rows[request.url.path.rsplit("/", 1)[-1]]))
        for tool, arguments in [("query_lab_results", {"test_name": "检验甲"}),
                                ("query_followups", {"keyword": "睡眠"}),
                                ("query_assessments", {"assessment_name": "跌倒"})]:
            result = tools.execute(tool, arguments)
            self.assertEqual(len(result["records"]), 1)
            self.assertTrue(result["records"][0]["source_ref"].startswith("medical_api:"))

    def test_invalid_date_and_whitespace_parameters_are_rejected(self):
        tools = make_tools(lambda _: ok([]))
        for arguments in [{"end_date": "2027-01-01"}, {"start_date": "2026-13-01"},
                          {"start_date": "2026-10-22", "end_date": "2026-01-01"},
                          {"diagnosis_codes": [" "]}]:
            with self.assertRaises(MedicalAPIError):
                tools.execute("query_encounters", arguments)

    def test_upstream_identity_mismatch_is_rejected(self):
        with self.assertRaises(MedicalAPIError) as ctx:
            make_tools(lambda _: ok([{"center_id": "another-person"}])).execute("query_encounters", {})
        self.assertEqual(ctx.exception.code, "upstream_identity_mismatch")

    def test_configuration_is_explicit_and_patient_scoped(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            pdir = Path(tmp)
            self.assertIsNone(load_medical_tools("local", pdir, as_of=AS_OF))
            os.environ.update(MEDICAL_API_ENABLED="1", MEDICAL_API_BASE_URL="https://ehr.example/")
            self.assertIsNone(load_medical_tools("local", pdir, as_of=AS_OF))
            (pdir / "medical_api.json").write_text(json.dumps({"center_id": "actual-user"}))
            os.environ["MEDICAL_API_ENDPOINTS_FILE"] = str(Path(__file__).resolve().parents[1] / "config/medical_api_endpoints.example.json")
            tools = load_medical_tools("local", pdir, as_of=AS_OF)
            self.assertEqual(tools.binding.center_id, "actual-user")
            with self.assertRaises(MedicalAPIError):
                validate_medical_arguments("query_encounters", {"limit": 101})


if __name__ == "__main__":
    unittest.main()
