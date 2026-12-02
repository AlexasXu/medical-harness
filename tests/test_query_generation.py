import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from memory_store import CGAProfileStore, LifestyleProfileStore, PlanVersionStore
from schemas import (CGADomainSnapshot, HealthProblem, LifestyleDomainSnapshot,
                     LifestyleProfile, PatientCGAProfile)
from simulation import QueryScenario, build_query_profile, validate_scenarios


class QueryGenerationTests(unittest.TestCase):
    def _patient_dir(self, root: str) -> Path:
        patient_id = "resident-001"
        pdir = Path(root) / patient_id
        problem = HealthProblem(
            problem_id="prb-htn", name="高血压控制欠佳", category="chronic",
            control_status="近期血压偏高", evidence=["2026-08-10 血压 152/94 mmHg"],
            key_focus="继续监测并由医生评估", confidence=0.9,
            source_events=["event_bp_001"], priority=1,
        )
        CGAProfileStore(str(pdir)).save(PatientCGAProfile(
            patient_id=patient_id, age=71, gender="男",
            domains=[CGADomainSnapshot(
                domain="medical", as_of=datetime(2026, 8, 10),
                summary="高血压控制欠佳", problems=[problem], confidence=0.9,
            )],
        ))
        LifestyleProfileStore(str(pdir)).save(LifestyleProfile(
            patient_id=patient_id,
            domains=[LifestyleDomainSnapshot(
                domain="diet", as_of=datetime(2026, 8, 10),
                fields={"summary": "喜欢偏咸的家常菜"},
                source="user_self_report", authority_level=2,
                source_event_ids=["event_diet_001"], confidence=0.8,
            )],
        ))
        raw = pdir / "raw_events"
        raw.mkdir(parents=True)
        (raw / "event_bp_001.json").write_text(json.dumps({
            "event_id": "event_bp_001", "occurred_at": "2026-08-10",
            "category": "体征", "summary": "家庭血压偏高",
            "raw_text": "家庭血压152/94 mmHg", "confidence": 0.9,
        }, ensure_ascii=False), encoding="utf-8")
        plans = PlanVersionStore(str(pdir))
        plans.add_version("pln-draft", "待审核方案", "增加一种降压药", "event_bp_001")
        return pdir

    def test_profile_is_source_linked_and_excludes_draft_plan(self):
        with tempfile.TemporaryDirectory() as root:
            self._patient_dir(root)
            profile = build_query_profile("resident-001", root)

        fact_ids = {fact.fact_id for fact in profile.facts}
        self.assertIn("problem:prb-htn", fact_ids)
        self.assertIn("event:event_bp_001", fact_ids)
        self.assertIn("lifestyle:diet", fact_ids)
        self.assertFalse(any(f.category == "confirmed_plan" for f in profile.facts))
        self.assertIn("event_bp_001", profile.valid_source_refs)
        self.assertIn("event_diet_001", profile.valid_source_refs)

    def test_timeline_keeps_core_source_then_fills_with_newest_event(self):
        with tempfile.TemporaryDirectory() as root:
            pdir = self._patient_dir(root)
            raw = pdir / "raw_events"
            (raw / "event_old.json").write_text(json.dumps({
                "event_id": "event_old", "occurred_at": "2025-01-01",
                "category": "随访", "summary": "较早的一般随访",
                "raw_text": "当时情况平稳", "confidence": 0.8,
            }, ensure_ascii=False), encoding="utf-8")
            (raw / "event_new.json").write_text(json.dumps({
                "event_id": "event_new", "occurred_at": "2026-08-09",
                "category": "随访", "summary": "最近一次一般随访",
                "raw_text": "最近反馈睡眠一般", "confidence": 0.8,
            }, ensure_ascii=False), encoding="utf-8")
            profile = build_query_profile(
                "resident-001", root, max_event_facts=2)

        event_facts = [f for f in profile.facts if f.category == "event"]
        event_ids = {f.fact_id for f in event_facts}
        self.assertEqual(event_ids, {"event:event_bp_001", "event:event_new"})
        self.assertEqual(profile.omitted_event_count, 1)
        self.assertEqual(profile.reference_time.date().isoformat(), "2026-08-10")
        newest = next(f for f in event_facts if f.fact_id == "event:event_new")
        self.assertEqual(newest.temporal_bucket, "current")
        self.assertEqual(newest.age_days, 1)
        self.assertIn("同类信息冲突以较新记录为准", profile.temporal_guidance)

    def test_grounded_and_counterfactual_modes_are_isolated(self):
        with tempfile.TemporaryDirectory() as root:
            self._patient_dir(root)
            profile = build_query_profile("resident-001", root)
        grounded = QueryScenario(
            scenario_id="q1", patient_id="resident-001",
            scenario_mode="record_grounded", speaker="patient", intent="指标咨询",
            query="我前两天血压是多少，要不要继续量？",
            facts_used=["event:event_bp_001"], grounding_refs=["event_bp_001"],
            expected_routes=["user", "knowledge"],
        )
        hypothetical = QueryScenario(
            scenario_id="q2", patient_id="resident-001",
            scenario_mode="counterfactual", speaker="family", intent="风险识别",
            query="如果他今晚突然胸口疼，我们应该怎么办？",
            facts_used=["problem:prb-htn"], grounding_refs=["event_bp_001"],
            expected_routes=["user", "knowledge"],
            simulated_changes=[{"change_type": "symptom", "value": "今晚突然胸痛"}],
        )
        accepted, rejected = validate_scenarios([grounded, hypothetical], profile)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(rejected, [])

    def test_invalid_sources_and_unmarked_hypotheses_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self._patient_dir(root)
            profile = build_query_profile("resident-001", root)
        invalid = QueryScenario(
            scenario_id="q-invalid", patient_id="resident-001",
            scenario_mode="record_grounded", speaker="patient", intent="用药咨询",
            query="我是不是已经换了降压药？",
            grounding_refs=["invented_event"], expected_routes=["user"],
            simulated_changes=[{"change_type": "medication", "value": "更换降压药"}],
        )
        accepted, rejected = validate_scenarios([invalid], profile)
        self.assertEqual(accepted, [])
        self.assertIn("不存在的grounding_refs：invented_event", rejected[0]["errors"])
        self.assertIn("档案事实问题不能包含simulated_changes", rejected[0]["errors"])

    def test_near_duplicate_is_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self._patient_dir(root)
            profile = build_query_profile("resident-001", root)
        common = dict(
            patient_id="resident-001", scenario_mode="record_grounded",
            speaker="patient", intent="指标咨询", facts_used=["event:event_bp_001"],
            grounding_refs=["event_bp_001"], expected_routes=["user"],
        )
        first = QueryScenario(scenario_id="q1", query="我前两天量的血压是多少？", **common)
        second = QueryScenario(scenario_id="q2", query="我前两天量的血压是多少呀？", **common)
        accepted, rejected = validate_scenarios([first, second], profile)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 1)
        self.assertIn("过于相似", rejected[0]["errors"][0])


if __name__ == "__main__":
    unittest.main()
