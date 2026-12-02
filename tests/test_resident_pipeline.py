import json
import os
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from llm_client import LLMClient, LLMResult
from memory_store import CGAProfileStore, PlanVersionStore
from schemas import CGADomainSnapshot, HealthProblem, PatientCGAProfile, PlanVersion, PlanVersionSet
from simulation.query_generation import build_query_profile
from simulation.resident_pipeline import (
    HarnessSimulationAgent, QUESTION_PROMPT, RESIDENT_PROMPT,
    create_role_clients, generate_questions, load_seeds, next_resident_turn,
    run_dialogue, run_patient, safe_component, select_seeds, source_errors,
)
from simulation.schemas import GroundedFact, ResidentTurn
from scripts.simulate_resident import confirm_round, print_live, main as run_simulation_cli


class ScriptedLLM:
    mode = "remote"

    def __init__(self, payload):
        self.payload, self.messages, self.kwargs = payload, None, None

    def chat(self, messages, **kwargs):
        self.messages, self.kwargs = messages, kwargs
        return LLMResult(text=json.dumps(self.payload, ensure_ascii=False), mode="remote",
                         model="test-simulator", run_id="test-run")


class FakeAgent:
    def __init__(self):
        self.calls = []

    def answer(self, scenario, history, query, reference_date):
        self.calls.append({"history": history, "query": query, "date": reference_date})
        return {"role": "assistant", "content": f"第{len(self.calls)}次答复：你想从哪一步开始？",
                "mode": "remote", "model": "test-agent"}


class ResidentPipelineTests(unittest.TestCase):
    def patient(self, root, deceased=False):
        pdir = Path(root) / "r001"
        CGAProfileStore(str(pdir)).save(PatientCGAProfile(
            patient_id="r001", age=71, gender="女", deceased=deceased,
            domains=[CGADomainSnapshot(
                domain="medical", as_of=datetime(2026, 8, 10), summary="高血压",
                problems=[HealthProblem(problem_id="htn", name="高血压", category="chronic",
                    control_status="控制待评估", evidence=["8月10日152/94mmHg"],
                    key_focus="规范监测", confidence=.9, source_events=["event_bp"])], confidence=.9)]))
        (pdir / "raw_events").mkdir()
        for index, date in enumerate(("2025-01-01", "2026-08-10")):
            eid = "event_old" if index == 0 else "event_bp"
            (pdir / "raw_events" / f"{eid}.json").write_text(json.dumps({
                "event_id": eid, "occurred_at": date, "summary": "血压152/94mmHg",
                "raw_text": "血压152/94mmHg", "category": "体征", "confidence": .9}))
        return pdir

    def setup_profile(self, root):
        self.patient(root)
        return build_query_profile("r001", root, max_event_facts=0)

    def test_all_events_and_demographic_provenance(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            self.assertEqual(profile.omitted_event_count, 0)
            self.assertEqual(len([f for f in profile.facts if f.category == "event"]), 2)
            self.assertIn("cga_profile.json#demographic", profile.valid_source_refs)
            self.assertEqual(profile.reference_time.date().isoformat(), "2026-08-10")

    def test_seeded_questions_are_grounded_and_diverse(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            pack = load_seeds()
            result = generate_questions(profile, pack, 12, LLMClient(mode="mock"), "test")
            self.assertEqual(len(result.scenarios), 12)
            self.assertEqual(result.rejected, [])
            self.assertGreaterEqual(len({s.topic for s in result.scenarios}), 10)
            self.assertTrue(all(s.validation.valid for s in result.scenarios))
            self.assertFalse(any(s.seed_id == "diabetes_feet" for s in result.scenarios))
            for scenario in result.scenarios:
                self.assertFalse(source_errors(scenario.facts_used, scenario.grounding_refs, profile))
            selected = select_seeds(profile, pack["seeds"], 28)
            self.assertLessEqual(sum(s.get("mode") == "counterfactual" for s in selected), 7)

    def test_facts_and_sources_must_correspond(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            self.assertTrue(source_errors(["demographic:basic"], ["event_bp"], profile))
            self.assertTrue(source_errors(["invented"], [], profile))

    def test_model_generation_rejects_cross_patient_or_new_hypothesis(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            pack = load_seeds()
            valid = generate_questions(profile, pack, 1, LLMClient(mode="mock"), "test").scenarios[0]
            for update in ({"patient_id": "another-person"},
                           {"simulated_changes": [{"change_type": "metric", "value": "新血压"}]}):
                row = valid.model_dump(mode="json")
                row.update(update)
                result = generate_questions(profile, pack, 1, ScriptedLLM({"scenarios": [row]}), "test")
                self.assertEqual(result.scenarios, [])
                self.assertTrue(result.rejected)

    def test_generation_supplies_explicit_seed_return_contracts(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            pack = load_seeds()
            scenario = generate_questions(profile, pack, 1, LLMClient(mode="mock"), "test").scenarios[0]
            llm = ScriptedLLM({"scenarios": [scenario.model_dump(mode="json")]})
            generated = generate_questions(profile, pack, 1, llm, "test")
            self.assertEqual(len(generated.scenarios), 1)
            contract = json.loads(llm.messages[1]["content"])["seeds"][0]
            self.assertEqual(contract["scenario_mode"], "record_grounded")
            self.assertEqual(contract["seed_id"], scenario.seed_id)
            self.assertEqual(contract["patient_id"], profile.patient_id)
            self.assertEqual(contract["speaker"], "patient")
            self.assertEqual(contract["risk_level"], "normal")
            self.assertEqual(contract["simulated_changes"], [])

    def test_resident_receives_actual_history_not_expected_answers(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            history = [{"role": "user", "content": scenario.query},
                       {"role": "assistant", "content": "需要先核实你家的盐勺大小"}]
            model = ScriptedLLM({"utterance": "不知道盐勺多大，怎么核实？", "facts_used": [],
                                 "grounding_refs": [], "stop": False})
            turn, _ = next_resident_turn(model, profile, scenario, history, 2)
            payload = json.loads(model.messages[1]["content"])
            self.assertEqual(payload["dialogue"], history)
            self.assertNotIn("expected_behaviors", payload)
            self.assertNotIn("forbidden_behaviors", payload)
            self.assertEqual(model.kwargs["task_type"], "resident_simulation_turn")
            self.assertIn("盐勺", turn.utterance)

    def test_bad_followup_is_not_sent_to_agent(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            agent = FakeAgent()
            def invalid(*args):
                return ResidentTurn(utterance="我吃了新药", facts_used=["invented"]), {}
            result = run_dialogue(profile, scenario, LLMClient(mode="mock"), agent, 4,
                                  Path(root) / "dialogue.json", followup=invalid)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(agent.calls), 1)
            self.assertEqual(result["completed_rounds"], 1)

    def test_turn_limit_early_stop_and_history_isolation(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            agent = FakeAgent()
            def adaptive(llm, profile, scenario, history, number):
                self.assertEqual(history[-1]["content"], "第1次答复：你想从哪一步开始？")
                return ResidentTurn(stop=True, stop_reason="已得到帮助"), {"mode": "remote"}
            result = run_dialogue(profile, scenario, LLMClient(mode="mock"), agent, 12,
                                  Path(root) / "dialogue.json", followup=adaptive)
            self.assertEqual(result["stop_reason"], "已得到帮助")
            self.assertEqual(result["completed_rounds"], 1)
            self.assertEqual(agent.calls[0]["history"], [])
            second = run_dialogue(profile, scenario, LLMClient(mode="mock"), agent, 1,
                                  Path(root) / "another.json")
            self.assertEqual(agent.calls[-1]["history"], [])
            self.assertEqual(second["stop_reason"], "max_turns")

    def test_runtime_snapshot_resume_and_source_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            source = Path(root) / "data"
            pdir = self.patient(source)
            (pdir / "medical_api.json").write_text('{"secret":"DO-NOT-COPY"}')
            original = {str(p.relative_to(pdir)): p.read_bytes() for p in pdir.rglob("*") if p.is_file()}
            args = dict(patient_id="r001", data_dir=source, output_dir=Path(root) / "run" / "r001",
                        mode="dialogue", count=2, max_turns=2, seed_pack=load_seeds(),
                        llm_mode="mock", model=None, embedder_kind="hash",
                        knowledge_dir=str(Path(root) / "no-knowledge"))
            result = run_patient(**args)
            self.assertEqual([r["rounds"] for r in result["dialogues"]], [2, 2])
            self.assertTrue(result["source_unchanged"])
            self.assertFalse((args["output_dir"] / "snapshot/r001/medical_api.json").exists())
            after = {str(p.relative_to(pdir)): p.read_bytes() for p in pdir.rglob("*") if p.is_file()}
            self.assertEqual(original, after)
            with self.assertRaises(FileExistsError):
                run_patient(**args)
            with patch("simulation.resident_pipeline.run_dialogue", side_effect=AssertionError("must skip")):
                resumed = run_patient(**args, resume=True)
            self.assertEqual(resumed["dialogues"], result["dialogues"])
            args["count"] = 3
            with self.assertRaises(ValueError):
                run_patient(**args, resume=True)

    def test_deceased_mock_online_and_unsafe_path_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            self.patient(root, deceased=True)
            args = dict(patient_id="r001", data_dir=Path(root), output_dir=Path(root)/"run",
                        mode="questions", count=1, max_turns=2, seed_pack=load_seeds(),
                        llm_mode="mock", model=None, embedder_kind="hash", knowledge_dir="unused")
            with self.assertRaisesRegex(ValueError, "已故"):
                run_patient(**args)
            cga = CGAProfileStore(str(Path(root)/"r001")).load()
            cga.deceased = False
            CGAProfileStore(str(Path(root)/"r001")).save(cga)
            with self.assertRaisesRegex(ValueError, "mock不允许"):
                run_patient(**args, online_tools=True)
        for unsafe in ("../p002", "/tmp", ".", "..", "a/b"):
            with self.assertRaises(ValueError):
                safe_component(unsafe)

    def test_simulator_cannot_add_state_fields(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            llm = ScriptedLLM({"utterance": "我换药了", "simulated_changes": [{"value": "新药"}]})
            with self.assertRaisesRegex(ValueError, "未授权字段"):
                next_resident_turn(llm, profile, scenario, [], 2)

    def test_actual_harness_native_tools_preserve_history_and_sources(self):
        class NativeAgentLLM:
            mode = "remote"

            def __init__(self):
                self.calls = []

            def chat(self, messages, **kwargs):
                self.calls.append(json.loads(json.dumps(messages)))
                if len(self.calls) == 1:
                    return LLMResult(text="", mode="remote", model="native-test", tool_calls=[{
                        "id": "search-1", "type": "function", "function": {
                            "name": "search_health_context", "arguments": json.dumps({
                                "domain": "user", "keywords": ["血压"]})}}])
                return LLMResult(text="根据档案血压记录，先规范测量并记录。",
                                 mode="remote", model="native-test", run_id="answer-run")

        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            llm = NativeAgentLLM()
            agent = HarnessSimulationAgent("r001", Path(root)/"r001", llm,
                                           knowledge_dir=str(Path(root)/"no-knowledge"))
            history = [{"role": "user", "content": "能查血压吗？"},
                       {"role": "assistant", "content": "可以，想查哪次？"}]
            answer = agent.answer(scenario, history, "最近一次", "2026-08-10")
            self.assertEqual(llm.calls[0][1:3], history)
            self.assertTrue(answer["native_tools"])
            self.assertTrue(answer["retrieved_sources"])
            self.assertEqual(answer["run_id"], "answer-run")
            self.assertEqual(llm.calls[1][-1]["role"], "tool")
            self.assertNotIn("expected_behaviors", llm.calls[0][0]["content"])

    def test_full_confirmed_plan_has_own_source_and_drives_seed_selection(self):
        with tempfile.TemporaryDirectory() as root:
            self.patient(root)
            content = "营养：少盐。运动：饭后散步。护理：观察足部。医疗：记录血压。用药：核对医嘱。\n" + "方案说明。" * 250 + "末尾复诊条款"
            plans = PlanVersionSet(patient_id="r001", versions=[
                PlanVersion(plan_id="p-confirmed", version=1, status="confirmed", title="已确认计划",
                            content=content, trigger_event_id="event_bp", generated_at=datetime(2026, 8, 11),
                            confirmed_at=datetime(2026, 8, 12)),
                PlanVersion(plan_id="p-draft", version=1, status="draft", title="未审核",
                            content="不能泄漏的待审核加药建议", trigger_event_id="event_bp",
                            generated_at=datetime(2026, 8, 13))])
            PlanVersionStore(str(Path(root)/"r001")).save(plans)
            profile = build_query_profile("r001", root, max_event_facts=0)
            plan = next(f for f in profile.facts if f.category == "confirmed_plan")
            self.assertEqual(plan.text, content)
            self.assertIn("plan_versions.json#p-confirmed-v1", plan.source_refs)
            self.assertNotIn("不能泄漏", json.dumps(profile.model_dump(mode="json"), ensure_ascii=False))
            selected = select_seeds(profile, load_seeds()["seeds"], 5)
            self.assertTrue(all(s.get("requires") == "confirmed_plan" for s in selected))
            result = generate_questions(profile, load_seeds(), 5, LLMClient(mode="mock"), "test")
            self.assertTrue(all(plan.fact_id in s.facts_used for s in result.scenarios))
            model = ScriptedLLM({"utterance": "饭后慢慢走也行吗？", "facts_used": [plan.fact_id],
                                 "grounding_refs": [plan.source_refs[0]], "stop": False})
            next_resident_turn(model, profile, result.scenarios[0], [], 2)
            payload = json.loads(model.messages[1]["content"])
            self.assertEqual(payload["confirmed_plan_facts"][0]["text"], content)

    def test_plan_seeds_not_used_without_confirmed_plan(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            selected = select_seeds(profile, load_seeds()["seeds"], 50)
            self.assertFalse(any(s.get("requires") == "confirmed_plan" for s in selected))
            plan_seeds = {"seeds": [s for s in load_seeds()["seeds"] if s["id"] == "plan_diet"]}
            with self.assertRaisesRegex(ValueError, "没有可用种子"):
                generate_questions(profile, plan_seeds, 1, LLMClient(mode="mock"), "test")

    def test_live_messages_arrive_before_agent_and_before_followup(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            events = []
            class LiveAgent(FakeAgent):
                def answer(self, *args):
                    self_test.assertEqual(events[-1]["event"], "agent_generating")
                    self_test.assertEqual(events[-2]["role"], "user")
                    self_test.assertEqual(events[-2]["event"], "message")
                    return super().answer(*args)
            self_test = self
            def followup(*args):
                self.assertEqual(events[-1]["event"], "resident_generating")
                self.assertEqual(events[-2]["role"], "assistant")
                return ResidentTurn(utterance="那我先做哪一件呀？"), {}
            result = run_dialogue(profile, scenario, LLMClient(mode="mock"), LiveAgent(), 2,
                                  Path(root)/"live.json", followup=followup, observer=events.append)
            messages = [event for event in events if event["event"] == "message"]
            self.assertEqual([m["role"] for m in messages], ["user", "assistant", "user", "assistant"])
            self.assertEqual(events[-1]["event"], "dialogue_end")
            self.assertEqual(result["status"], "complete")

    def test_operator_pause_saves_transcript_without_sending_next_round(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            agent = FakeAgent()
            path = Path(root)/"paused.json"
            result = run_dialogue(profile, scenario, LLMClient(mode="mock"), agent, 4, path,
                                  before_round=lambda number: number == 1)
            self.assertEqual(result["status"], "paused")
            self.assertEqual(result["completed_rounds"], 1)
            self.assertEqual(len(agent.calls), 1)
            self.assertEqual(json.loads(path.read_text())["stop_reason"], "operator_paused")
            self.assertTrue(path.with_suffix(".md").is_file())

    def test_pause_interrupt_and_console_controls(self):
        with patch("builtins.input", return_value="q"):
            self.assertFalse(confirm_round(2))
        with patch("builtins.input", return_value=""):
            self.assertTrue(confirm_round(2))
        with patch("builtins.input", side_effect=EOFError):
            self.assertFalse(confirm_round(2))
        self.assertTrue(confirm_round(1))
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1,
                                          LLMClient(mode="mock"), "test").scenarios[0]
            def interrupt(number):
                raise KeyboardInterrupt()
            result = run_dialogue(profile, scenario, LLMClient(mode="mock"), FakeAgent(), 4,
                                  Path(root)/"interrupt.json", before_round=interrupt)
            self.assertEqual(result["status"], "paused")
            self.assertEqual(result["completed_rounds"], 0)

    def test_run_patient_pause_does_not_start_next_scenario(self):
        with tempfile.TemporaryDirectory() as root:
            self.patient(Path(root)/"source")
            agent = FakeAgent()
            args = dict(patient_id="r001", data_dir=Path(root)/"source", output_dir=Path(root)/"run",
                        mode="dialogue", count=2, max_turns=3, seed_pack=load_seeds(),
                        llm_mode="mock", model=None, embedder_kind="hash", knowledge_dir="unused")
            with patch("simulation.resident_pipeline.HarnessSimulationAgent", return_value=agent):
                report = run_patient(**args, before_round=lambda number: number == 1)
            self.assertEqual(report["status"], "paused")
            self.assertEqual(len(report["dialogues"]), 1)
            self.assertTrue(report["source_unchanged"])

    def test_default_seed_questions_are_conversational_first_person(self):
        seeds = load_seeds()["seeds"]
        self.assertTrue(all(seed.get("speaker", "patient") == "patient" for seed in seeds))
        for seed in seeds:
            for official_phrase in ("结合我的身体情况", "档案截止日", "管理措施", "核心问题"):
                self.assertNotIn(official_phrase, seed["query"])

    def test_two_role_clients_are_distinct_and_route_all_tasks_to_their_model(self):
        user, agent = create_role_clients("mock", user_model="user-a", agent_model="agent-b")
        self.assertIsNot(user, agent)
        for task in ("patient_query_generation", "resident_simulation_turn"):
            self.assertEqual(user.router.resolve(task).selected_model, "user-a")
        for task in ("resident_answer", "search_planning"):
            self.assertEqual(agent.router.resolve(task).selected_model, "agent-b")
        with self.assertRaises(ValueError):
            create_role_clients("mock", model="common", user_model="user-a")
        with patch.dict(os.environ, {"LLM_SIMULATOR_MODEL": "user-env", "LLM_AGENT_MODEL": "agent-env"}):
            user, agent = create_role_clients("mock")
            self.assertEqual(user.model, "user-env")
            self.assertEqual(agent.model, "agent-env")
            user, agent = create_role_clients("mock", model="shared-weights")
            self.assertEqual(user.model, agent.model)
            self.assertIsNot(user, agent)

    def test_two_model_auto_chat_exports_linked_gateway_trajectory(self):
        calls = []
        def fake_endpoint(client_self, client, model, messages, temperature, max_tokens,
                          json_mode, reasoning_effort, tools=None, tool_choice=None):
            calls.append({"model": model, "messages": json.loads(json.dumps(messages))})
            if model == "user-a":
                payload = json.loads(messages[-1]["content"])
                if "seeds" in payload:
                    seed = payload["seeds"][0]
                    reply = {"scenarios": [{
                        "seed_id": seed["id"], "patient_id": "r001", "scenario_mode": "record_grounded",
                        "speaker": "patient", "intent": seed["topic"], "query": "我吃饭先注意点什么呀？",
                        "facts_used": ["problem:htn"], "grounding_refs": ["event_bp"], "simulated_changes": []}]}
                else:
                    self.assertEqual(payload["dialogue"][-1]["content"], "可以从少放酱油开始。")
                    reply = {"utterance": "那酱油也得少放呀？", "facts_used": [],
                             "grounding_refs": [], "stop": False}
                return LLMResult(text=json.dumps(reply, ensure_ascii=False), mode="remote", model=model,
                                 usage={"total_tokens": 20})
            self.assertEqual(model, "agent-b")
            return LLMResult(text="可以从少放酱油开始。", mode="remote", model=model,
                             usage={"total_tokens": 30})

        with tempfile.TemporaryDirectory() as root:
            self.patient(Path(root)/"source")
            args = dict(patient_id="r001", data_dir=Path(root)/"source", output_dir=Path(root)/"run",
                        mode="dialogue", count=1, max_turns=3, seed_pack=load_seeds(),
                        llm_mode="remote", model=None, user_model="user-a", agent_model="agent-b",
                        embedder_kind="hash", knowledge_dir=str(Path(root)/"no-knowledge"))
            # Only the endpoint is stubbed: real router, gateway telemetry, Harness and exporter run.
            with patch.dict(os.environ, {"LLM_API_URL": "https://llm.example.invalid/v1", "LLM_API_KEY": "test-key", "TRAJECTORY_STORE_CONTENT": "1"}), \
                 patch.object(LLMClient, "_call_once", new=fake_endpoint):
                report = run_patient(**args)
            self.assertEqual(report["status"], "complete")
            self.assertEqual([c["model"] for c in calls], ["user-a", "agent-b", "user-a", "agent-b", "user-a", "agent-b"])
            rows = [json.loads(line) for line in Path(report["trajectories_path"]).read_text().splitlines()]
            self.assertEqual(len(rows), 1)
            rollout = rows[0]
            self.assertEqual(rollout["completed_rounds"], 3)
            self.assertTrue(rollout["all_messages_model_generated"])
            self.assertTrue(rollout["trace_complete"])
            self.assertEqual(len(rollout["episodes"]), 2)
            self.assertEqual(len(rollout["model_runs"]), 6)
            self.assertEqual(rollout["role_models"], {"resident_simulator": "user-a", "harness_agent": "agent-b"})
            self.assertEqual(rollout["turns"][0]["simulator"]["run_id"], rollout["generation_metadata"]["run_id"])
            self.assertTrue(all(t["simulator"].get("run_id") if t["role"] == "user" else t.get("run_id")
                                for t in rollout["turns"]))
            self.assertEqual({r["task_type"] for r in rollout["model_runs"]},
                             {"patient_query_generation", "resident_simulation_turn", "resident_answer"})
            with patch.dict(os.environ, {"LLM_API_URL": "https://llm.example.invalid/v1", "LLM_API_KEY": "test-key", "TRAJECTORY_STORE_CONTENT": "1"}), \
                 patch.object(LLMClient, "_call_once", side_effect=AssertionError("completed must skip")):
                resumed = run_patient(**args, resume=True)
            self.assertEqual(resumed["dialogues"], report["dialogues"])
            self.assertEqual(len(Path(report["trajectories_path"]).read_text().splitlines()), 1)

    def test_mock_rollout_never_claims_all_messages_model_generated(self):
        with tempfile.TemporaryDirectory() as root:
            self.patient(Path(root)/"source")
            report = run_patient(patient_id="r001", data_dir=Path(root)/"source", output_dir=Path(root)/"run",
                                 mode="dialogue", count=1, max_turns=2, seed_pack=load_seeds(),
                                 llm_mode="mock", model=None, user_model="user-a", agent_model="agent-b",
                                 embedder_kind="hash", knowledge_dir=str(Path(root)/"no-knowledge"))
            rollout = json.loads(Path(report["trajectories_path"]).read_text())
            self.assertFalse(rollout["all_messages_model_generated"])
            self.assertFalse(rollout["trace_complete"])
            self.assertEqual(rollout["role_models"]["harness_agent"], "agent-b")

    def test_plan_concern_seed_coverage_and_applicability(self):
        pack = load_seeds()
        concerns = [s for s in pack["seeds"] if "plan_concern" in s.get("tags", [])]
        self.assertEqual(len(pack["seeds"]), 47)
        self.assertEqual(len(concerns), 14)
        self.assertEqual({s["id"] for s in concerns}, {
            "plan_goal_concern", "plan_priority_concern", "plan_reason_concern",
            "plan_diet_flexibility", "plan_exercise_alternative", "plan_medication_concern",
            "plan_monitor_burden", "plan_followup_concern", "plan_conflict_concern",
            "plan_effect_concern", "plan_adjustment_boundary", "plan_care_concern",
            "plan_warning_concern", "plan_daily_life_concern"})
        self.assertTrue(all(s["requires"] == "confirmed_plan" for s in concerns))
        self.assertTrue(all(s.get("mode", "record_grounded") == "record_grounded"
                            and not s.get("changes") for s in concerns))
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            self.assertEqual(select_seeds(profile, concerns, 14), [])
            plan_ref = "plan_versions.json#confirmed-v1"
            plan = GroundedFact(fact_id="confirmed_plan:confirmed-v1", category="confirmed_plan",
                               text="记录家庭血压；少盐饮食；按耐受活动；复诊核对用药；观察足部。",
                               source_refs=[plan_ref], confidence=1.0)
            profile = profile.model_copy(update={"facts": [*profile.facts, plan],
                                                  "valid_source_refs": [*profile.valid_source_refs, plan_ref]})
            selected = select_seeds(profile, pack["seeds"], 12)
            self.assertTrue(any("plan_concern" in s.get("tags", []) for s in selected))
            generated = generate_questions(profile, {**pack, "seeds": concerns}, 14,
                                           LLMClient(mode="mock"), "test")
            self.assertEqual(len(generated.scenarios), 14)
            self.assertFalse(generated.rejected)
            for row in generated.scenarios:
                self.assertIn("plan_concern", row.tags)
                self.assertIn(plan.fact_id, row.facts_used)
                self.assertIn(plan_ref, row.grounding_refs)

    def test_plan_question_cannot_cite_only_disease_or_unrelated_source(self):
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            plan_ref = "plan_versions.json#confirmed-v1"
            plan = GroundedFact(fact_id="confirmed_plan:confirmed-v1", category="confirmed_plan",
                               text="少盐饮食，记录血压。", source_refs=[plan_ref])
            profile = profile.model_copy(update={"facts": [*profile.facts, plan],
                                                  "valid_source_refs": [*profile.valid_source_refs, plan_ref]})
            pack = load_seeds()
            seed = next(s for s in pack["seeds"] if s["id"] == "plan_goal_concern")
            pack = {**pack, "seeds": [seed]}
            row = {"seed_id": seed["id"], "patient_id": "r001", "scenario_mode": "record_grounded",
                   "speaker": "patient", "intent": "目标疑问", "query": "你们给我的安排是怎么定的呀？",
                   "facts_used": ["problem:htn"], "grounding_refs": ["event_bp"], "simulated_changes": []}
            result = generate_questions(profile, pack, 1, ScriptedLLM({"scenarios": [row]}), "test")
            self.assertEqual(result.scenarios, [])
            self.assertIn("已确认方案事实", result.rejected[0]["errors"][0])
            row["facts_used"].append(plan.fact_id)
            result = generate_questions(profile, pack, 1, ScriptedLLM({"scenarios": [row]}), "test")
            self.assertEqual(result.scenarios, [])
            self.assertIn("对应的方案来源", result.rejected[0]["errors"][0])
            row["grounding_refs"].append(plan_ref)
            result = generate_questions(profile, pack, 1, ScriptedLLM({"scenarios": [row]}), "test")
            self.assertEqual(len(result.scenarios), 1)
            self.assertIn("plan_concern", result.scenarios[0].tags)

    def test_plan_concern_tags_and_plan_sources_reach_rollout(self):
        with tempfile.TemporaryDirectory() as root:
            pdir = self.patient(Path(root)/"source")
            PlanVersionStore(str(pdir)).save(PlanVersionSet(patient_id="r001", versions=[
                PlanVersion(plan_id="confirmed", version=1, status="confirmed", title="已确认方案",
                            content="少盐饮食；记录血压；复诊核对用药。", trigger_event_id="event_bp",
                            generated_at=datetime(2026, 8, 11), confirmed_at=datetime(2026, 8, 12))]))
            pack = load_seeds()
            pack["seeds"] = [s for s in pack["seeds"] if s["id"] == "plan_conflict_concern"]
            report = run_patient(patient_id="r001", data_dir=pdir.parent, output_dir=Path(root)/"run",
                                 mode="dialogue", count=1, max_turns=2, seed_pack=pack, llm_mode="mock",
                                 model=None, embedder_kind="hash", knowledge_dir=str(Path(root)/"no-knowledge"))
            self.assertEqual(report["status"], "complete")
            rollout = json.loads(Path(report["trajectories_path"]).read_text())
            self.assertIn("plan_concern", rollout["scenario"]["tags"])
            self.assertIn("possible_conflict", rollout["scenario"]["tags"])
            self.assertIn("confirmed_plan:confirmed-v1", rollout["turns"][0]["facts_used"])
            self.assertIn("plan_versions.json#confirmed-v1", rollout["turns"][0]["grounding_refs"])
            self.assertTrue(report["source_unchanged"])

    def test_user_prompts_keep_health_background_implicit(self):
        self.assertIn("不要主动报年龄、罗列疾病", QUESTION_PROMPT)
        self.assertIn("Agent已经有档案上下文", QUESTION_PROMPT)
        self.assertIn("我想吃两口红烧肉，行不行呀？", QUESTION_PROMPT)
        self.assertIn("不重复自报疾病", RESIDENT_PROMPT)
        self.assertIn("生活层面的口味", QUESTION_PROMPT)
        self.assertIn("不得新增健康假设变化", RESIDENT_PROMPT)

    def test_cli_defaults_to_twelve_turns_and_allows_override(self):
        with tempfile.TemporaryDirectory() as root:
            for override, expected in (([], 12), (["--max-turns", "5"], 5)):
                with self.subTest(override=override):
                    argv = ["simulate_resident.py", "--mode", "dialogue", "--patient", "r001",
                            "--llm", "mock", "--data-dir", str(Path(root)/"source"),
                            "--output-root", str(Path(root)/"output"), *override]
                    report = {"patient_id": "r001", "accepted_questions": 1,
                              "status": "complete", "dialogues": []}
                    with patch("sys.argv", argv), patch.dict(os.environ), patch("builtins.print"), \
                         patch("scripts.simulate_resident.run_patient", return_value=report) as worker:
                        self.assertEqual(run_simulation_cli(), 0)
                    self.assertEqual(worker.call_args.kwargs["max_turns"], expected)
        self.assertIn("不要为了聊满轮数", RESIDENT_PROMPT)

    def test_native_tool_protocol_and_rounds_reach_rollout_without_simulator_leak(self):
        def fake_endpoint(client_self, client, model, messages, temperature, max_tokens,
                          json_mode, reasoning_effort, tools=None, tool_choice=None):
            if model == "user-a":
                payload = json.loads(messages[-1]["content"])
                if "seeds" in payload:
                    seed = payload["seeds"][0]
                    response = {"scenarios": [{
                        "seed_id": seed["id"], "patient_id": "r001", "scenario_mode": "record_grounded",
                        "speaker": "patient", "intent": "查血压", "query": "我上回血压是多少来着？",
                        "facts_used": ["problem:htn"], "grounding_refs": ["event_bp"], "simulated_changes": []}]}
                else:
                    self.assertTrue(all(set(row) == {"role", "content"} for row in payload["dialogue"]))
                    self.assertFalse(any(row["role"] == "tool" for row in payload["dialogue"]))
                    self.assertNotIn("agent_messages", payload)
                    self.assertNotIn("tool_definitions", payload)
                    response = {"utterance": "那我以后怎么记呀？", "facts_used": [],
                                "grounding_refs": [], "stop": False}
                return LLMResult(text=json.dumps(response, ensure_ascii=False), mode="remote", model=model)
            if messages[-1]["role"] != "tool":
                return LLMResult(text="", mode="remote", model=model, tool_calls=[{
                    "id": "same-provider-id-across-rounds", "type": "function", "function": {
                        "name": "search_health_context", "arguments": '{"domain":"user","keywords":["血压"]}'}}])
            result = json.loads(messages[-1]["content"])
            self.assertTrue(result["ok"])
            self.assertTrue(result["results"])
            return LLMResult(text="查到血压记录了，可以把日期和数值一起记下来。", mode="remote", model=model)

        with tempfile.TemporaryDirectory() as root:
            self.patient(Path(root)/"source")
            pack = load_seeds()
            pack["seeds"] = [seed for seed in pack["seeds"] if seed["id"] == "bp_latest"]
            with patch.dict(os.environ, {"LLM_API_URL": "https://llm.example.invalid/v1", "LLM_API_KEY": "test-key", "TRAJECTORY_STORE_CONTENT": "1"}), \
                 patch.object(LLMClient, "_call_once", new=fake_endpoint):
                report = run_patient(patient_id="r001", data_dir=Path(root)/"source", output_dir=Path(root)/"run",
                                     mode="dialogue", count=1, max_turns=2, seed_pack=pack, llm_mode="remote",
                                     model=None, user_model="user-a", agent_model="agent-b",
                                     embedder_kind="hash", knowledge_dir=str(Path(root)/"no-knowledge"))
            self.assertEqual(report["status"], "complete")
            rollout = json.loads(Path(report["trajectories_path"]).read_text())
            self.assertTrue(rollout["trace_complete"])
            self.assertTrue(rollout["tool_trace_complete"])
            self.assertEqual(rollout["tool_call_count"], 2)
            self.assertEqual(len(rollout["tool_requests"]), 2)
            self.assertEqual(len(rollout["tool_executions"]), 2)
            markdown = (Path(root)/"run/dialogues"/f"{rollout['scenario_id']}.md").read_text()
            self.assertIn("本轮工具调用", markdown)
            self.assertIn("search_health_context", markdown)
            self.assertIn('"domain": "user"', markdown)
            self.assertEqual([entry["round"] for entry in rollout["tool_executions"]], [1, 2])
            self.assertEqual(len({entry["span_id"] for entry in rollout["tool_executions"]}), 2)
            run_ids = {run["run_id"] for run in rollout["model_runs"]}
            for execution in rollout["tool_executions"]:
                self.assertIn(execution["model_run_id"], run_ids)
                self.assertEqual(execution["arguments"]["domain"], "user")
                self.assertTrue(execution["result"]["results"])
            for turn in rollout["turns"]:
                if turn["role"] != "assistant":
                    continue
                self.assertEqual(len(turn["tool_executions"]), 1)
                self.assertTrue(turn["tool_definitions"])
                self.assertTrue(any(row["role"] == "assistant" and row.get("tool_calls")
                                    for row in turn["agent_messages"]))
                self.assertTrue(any(row["role"] == "tool" for row in turn["agent_messages"]))
            self.assertTrue(report["source_unchanged"])

    def test_agent_message_content_policy_keeps_message_hash_only(self):
        class RemoteLLM:
            mode = "remote"
            def chat(self, messages, **kwargs):
                return LLMResult(text="先做一件就好。", mode="remote", model="test-agent")
        with tempfile.TemporaryDirectory() as root:
            profile = self.setup_profile(root)
            scenario = generate_questions(profile, load_seeds(), 1, LLMClient(mode="mock"), "test").scenarios[0]
            agent = HarnessSimulationAgent("r001", Path(root)/"r001", RemoteLLM(),
                                           knowledge_dir=str(Path(root)/"no-knowledge"))
            with patch.dict(os.environ, {"TRAJECTORY_STORE_CONTENT": "0"}):
                answer = agent.answer(scenario, [], scenario.query, "2026-08-10")
            self.assertIsNone(answer["agent_messages"])
            self.assertIn("sha256", answer["agent_messages_record"])
            self.assertNotIn("content", answer["agent_messages_record"])


if __name__ == "__main__":
    unittest.main()
