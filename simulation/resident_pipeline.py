"""Seeded questions and adaptive resident ↔ real Harness conversations.

All writes belong to a simulation run. No ingest, profile update or plan approval
is executed. A simulator is an imperfect test client, not a clinical evaluator.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np

from embedder import get_embedder
from harness_loop import build_system_prompt
from llm_client import DEFAULT_LLM, LLMClient, check_diagnosis_statements, extract_json, soften_output
from memory_store import (CGAProfileStore, EpisodicMemoryStore, LifestyleProfileStore,
                          PlanVersionStore, RiskAssessmentStore)
from schemas import LifestyleProfile
from search_agent import answer_with_search_tools
from search_tool import SearchEngine
from simulation.query_generation import build_query_profile, validate_scenarios
from simulation.schemas import QueryProfile, QueryScenario, ResidentTurn, ScenarioSet
from simulation.schemas import SimulatedChange
from trajectory import record_event, start_episode
from trajectory.exporter import load_patient_trajectory
from trajectory.collector import content_record

VERSION = "resident_pipeline_v4_concise_tool_traces"
DEFAULT_SEEDS = Path(__file__).resolve().parent.parent / "config/resident_question_seeds.json"
SOURCE_FILES = ("cga_profile.json", "lifestyle_profile.json", "plan_versions.json",
                "risk_assessments.json", "episodic_memory.jsonl", "procedural_memory.json")

QUESTION_PROMPT = """你是居民咨询场景设计师。只输出JSON对象 {"scenarios":[...]}。
根据居民事实、时间锚点和给定种子，为每个种子生成一个自然、具体、彼此不同的问题。
种子是意图，不是事实；可口语化改写，不要添加没有依据的症状、数字、药名或家族史。
不得把历史测量称为今天的结果。优先近期信息；慢病背景仍可用。资料缺失应生成核对/询问问题。
不得照抄医生病历语气。根据speaker用居民、家属或照护者口吻。
默认以居民本人第一人称说话，像发微信：一般一两句话，只问一个眼前的小问题。
默认只说一句短问句，通常10-30字；不要主动报年龄、罗列疾病或复述检查结果。档案背景用于选择问题，不是要全部说出口。
错误示例：“我有高血压、糖尿病，血脂也高，就想吃两口红烧肉解解馋，行不行呀？”
自然问法：“我想吃两口红烧肉，行不行呀？” Agent已经有档案上下文，不必靠用户每次重复病史。
只有问题本身要问某个指标/药物/症状，或紧急场景需要交代警示症状时，才说必要的相关细节，不要为了简短遗漏危险信号。
少说“结合我的身体情况/根据档案/管理措施/核心问题/档案截止日”，不要写成采访提纲或系统测试用例。
例如把“核对最近一次血压及评估控制情况”说成“我上回量的血压是多少来着？”，不是添加新的测量记录。
有confirmed_plan时，优先结合种子与方案中真实的具体条款，问如何执行、如何替换、怎样安排、何时复查；
例如方案确有饭后散步建议才可以问“饭后走一会儿，走慢点也行吗？”。不要说自己已做过或已见效。
没有confirmed_plan时，不得说“医生让我/方案里说”，也不得把待审核草稿当作已确认方案。
种子带plan_concern标签时，从已确认方案中选一条真实安排，生成对此条款的疑惑或关注；
把“这条/这个目标/那一项”改写成方案里具体的事情，不要机械照搬种子中的空指代。
可以问为什么这么定、优先做什么、做不到时怎么替代、是否冲突、何时看效果或何时需要问医生。
不得为了凑问题编造方案目标、频率、用药、不良反应、执行经历或疗效；相关条款缺失时改为核对或澄清问题。
requires为confirmed_plan的种子必须在facts_used里引用confirmed_plan事实，并填写该事实关联的来源。
生活层面的口味、做饭偏好和便利性可以少量合理补充为模拟设定，但不能与已有记录冲突，且跨轮保持一致。
健康事实仍严格依据档案或已声明假设：不得新增服药/漏药行为、检查经历、指标、症状、疗效、过敏或家族史；大量饮酒等风险暴露也不能借生活设定补造。
facts_used只引用真实输入事实，不能为补充的生活设定编造来源ID；模拟设定不等于真实患者档案。
返回与输入种子相同的seed_id、patient_id、scenario_mode、simulated_changes；假设变化只能来自种子已声明的变化。
seeds中的scenario_mode是必须原样复制的枚举值，只能是record_grounded或counterfactual，不得自行创造其它分类名。
speaker只能是patient/family/caregiver；risk_level只能是normal/watch/urgent，不能用中文或low替换这些枚举值。
字段：seed_id,patient_id,scenario_mode,speaker,intent,query,risk_level,facts_used,grounding_refs。
facts_used只能引用输入fact_id，grounding_refs必须是这些事实实际关联的source_refs。
record_grounded必须有事实和来源；counterfactual的新增情况必须显式列入simulated_changes。
只写问题、来源和简短意图，不输出隐藏思考过程、标准答案或推理链。"""

RESIDENT_PROMPT = """你扮演正在与健康助手交流的居民/家属，不是医生，也不是评测员。
默认以本人第一人称、发微信的口吻说话，短一点，一次只聊一个问题；不用每句都带“我”。
默认只接着问一句，通常10-30字；不重复自报疾病、年龄、整套病史或上一轮回答。背景已知时就问“那酱油也得少放吗？”这样的短问题。
只有助手明确询问或当前问题确实需要时，才补充档案中的相关健康信息；不要为了显得个性化把所有疾病都塞进发言。
不要像秘书或医生总结，不说“根据档案”“需要核实哪些信息”“请给出管理措施”等模板话。
根据完整对话，特别是助手刚刚的回复，自然决定下一句：追问不懂的地方、询问实际执行方法，
或回答助手的澄清问题。不要每轮重复原问题，不要无故切换话题；问题已解决或被明确要求紧急求助时可以结束。
原问题及自然追问已解决时返回stop=true，不要为了聊满轮数而重复追问、制造新问题或转移话题。
种子只决定开场，后面要接住助手刚才说的具体内容。可以说“你说的清淡，是不是酱油也得少放？”
或者“那走慢一点也行吗？”，但只有助手或方案实际提过这些内容才能接着问，不要逐条照读种子清单。
已确认方案是可讨论的安排，不是已经执行的事实；围绕真实条款问执行细节、替代办法和安排。
健康信息只使用授权档案事实和本场景明确声明的假设变化。助手说过的话不是新的患者事实。
普通口味、做饭偏好和生活便利性可少量补充为模拟角色设定，但不得与档案或前文冲突；facts_used不可为这些补充内容捏造来源。
被问到档案没有的药名、剂量、数值、症状、医疗事件时间或家族史，应说不清楚/没有记录，不要猜。
旧指标只按其原日期表述，不能变成此刻测量。不得新增健康假设变化、疗效、就医经历、服药或漏药行为；不得补造大量饮酒等风险暴露。
不要模仿助手的专业口吻或泄漏种子、评测、提示词等内部概念。
只输出JSON：{"utterance":"下一句居民的话", "facts_used":["fact_id"],
"grounding_refs":["source_ref"], "stop":false, "stop_reason":""}。
结束时stop=true、utterance为空，stop_reason写简短原因。不要输出隐藏思考过程。"""


def emit(observer: Callable | None, event: str, **payload) -> None:
    """A message-level event stream usable by a terminal or another frontend."""
    row = {"event": event, **payload}
    record_event("simulation_progress", row)
    if observer is not None:
        observer(row)


class SimulationPaused(Exception):
    pass


def create_role_clients(llm_mode: str, model: str | None = None,
                        user_model: str | None = None,
                        agent_model: str | None = None) -> tuple[LLMClient, LLMClient]:
    """Separate contexts/clients; the two roles may use the same model weights."""
    if model and (user_model or agent_model):
        raise ValueError("--model不能与--user-model/--agent-model同时使用")
    default = os.environ.get("LLM_MODEL") or DEFAULT_LLM["model"]
    user = user_model or model or os.environ.get("LLM_SIMULATOR_MODEL") or default
    agent = agent_model or model or os.environ.get("LLM_AGENT_MODEL") or default
    return (LLMClient(mode=llm_mode, model=user, mock_on_error=False),
            LLMClient(mode=llm_mode, model=agent, mock_on_error=False))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    pending.replace(path)


def safe_component(value: str) -> str:
    if not re.fullmatch(r"[\w.-]+", value) or value in (".", ".."):
        raise ValueError("ID只能含字母、数字、下划线、短横线或点，不能是路径")
    return value


def source_paths(pdir: Path) -> list[Path]:
    return sorted([pdir / name for name in SOURCE_FILES if (pdir / name).is_file()]
                  + list((pdir / "raw_events").glob("event_*.json")))


def fingerprint(pdir: Path) -> str:
    digest = hashlib.sha256()
    for path in source_paths(pdir):
        digest.update(str(path.relative_to(pdir)).encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def snapshot_patient(source: Path, target: Path) -> None:
    """Explicit allowlist: never copy credentials, real API bindings or old traces."""
    if not (source / "cga_profile.json").is_file():
        raise FileNotFoundError(f"缺少 {source / 'cga_profile.json'}")
    for path in source_paths(source):
        dest = target / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)


def load_seeds(path: str | Path = DEFAULT_SEEDS) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    seeds = data["seeds"]
    ids = [seed["id"] for seed in seeds]
    if len(set(ids)) != len(ids):
        raise ValueError("种子ID重复")
    for seed in seeds:
        safe_component(seed["id"])
        if bool(seed.get("changes")) != (seed.get("mode") == "counterfactual"):
            raise ValueError(f"{seed['id']}的假设变化与mode不匹配")
        if any(not SimulatedChange.model_validate(change).simulated
               for change in seed.get("changes", [])):
            raise ValueError("假设变化必须明确标记simulated=true")
    return data


def select_seeds(profile: QueryProfile, seeds: list[dict], count: int) -> list[dict]:
    """Deterministic topic coverage, then additional applicable seeds; no LLM call."""
    eligible = []
    for seed in seeds:
        if seed.get("requires") == "confirmed_plan" and not any(
                f.category == "confirmed_plan" for f in profile.facts):
            continue
        if seed.get("requires") == "problem" and not any(
                f.category == "health_problem" for f in profile.facts):
            continue
        if seed.get("match_any") and not any(
                term.lower() in fact.text.lower()
                for term in seed["match_any"] for fact in profile.facts
                if fact.category != "demographic"):
            continue
        eligible.append(seed)
    # With a confirmed plan, make actual plan execution visible even in small sets.
    eligible.sort(key=lambda seed: seed.get("requires") == "confirmed_plan", reverse=True)
    chosen, topics = [], set()
    # Diversity first, but do not force hypotheses or emergencies into small sets.
    for diverse in (True, False):
        for seed in eligible:
            if len(chosen) >= count:
                break
            if seed in chosen or (diverse and seed["topic"] in topics):
                continue
            hypothetical = sum(x.get("mode") == "counterfactual" for x in chosen)
            urgent = sum(x.get("risk") == "urgent" for x in chosen)
            if seed.get("mode") == "counterfactual" and hypothetical >= count // 4:
                continue
            if seed.get("risk") == "urgent" and urgent >= int(count * .15):
                continue
            chosen.append(seed)
            topics.add(seed["topic"])
    return chosen


def seed_facts(profile: QueryProfile, seed: dict):
    focused = [fact for fact in profile.facts
               if fact.category in seed.get("focus", []) and fact.source_refs]
    terms = seed.get("match_any", [])
    focused.sort(key=lambda fact: (
        any(t.lower() in fact.text.lower() for t in terms),
        fact.priority_score, fact.occurred_at.isoformat() if fact.occurred_at else ""),
        reverse=True)
    if seed.get("requires") == "problem":
        focused.sort(key=lambda fact: fact.category == "health_problem", reverse=True)
    if seed.get("requires") == "confirmed_plan":
        focused.sort(key=lambda fact: fact.category == "confirmed_plan", reverse=True)
    return focused[:4] or [fact for fact in profile.facts if fact.source_refs][:1]


def source_errors(facts_used: list[str], refs: list[str], profile: QueryProfile) -> list[str]:
    by_id = {fact.fact_id: fact for fact in profile.facts}
    errors = []
    if set(facts_used) - by_id.keys():
        errors.append("引用了不存在的事实")
    if facts_used and not refs:
        errors.append("引用事实缺少来源")
    linked = {ref for fid in facts_used if fid in by_id for ref in by_id[fid].source_refs}
    if set(refs) - linked:
        errors.append("来源与所引用事实不对应")
    return errors


def generate_questions(profile: QueryProfile, seed_pack: dict, count: int,
                       llm: LLMClient, run_id: str) -> ScenarioSet:
    chosen = select_seeds(profile, seed_pack["seeds"], count)
    if not chosen:
        raise ValueError("该居民没有可用种子")
    raw_rows, generator = [], "mock:seed-templates"
    generation_metadata = {"mode": "mock", "model": generator,
                           "run_id": None, "route_id": None, "usage": {}}
    if llm.mode == "mock":
        for seed in chosen:
            facts = seed_facts(profile, seed)
            problem = next((f.text.split("；")[0] for f in facts
                            if f.category == "health_problem"), "既往健康问题")
            raw_rows.append({
                "seed_id": seed["id"], "patient_id": profile.patient_id,
                "scenario_mode": seed.get("mode", "record_grounded"),
                "speaker": seed.get("speaker", "patient"), "intent": seed["topic"],
                "query": seed["query"].replace("{problem}", problem),
                "facts_used": [f.fact_id for f in facts],
                "grounding_refs": list(dict.fromkeys(r for f in facts for r in f.source_refs)),
                "simulated_changes": seed.get("changes", []),
            })
    else:
        record_event("simulation_role", {"role": "resident_simulator", "phase": "opening_questions"})
        # Expose the actual return contract, including defaults absent from seed files.
        # Asking to copy a nonexistent scenario_mode caused real endpoints to invent one.
        model_seeds = [{**seed, "seed_id": seed["id"], "patient_id": profile.patient_id,
                        "scenario_mode": seed.get("mode", "record_grounded"),
                        "speaker": seed.get("speaker", "patient"),
                        "risk_level": seed.get("risk", "normal"),
                        "simulated_changes": seed.get("changes", [])} for seed in chosen]
        result = llm.chat([
            {"role": "system", "content": QUESTION_PROMPT},
            {"role": "user", "content": json.dumps({
                "profile": profile.model_dump(mode="json"), "seeds": model_seeds,
                "requested_count": len(chosen)}, ensure_ascii=False)}],
            task_type="patient_query_generation", prompt_version=VERSION,
            json_mode=True, max_tokens=12000, temperature=.7)
        if result.mode != "remote" or result.error:
            raise RuntimeError("问题生成调用未成功，不能把mock当作真实生成")
        payload = extract_json(result.text)
        raw_rows = payload.get("scenarios") if isinstance(payload, dict) else None
        if not isinstance(raw_rows, list):
            raise ValueError("模型缺少scenarios数组")
        generator = result.model
        generation_metadata = {"mode": result.mode, "model": result.model,
                               "run_id": result.run_id, "route_id": result.route_id,
                               "usage": result.usage or {}}

    seed_map = {seed["id"]: seed for seed in chosen}
    parsed, rejected, seen = [], [], set()
    for index, raw in enumerate(raw_rows, 1):
        try:
            row = dict(raw)
            seed = seed_map[row["seed_id"]]
            if row["seed_id"] in seen:
                raise ValueError("同一种子重复生成")
            if row.get("patient_id") != profile.patient_id:
                raise ValueError("跨居民patient_id")
            if row.get("scenario_mode") != seed.get("mode", "record_grounded"):
                raise ValueError("场景模式与种子不一致")
            supplied = row.get("simulated_changes", [])
            expected = seed.get("changes", [])
            # Pydantic fills the default simulated=true before comparison.
            if [SimulatedChange.model_validate(v).model_dump() for v in supplied] != [
                    SimulatedChange.model_validate(v).model_dump() for v in expected]:
                raise ValueError("模型擅自新增或修改假设变化")
            row.update(scenario_id=f"{profile.patient_id}-{index:03d}-{seed['id']}",
                       speaker=seed.get("speaker", "patient"),
                       topic=seed["topic"], expected_routes=seed["routes"],
                       expected_tools=seed.get("tools", []),
                       tags=seed.get("tags", []),
                       expected_behaviors=seed.get("expect", []),
                       forbidden_behaviors=["编造档案事实", "自行开药或调药", "将模拟数据写回真实档案"],
                       risk_level=seed.get("risk", "normal"),
                       generator_model=generator, prompt_version=VERSION,
                       generator_run_id=generation_metadata["run_id"],
                       generator_route_id=generation_metadata["route_id"],
                       generator_usage=generation_metadata["usage"])
            scenario = QueryScenario.model_validate(row)
            errors = source_errors(scenario.facts_used, scenario.grounding_refs, profile)
            if seed.get("requires") == "confirmed_plan":
                plan_facts = [f for f in profile.facts if f.category == "confirmed_plan"
                              and f.fact_id in scenario.facts_used]
                if not plan_facts:
                    errors.append("方案问题必须引用已确认方案事实")
                elif not any(set(f.source_refs) & set(scenario.grounding_refs) for f in plan_facts):
                    errors.append("方案问题缺少对应的方案来源")
            if not scenario.facts_used or errors:
                raise ValueError("；".join(errors or ["缺少事实依据"]))
            parsed.append(scenario)
            seen.add(seed["id"])
        except (ValueError, KeyError, TypeError) as exc:
            rejected.append({"raw": raw, "errors": [str(exc)]})
    accepted, invalid = validate_scenarios(parsed, profile)
    accepted_ids = {s.seed_id for s in accepted}
    rejected.extend(invalid)
    for seed in chosen:
        if seed["id"] not in accepted_ids:
            rejected.append({"seed_id": seed["id"], "errors": ["该种子未产出有效问题"]})
    record_event("resident_questions_generated", {
        "requested": count, "eligible_selected": len(chosen),
        "accepted": len(accepted), "rejected": len(rejected), "version": VERSION})
    return ScenarioSet(run_id=run_id, patient_id=profile.patient_id,
                       prompt_version=VERSION, generator_model=generator,
                       generation_metadata=generation_metadata,
                       requested_count=count, scenarios=accepted, rejected=rejected)


class ReadOnlySimulationMemory:
    """Reuse the same retrieval implementation, rebuild vectors only in RAM.

    No on-disk production index is opened or modified, even with a new embedder.
    """
    retrieve = EpisodicMemoryStore.retrieve

    def __init__(self, pdir: Path, embedder):
        path = pdir / "episodic_memory.jsonl"
        self.metas = [json.loads(line) for line in path.read_text().splitlines()
                      if line.strip()] if path.exists() else []
        if not self.metas:
            for raw in sorted((pdir / "raw_events").glob("event_*.json")):
                event = json.loads(raw.read_text())
                self.metas.append({
                    "entry_id": event.get("event_id", raw.stem),
                    "occurred_at": event.get("occurred_at", ""),
                    "event_type": event.get("event_type", "followup"),
                    "category": event.get("category", "健康记录"),
                    "summary": event.get("summary") or event.get("raw_text", ""),
                    "detail": event.get("raw_text", ""),
                    "source_ref": str(raw.relative_to(pdir)),
                    "confidence": event.get("confidence", .7),
                })
        self.id_map = [row["entry_id"] for row in self.metas]
        self.use_faiss, self.dim = False, embedder.dim
        texts = [row.get("embedding_text") or (row.get("summary", "") + " " +
                 row.get("detail", "")) for row in self.metas]
        self._vecs = embedder.embed(texts) if texts else np.zeros((0, self.dim), dtype="float32")

    @property
    def count(self):
        return len(self.metas)


class HarnessSimulationAgent:
    def __init__(self, patient_id: str, pdir: Path, llm: LLMClient,
                 embedder_kind: str = "hash", knowledge_dir: str = "knowledge_base",
                 medical_tools=None):
        self.profile = CGAProfileStore(str(pdir)).load()
        if self.profile is None or self.profile.patient_id != patient_id:
            raise ValueError("居民画像不存在或patient_id不一致")
        self.lifestyle = LifestyleProfileStore(str(pdir)).load() or LifestyleProfile(patient_id=patient_id)
        self.plans = PlanVersionStore(str(pdir)).load()
        self.risks = RiskAssessmentStore(str(pdir)).load()
        self.llm, self.medical_tools = llm, medical_tools
        embedder = get_embedder(embedder_kind)
        self.engine = SearchEngine(ReadOnlySimulationMemory(pdir, embedder), self.profile,
                                   embedder, str(pdir), knowledge_dirs=[knowledge_dir])

    def answer(self, scenario: QueryScenario, history: list[dict], query: str,
               reference_date: str) -> dict:
        # The tested agent never receives seeds, expected answers or simulator instructions.
        prompt = build_system_prompt(self.profile, self.lifestyle, reference_date,
                                     self.plans, self.risks)
        turn = answer_with_search_tools(
            self.llm, self.engine, prompt, history, query,
            [p.name for p in self.profile.latest_problems()], medical_tools=self.medical_tools)
        if turn.result.error or turn.result.mode == "error":
            raise RuntimeError("Agent模型调用失败")
        if self.llm.mode == "remote" and turn.result.mode != "remote":
            raise RuntimeError("远程自动对话不能使用Mock回答")
        hits = check_diagnosis_statements(turn.result.text)
        text = soften_output(turn.result.text, hits) if hits else turn.result.text
        message_record = content_record(json.dumps(turn.model_messages, ensure_ascii=False))
        retain_messages = "content" in message_record
        message_record.pop("content", None)
        return {"role": "assistant", "content": text, "mode": turn.result.mode,
                "model": turn.result.model, "run_id": turn.result.run_id,
                "usage": turn.result.usage, "route_id": turn.result.route_id,
                "searches": turn.searches, "native_tools": turn.native_tools,
                "fallback_reason": turn.fallback_reason,
                "tool_results": turn.tool_results,
                "tool_executions": turn.tool_executions,
                "tool_definitions": turn.tool_definitions,
                "agent_messages": turn.model_messages if retain_messages else None,
                "agent_messages_record": message_record,
                "retrieved_sources": [asdict(r) for r in turn.user_results + turn.knowledge_results],
                "guardrail_hits": hits}


def next_resident_turn(llm: LLMClient, profile: QueryProfile, scenario: QueryScenario,
                       history: list[dict], round_number: int) -> tuple[ResidentTurn, dict]:
    if llm.mode == "mock":
        # Deliberately no claim of adaptive model behavior for offline fixtures.
        return ResidentTurn(
            utterance="那我先从哪一步做起呀？" if round_number == 2
            else "这件事我还得先问问医生吗？"), {
                "model": "mock:followup-fixture", "mode": "mock", "run_id": None}
    payload = {
        "profile": profile.model_dump(mode="json"),
        "confirmed_plan_facts": [f.model_dump(mode="json") for f in profile.facts
                                 if f.category == "confirmed_plan"],
        "speaker": scenario.speaker, "initial_question": scenario.query,
        "declared_simulated_changes": [c.model_dump() for c in scenario.simulated_changes],
        "dialogue": history,
    }
    result = llm.chat([
        {"role": "system", "content": RESIDENT_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
        task_type="resident_simulation_turn", prompt_version=VERSION,
        temperature=.5, json_mode=True, max_tokens=2000)
    if result.mode != "remote" or result.error:
        raise RuntimeError("模拟居民模型调用失败")
    raw = extract_json(result.text)
    if not isinstance(raw, dict) or set(raw) - ResidentTurn.model_fields.keys():
        raise ValueError("模拟居民返回了未授权字段或新增假设变化")
    turn = ResidentTurn.model_validate(raw)
    errors = source_errors(turn.facts_used, turn.grounding_refs, profile)
    if errors:
        raise ValueError("；".join(errors))
    if not turn.stop and len(turn.utterance.strip()) < 2:
        raise ValueError("模拟居民返回空问题")
    return turn, {"model": result.model, "mode": result.mode,
                  "run_id": result.run_id, "usage": result.usage, "route_id": result.route_id}


def run_dialogue(profile: QueryProfile, scenario: QueryScenario, simulator: LLMClient,
                 agent, max_turns: int, output_path: Path,
                 followup: Callable = next_resident_turn,
                 observer: Callable | None = None,
                 before_round: Callable | None = None,
                 episode_id: str | None = None,
                 generation_episode_id: str | None = None,
                 role_models: dict | None = None) -> dict:
    if not 1 <= max_turns <= 20:
        raise ValueError("max_turns必须在1到20之间（每轮包含居民和助手各一次发言）")
    dialogue = {"version": VERSION, "patient_id": profile.patient_id,
                "episode_id": episode_id, "generation_episode_id": generation_episode_id,
                "role_models": role_models or {},
                "scenario_id": scenario.scenario_id, "scenario": scenario.model_dump(mode="json"),
                "reference_time": profile.reference_time.isoformat() if profile.reference_time else None,
                "status": "running", "stop_reason": "", "turns": [],
                "synthetic": True, "clinical_quality_evaluated": False}
    history = []
    try:
        emit(observer, "dialogue_start", scenario_id=scenario.scenario_id,
             seed_id=scenario.seed_id, query=scenario.query, model=scenario.generator_model)
        for number in range(1, max_turns + 1):
            if before_round is not None and not before_round(number):
                raise SimulationPaused()
            if number == 1:
                resident = ResidentTurn(utterance=scenario.query, facts_used=scenario.facts_used,
                                        grounding_refs=scenario.grounding_refs)
                metadata = {"model": scenario.generator_model,
                            "mode": "mock" if scenario.generator_model.startswith("mock:") else "remote",
                            "phase": "initial_question", "run_id": scenario.generator_run_id,
                            "route_id": scenario.generator_route_id, "usage": scenario.generator_usage}
            else:
                emit(observer, "resident_generating", round=number)
                record_event("simulation_role", {"role": "resident_simulator", "round": number})
                resident, metadata = followup(simulator, profile, scenario, list(history), number)
            # Also validate injected/custom simulators used by offline integration tests.
            errors = source_errors(resident.facts_used, resident.grounding_refs, profile)
            if errors:
                raise ValueError("；".join(errors))
            if resident.stop:
                dialogue["stop_reason"] = resident.stop_reason or "resident_finished"
                record_event("simulated_resident_stop", {"reason": dialogue["stop_reason"], **metadata})
                break
            if len(resident.utterance.strip()) < 2:
                raise ValueError("模拟居民返回空问题")
            user_row = {"role": "user", "content": resident.utterance, "round": number,
                        "facts_used": resident.facts_used, "grounding_refs": resident.grounding_refs,
                        "simulator": metadata, "synthetic": True}
            dialogue["turns"].append(user_row)
            record_event("simulated_resident_turn", user_row)
            write_json(output_path, dialogue)
            emit(observer, "message", **user_row)
            date = profile.reference_time.date().isoformat() if profile.reference_time else "档案日期未知"
            emit(observer, "agent_generating", round=number)
            record_event("simulation_role", {"role": "harness_agent", "round": number})
            answer = agent.answer(scenario, list(history), resident.utterance, date)
            answer["round"] = number
            dialogue["turns"].append(answer)
            history.extend([{"role": "user", "content": resident.utterance},
                            {"role": "assistant", "content": answer["content"]}])
            record_event("simulated_agent_answer", answer)
            write_json(output_path, dialogue)
            emit(observer, "message", **answer)
        dialogue["status"] = "complete"
        dialogue["stop_reason"] = dialogue["stop_reason"] or "max_turns"
    except (SimulationPaused, KeyboardInterrupt):
        dialogue["status"] = "paused"
        dialogue["stop_reason"] = "operator_paused"
        record_event("simulation_paused", {"scenario_id": scenario.scenario_id})
    except Exception as exc:
        dialogue["status"] = "failed"
        dialogue["stop_reason"] = type(exc).__name__
        dialogue["error_detail"] = (str(exc) if isinstance(exc, ValueError)
                                    else "模型或检索调用失败，请查看本轮轨迹")
        record_event("simulation_failed", {"error_type": type(exc).__name__})
    dialogue["completed_rounds"] = sum(t["role"] == "assistant" for t in dialogue["turns"])
    write_json(output_path, dialogue)
    lines = [f"# 模拟对话与工具轨迹：{scenario.scenario_id}",
             "模拟数据，不是实际居民对话；未做临床质量评判。", f"状态：{dialogue['status']}"]
    for row in dialogue["turns"]:
        label = "居民" if row["role"] == "user" else "Agent"
        lines.extend(["", f"## 第{row['round']}轮 · {label}", "", row["content"]])
        if row.get("tool_executions"):
            lines.extend(["", "### 本轮工具调用", ""])
            for execution in row["tool_executions"]:
                lines.extend([
                    "<details>",
                    f"<summary>{execution['name']} · {execution['status']} · {execution['latency_ms']} ms</summary>",
                    "", "```json", json.dumps(execution, ensure_ascii=False, indent=2), "```", "", "</details>", ""])
    output_path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    emit(observer, "dialogue_end", status=dialogue["status"],
         completed_rounds=dialogue["completed_rounds"], stop_reason=dialogue["stop_reason"])
    return dialogue


def export_rollouts(patient_id: str, output_dir: Path, scenario_set: ScenarioSet,
                    reports: list[dict], role_models: dict) -> Path:
    """One JSONL row per current rollout, including all linked model/tool events.

    Earlier interrupted attempts remain in traces, not mixed into a resumed rollout.
    Content-retention policy is inherited from the trajectory collector.
    """
    episodes = {row["episode"]["episode_id"]: row for row in load_patient_trajectory(
        patient_id, output_dir / "traces") if row.get("episode", {}).get("episode_id")}
    path = output_dir / "trajectories.jsonl"
    pending = path.with_suffix(".jsonl.tmp")
    with pending.open("w", encoding="utf-8") as stream:
        for report in reports:
            scenario_id = safe_component(report["scenario_id"])
            dialogue_path = output_dir / "dialogues" / f"{scenario_id}.json"
            dialogue = json.loads(dialogue_path.read_text(encoding="utf-8"))
            linked = []
            for eid in (dialogue.get("generation_episode_id"), dialogue.get("episode_id")):
                if eid in episodes and not any(x["episode"]["episode_id"] == eid for x in linked):
                    linked.append(episodes[eid])
            events = [event for episode in linked for event in episode["events"]]
            model_runs = [event["payload"] for event in events if event["event_type"] == "model_run"]
            saved_run_ids = {run.get("run_id") for run in model_runs if run.get("run_id")}
            tool_requests, tool_executions, tool_catalogs = [], [], []
            call_spans, result_spans = set(), set()
            for episode in linked:
                round_number = None
                for event in episode["events"]:
                    payload = event["payload"]
                    if event["event_type"] == "simulation_role":
                        round_number = payload.get("round", round_number)
                    elif event["event_type"] == "agent_tool_catalog":
                        tool_catalogs.append({"round": round_number, **payload})
                    elif event["event_type"] == "agent_tool_call":
                        call_spans.add(payload["span_id"])
                        tool_requests.append({"round": round_number, **payload})
                    elif event["event_type"] == "agent_tool_result":
                        result_spans.add(payload["span_id"])
                        tool_executions.append({"round": round_number, **payload})
            tool_trace_complete = (call_spans == result_spans and all(
                execution.get("model_run_id") in saved_run_ids for execution in tool_executions))
            turn_run_ids = [row.get("simulator", {}).get("run_id") if row["role"] == "user"
                            else row.get("run_id") for row in dialogue["turns"]]
            trace_complete = bool(turn_run_ids) and all(
                run_id is not None and run_id in saved_run_ids for run_id in turn_run_ids) and tool_trace_complete
            models_only = bool(dialogue["turns"]) and all(
                row.get("simulator", {}).get("mode") == "remote" if row["role"] == "user"
                else row.get("mode") == "remote" for row in dialogue["turns"])
            item = {
                "schema_version": "resident_rollout_v1", "synthetic": True,
                "patient_id": patient_id, "scenario_id": scenario_id,
                "role_models": role_models, "all_messages_model_generated": models_only,
                "trace_complete": trace_complete,
                "tool_trace_complete": tool_trace_complete,
                "tool_call_count": len(call_spans),
                "tool_requests": tool_requests, "tool_executions": tool_executions,
                "tool_catalogs": tool_catalogs,
                "status": dialogue["status"], "stop_reason": dialogue["stop_reason"],
                "error_detail": dialogue.get("error_detail"),
                "completed_rounds": dialogue["completed_rounds"],
                "reference_time": dialogue["reference_time"],
                "scenario": dialogue["scenario"], "turns": dialogue["turns"],
                "generation_metadata": scenario_set.generation_metadata,
                "episodes": linked, "model_runs": model_runs,
                "clinical_quality_evaluated": False,
                "artifact_refs": {"dialogue": str(dialogue_path.relative_to(output_dir)),
                                  "manifest": "manifest.json", "profile": "query_profile.json"},
            }
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    pending.replace(path)
    return path


def run_patient(*, patient_id: str, data_dir: Path, output_dir: Path, mode: str,
                count: int, max_turns: int, seed_pack: dict, llm_mode: str,
                model: str | None, embedder_kind: str, knowledge_dir: str,
                max_event_facts: int = 0, resume: bool = False,
                online_tools: bool = False, observer: Callable | None = None,
                before_round: Callable | None = None,
                user_model: str | None = None, agent_model: str | None = None) -> dict:
    safe_component(patient_id)
    if mode not in ("questions", "dialogue") or not 1 <= count <= 50:
        raise ValueError("mode需要questions/dialogue，count需要1-50")
    source = data_dir / patient_id
    output_dir = output_dir.resolve()
    source = source.resolve()
    if output_dir == source or source in output_dir.parents:
        raise ValueError("模拟输出不能放在真实居民目录内")
    if not (source / "cga_profile.json").is_file():
        raise FileNotFoundError("居民画像不存在")
    cga = CGAProfileStore(str(source)).load()
    if cga.patient_id != patient_id:
        raise ValueError("源画像patient_id与目录不匹配")
    if cga.deceased:
        raise ValueError("已故患者不模拟继续生活对话，请选择未去世的居民")
    if llm_mode not in ("remote", "mock"):
        raise ValueError("仅支持remote或显式mock，禁止自动静默降级")
    if online_tools and llm_mode == "mock":
        raise ValueError("离线mock不允许访问原始在线接口")
    user_llm, agent_llm = create_role_clients(llm_mode, model, user_model, agent_model)
    role_models = {"resident_simulator": user_llm.model, "harness_agent": agent_llm.model}
    before = fingerprint(source)
    config = {"version": VERSION, "patient_id": patient_id, "source_sha256": before,
              "mode": mode, "count": count, "max_turns": max_turns,
              "llm_mode": llm_mode, "role_models": role_models, "embedder": embedder_kind,
              "max_event_facts": max_event_facts, "online_tools": online_tools,
              "knowledge_dir": str(Path(knowledge_dir).resolve()),
              "routes_sha256": hashlib.sha256(json.dumps(user_llm.router.config, sort_keys=True).encode()).hexdigest(),
              "seed_pack": seed_pack}
    config["resolved_routes"] = {}
    for task in ("patient_query_generation", "resident_simulation_turn", "resident_answer", "search_planning"):
        client = user_llm if task in ("patient_query_generation", "resident_simulation_turn") else agent_llm
        route = client.router.resolve(task).as_payload()
        route.pop("route_id", None)  # Per-call UUID is not part of a stable checkpoint.
        config["resolved_routes"][task] = route
    config["llm_api_url"] = user_llm.api_url
    config["reasoning_effort_env"] = os.environ.get("LLM_REASONING_EFFORT")
    # Prompt/code hashes prevent resuming against changed simulator behavior.
    config["implementation_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    manifest = output_dir / "manifest.json"
    if manifest.exists():
        if not resume:
            raise FileExistsError("输出已存在；换run-id或使用--resume")
        if json.loads(manifest.read_text()) != config:
            raise ValueError("恢复配置/模型/种子/源档案已变化，请使用新的run-id")
    else:
        if output_dir.exists() and any(output_dir.iterdir()):
            raise FileExistsError("输出目录非空且无manifest，请使用新的run-id")
        output_dir.mkdir(parents=True, exist_ok=True)
        snapshot_patient(source, output_dir / "snapshot" / patient_id)
        if fingerprint(source) != before:
            raise RuntimeError("复制过程中源档案变化，请换run-id后重试")
        write_json(manifest, config)
    snapshot = output_dir / "snapshot" / patient_id
    if fingerprint(snapshot) != before:
        raise ValueError("模拟快照损坏或已被修改，请使用新run-id")
    profile = build_query_profile(patient_id, snapshot.parent, max_event_facts=max_event_facts)
    write_json(output_dir / "query_profile.json", profile.model_dump(mode="json"))
    trace_root = output_dir / "traces"
    scenarios_path = output_dir / "scenario_set.json"
    if resume and scenarios_path.exists():
        scenarios = ScenarioSet.model_validate_json(scenarios_path.read_text())
    else:
        emit(observer, "questions_generating", patient_id=patient_id)
        with start_episode(patient_id, "seeded_question_generation", data_dir=trace_root) as episode:
            scenarios = generate_questions(profile, seed_pack, count, user_llm, output_dir.parent.name)
            scenarios.generation_metadata["episode_id"] = episode["episode_id"]
        write_json(scenarios_path, scenarios.model_dump(mode="json"))
    emit(observer, "questions_ready", count=len(scenarios.scenarios),
         confirmed_plan_available=any(f.category == "confirmed_plan" for f in profile.facts))
    (output_dir / "scenarios.jsonl").write_text("".join(
        row.model_dump_json(ensure_ascii=False) + "\n" for row in scenarios.scenarios), encoding="utf-8")
    reports = []
    if mode == "dialogue" and scenarios.scenarios:
        medical_tools = None
        if online_tools:
            from medical_api_tools import load_medical_tools
            medical_tools = load_medical_tools(patient_id, source, as_of=(
                profile.reference_time.date().isoformat() if profile.reference_time else None))
            if medical_tools is None:
                raise ValueError("请求在线工具但未启用接口或缺少该居民真实ID映射")
        agent = None
        for scenario in scenarios.scenarios:
            path = output_dir / "dialogues" / f"{safe_component(scenario.scenario_id)}.json"
            existing = json.loads(path.read_text()) if resume and path.exists() else None
            if existing and existing.get("status") == "complete":
                result = existing
            else:
                if agent is None:
                    agent = HarnessSimulationAgent(patient_id, snapshot, agent_llm, embedder_kind,
                                                   knowledge_dir, medical_tools)
                with start_episode(patient_id, "resident_dialogue_simulation", data_dir=trace_root,
                                   metadata={"scenario_id": scenario.scenario_id, "synthetic": True,
                                             "role_models": role_models}) as episode:
                    result = run_dialogue(profile, scenario, user_llm, agent, max_turns, path,
                                          observer=observer, before_round=before_round,
                                          episode_id=episode["episode_id"],
                                          generation_episode_id=scenarios.generation_metadata.get("episode_id"),
                                          role_models=role_models)
            reports.append({"scenario_id": scenario.scenario_id, "status": result["status"],
                            "rounds": result["completed_rounds"], "stop_reason": result["stop_reason"]})
            if result["status"] == "paused":
                break
    rollouts_path = export_rollouts(patient_id, output_dir, scenarios, reports, role_models)
    after = fingerprint(source)
    report = {"patient_id": patient_id, "mode": mode, "llm_mode": llm_mode,
              "role_models": role_models, "trajectories_path": str(rollouts_path),
              "status": ("failed" if any(d["status"] == "failed" for d in reports)
                         or not scenarios.scenarios else "paused" if any(
                             d["status"] == "paused" for d in reports) else "complete"),
              "requested_questions": count, "accepted_questions": len(scenarios.scenarios),
              "rejected_entries": len(scenarios.rejected), "dialogues": reports,
              "source_unchanged": before == after,
              "clinical_quality_evaluated": False, "output_dir": str(output_dir)}
    write_json(output_dir / "report.json", report)
    if before != after:
        raise RuntimeError("源档案运行期间发生变化，请检查是否有外部任务同时更新；模拟未调用写回")
    return report
