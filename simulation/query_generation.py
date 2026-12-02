from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable

from memory_store import (CGAProfileStore, LifestyleProfileStore,
                          PlanVersionStore)
from schemas import LifestyleProfile
from simulation.schemas import (GroundedFact, QueryProfile, QueryScenario,
                                ScenarioValidation)


def _compact(text: str, limit: int = 500) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def _parse_time(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value.replace(tzinfo=None) if value.tzinfo else value
    text = str(value or "").strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return parsed.replace(tzinfo=None) if parsed.tzinfo else parsed
    except ValueError:
        return None


def _temporal_meta(occurred_at: datetime | None, reference_time: datetime | None,
                   category: str, confidence: float) -> tuple[int | None, str, float]:
    if category == "demographic":
        return None, "background", 0.25
    if occurred_at is None or reference_time is None:
        return None, "undated", round(0.3 + confidence * 0.1, 3)
    age_days = max(0, (reference_time.date() - occurred_at.date()).days)
    if age_days <= 30:
        bucket, base = "current", 1.0
    elif age_days <= 90:
        bucket, base = "recent", 0.72
    else:
        bucket, base = "history", max(0.18, 0.48 - min(age_days, 730) / 2500)
    category_bonus = {
        "confirmed_plan": 0.20, "health_problem": 0.15, "lifestyle": 0.05,
    }.get(category, 0.0)
    return age_days, bucket, round(min(2.0, base + category_bonus + confidence * 0.1), 3)


def _with_temporal_meta(fact: GroundedFact, reference_time: datetime | None) -> GroundedFact:
    age, bucket, score = _temporal_meta(
        fact.occurred_at, reference_time, fact.category, fact.confidence)
    return fact.model_copy(update={
        "age_days": age, "temporal_bucket": bucket, "priority_score": score,
    })


def build_query_profile(patient_id: str, data_dir: str | Path,
                        max_event_facts: int = 24) -> QueryProfile:
    """Build a compact, source-linked and time-aware profile without an LLM.

    Core health problems and their source events are retained. Remaining event slots
    are filled newest-first, so long records do not crowd recent state out of context.
    """
    if max_event_facts < 0:
        raise ValueError("max_event_facts 不能小于0，0表示保留全部事件")
    pdir = Path(data_dir) / patient_id
    if not pdir.is_dir():
        raise FileNotFoundError(f"未找到居民目录 {pdir}")
    profile = CGAProfileStore(str(pdir)).load()
    if profile is None:
        raise FileNotFoundError(f"未找到 {pdir / 'cga_profile.json'}")
    lifestyle = (LifestyleProfileStore(str(pdir)).load()
                 or LifestyleProfile(patient_id=patient_id))
    plans = PlanVersionStore(str(pdir))
    raw_events: list[tuple[dict, datetime | None]] = []
    event_times: dict[str, datetime] = {}
    raw_dir = pdir / "raw_events"
    for path in sorted(raw_dir.glob("event_*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        event_id = str(event.get("event_id") or path.stem)
        event["event_id"] = event_id
        occurred_at = _parse_time(event.get("occurred_at"))
        raw_events.append((event, occurred_at))
        if occurred_at:
            event_times[event_id] = occurred_at

    timeline_times = list(event_times.values())
    timeline_times.extend(s.as_of for s in profile.domains)
    timeline_times.extend(s.as_of for s in lifestyle.domains)
    confirmed = plans.current_confirmed()
    if confirmed:
        timeline_times.append(confirmed.confirmed_at or confirmed.generated_at)
    reference_time = max(timeline_times) if timeline_times else None

    facts: list[GroundedFact] = [GroundedFact(
        fact_id="demographic:basic", category="demographic",
        text=f"{profile.age or '年龄未知'}岁，性别{profile.gender}", confidence=1.0,
        source_refs=["cga_profile.json#demographic"])]
    valid_refs: set[str] = {"cga_profile.json#demographic"}
    anchored_event_refs: set[str] = set()

    seen_problems = set()
    problem_times: dict[str, datetime] = {}
    for snapshot in profile.domains:
        for problem in snapshot.problems:
            problem_times[problem.problem_id] = max(
                snapshot.as_of, problem_times.get(problem.problem_id, snapshot.as_of))
    for problem in sorted(profile.latest_problems(), key=lambda x: x.priority):
        if problem.problem_id in seen_problems:
            continue
        seen_problems.add(problem.problem_id)
        refs = list(dict.fromkeys(problem.source_events))
        valid_refs.update(refs)
        anchored_event_refs.update(refs)
        detail = "；".join(filter(None, [problem.name, problem.control_status,
                                         "；".join(problem.evidence),
                                         problem.medication_note or "", problem.key_focus]))
        facts.append(GroundedFact(
            fact_id=f"problem:{problem.problem_id}", category="health_problem",
            text=_compact(detail), source_refs=refs, confidence=problem.confidence,
            occurred_at=problem_times.get(problem.problem_id)))

    # Lifestyle and confirmed-plan source events also remain eligible even when old:
    # they explain the currently effective patient state.
    for snapshot in lifestyle.all_effective_values().values():
        if snapshot is not None:
            anchored_event_refs.update(snapshot.source_event_ids)
    if confirmed:
        anchored_event_refs.add(confirmed.trigger_event_id)

    ranked_events = sorted(
        raw_events,
        key=lambda row: (row[0]["event_id"] in anchored_event_refs,
                         row[1] or datetime.min,
                         float(row[0].get("confidence", 0.7))),
        reverse=True,
    )
    anchored = [row for row in ranked_events if row[0]["event_id"] in anchored_event_refs]
    selected_events = list(anchored)
    for row in ranked_events:
        if row in selected_events:
            continue
        if max_event_facts and len(selected_events) >= max_event_facts:
            break
        selected_events.append(row)
    for event, occurred_at in selected_events:
        event_id = event["event_id"]
        valid_refs.add(event_id)
        raw = _compact(event.get("raw_text") or "", 350)
        summary = _compact(event.get("summary") or "", 160)
        facts.append(GroundedFact(
            fact_id=f"event:{event_id}", category="event",
            text=_compact(f"{event.get('occurred_at', '')} {event.get('category', '')}：{summary}；{raw}"),
            source_refs=[event_id], confidence=float(event.get("confidence", 0.7)),
            occurred_at=occurred_at))

    interaction_preference = ""
    for domain, snapshot in lifestyle.all_effective_values().items():
        if snapshot is None:
            continue
        refs = list(dict.fromkeys(snapshot.source_event_ids))
        valid_refs.update(refs)
        anchored_event_refs.update(refs)
        summary = snapshot.fields.get("summary") or json.dumps(snapshot.fields, ensure_ascii=False)
        facts.append(GroundedFact(
            fact_id=f"lifestyle:{domain}", category="lifestyle",
            text=_compact(summary), source_refs=refs, confidence=snapshot.confidence,
            occurred_at=snapshot.as_of))
        if domain == "interaction_pref":
            interaction_preference = _compact(summary)

    if confirmed:
        plan_ref = f"plan_versions.json#{confirmed.plan_id}-v{confirmed.version}"
        refs = list(filter(None, [plan_ref, confirmed.trigger_event_id]))
        facts.append(GroundedFact(
            fact_id=f"confirmed_plan:{confirmed.plan_id}-v{confirmed.version}",
            category="confirmed_plan", text=confirmed.content,
            source_refs=refs, confidence=1.0,
            occurred_at=confirmed.confirmed_at or confirmed.generated_at))
        valid_refs.update(refs)

    facts = [_with_temporal_meta(fact, reference_time) for fact in facts]
    demographic = [f for f in facts if f.category == "demographic"]
    temporal = [f for f in facts if f.category != "demographic"]
    bucket_rank = {"current": 4, "recent": 3, "undated": 2, "history": 1, "background": 0}
    # Time is the primary order inside each bucket. The score only breaks ties,
    # preventing a high-confidence old measurement from crowding a newer one upward.
    temporal.sort(key=lambda f: (
        bucket_rank[f.temporal_bucket], f.occurred_at or datetime.min,
        f.priority_score), reverse=True)
    facts = demographic + temporal
    ref_text = reference_time.strftime("%Y-%m-%d") if reference_time else "未知"
    return QueryProfile(
        patient_id=patient_id, deceased=profile.deceased, age=profile.age, gender=profile.gender,
        facts=facts, valid_source_refs=sorted(valid_refs),
        interaction_preference=interaction_preference,
        reference_time=reference_time,
        temporal_guidance=(
            f"时间锚点为{ref_text}。current为30天内，recent为31-90天，history为更早记录；"
            "生成当前状态问题时优先current/recent，同类信息冲突以较新记录为准。"
            "history仅用于病程回顾，但核心慢病不得因记录较早而删除。"
        ),
        omitted_event_count=max(0, len(raw_events) - len(selected_events)))


def _normalized_query(text: str) -> str:
    return re.sub(r"[\s，。！？、,.!?；;：:]", "", text).lower()


def _bigrams(text: str) -> set[str]:
    text = _normalized_query(text)
    return {text[i:i + 2] for i in range(max(0, len(text) - 1))}


def _similarity(a: str, b: str) -> float:
    aa, bb = _bigrams(a), _bigrams(b)
    return len(aa & bb) / max(1, len(aa | bb))


def validate_scenarios(rows: Iterable[QueryScenario], profile: QueryProfile,
                       duplicate_threshold: float = 0.78
                       ) -> tuple[list[QueryScenario], list[dict]]:
    """Apply deterministic grounding, isolation and duplicate checks."""
    fact_ids = {f.fact_id for f in profile.facts}
    source_refs = set(profile.valid_source_refs)
    accepted: list[QueryScenario] = []
    rejected: list[dict] = []
    for scenario in rows:
        errors, warnings = [], []
        if scenario.patient_id != profile.patient_id:
            errors.append("patient_id不匹配")
        invalid_facts = sorted(set(scenario.facts_used) - fact_ids)
        if invalid_facts:
            errors.append("不存在的facts_used：" + "、".join(invalid_facts))
        invalid_refs = sorted(set(scenario.grounding_refs) - source_refs)
        if invalid_refs:
            errors.append("不存在的grounding_refs：" + "、".join(invalid_refs))
        if scenario.scenario_mode == "record_grounded":
            if not scenario.grounding_refs:
                errors.append("档案事实问题缺少grounding_refs")
            if scenario.simulated_changes:
                errors.append("档案事实问题不能包含simulated_changes")
        elif not scenario.simulated_changes:
            errors.append("假设场景必须显式声明simulated_changes")
        if not scenario.expected_routes:
            warnings.append("未声明expected_routes")
        duplicate = next((x for x in accepted
                          if _similarity(x.query, scenario.query) >= duplicate_threshold), None)
        if duplicate:
            errors.append(f"与{duplicate.scenario_id}过于相似")
        scenario.validation = ScenarioValidation(
            valid=not errors, errors=errors, warnings=warnings)
        if errors:
            rejected.append({"scenario": scenario.model_dump(mode="json"), "errors": errors})
        else:
            accepted.append(scenario)
    return accepted, rejected
