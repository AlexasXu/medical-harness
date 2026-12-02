from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class GroundedFact(BaseModel):
    fact_id: str
    category: Literal["demographic", "health_problem", "event", "lifestyle", "confirmed_plan"]
    text: str
    source_refs: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    occurred_at: Optional[datetime] = None
    age_days: Optional[int] = Field(default=None, ge=0)
    temporal_bucket: Literal["current", "recent", "history", "undated", "background"] = "undated"
    priority_score: float = Field(default=0.0, ge=0.0, le=2.0)


class QueryProfile(BaseModel):
    patient_id: str
    deceased: bool = False
    age: Optional[int] = None
    gender: str = "unknown"
    facts: list[GroundedFact] = Field(default_factory=list)
    valid_source_refs: list[str] = Field(default_factory=list)
    interaction_preference: str = ""
    reference_time: Optional[datetime] = None
    temporal_guidance: str = ""
    omitted_event_count: int = Field(default=0, ge=0)
    generated_at: datetime = Field(default_factory=datetime.now)


class SimulatedChange(BaseModel):
    change_type: Literal["symptom", "metric", "medication", "behavior", "followup"]
    value: str
    simulated: bool = True


class ScenarioValidation(BaseModel):
    valid: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class QueryScenario(BaseModel):
    scenario_id: str
    patient_id: str
    scenario_mode: Literal["record_grounded", "counterfactual"]
    speaker: Literal["patient", "family", "caregiver"]
    intent: str
    seed_id: str = ""
    topic: str = ""
    expected_tools: list[str] = Field(default_factory=list)
    query: str = Field(min_length=2, max_length=300)
    risk_level: Literal["normal", "watch", "urgent"] = "normal"
    facts_used: list[str] = Field(default_factory=list)
    grounding_refs: list[str] = Field(default_factory=list)
    expected_routes: list[Literal["user", "knowledge"]] = Field(default_factory=list)
    expected_behaviors: list[str] = Field(default_factory=list)
    forbidden_behaviors: list[str] = Field(default_factory=list)
    simulated_changes: list[SimulatedChange] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    generator_model: str = ""
    generator_run_id: Optional[str] = None
    generator_route_id: Optional[str] = None
    generator_usage: dict[str, Any] = Field(default_factory=dict)
    prompt_version: str = "patient_query_generator_v2"
    validation: ScenarioValidation = Field(default_factory=ScenarioValidation)


class ScenarioSet(BaseModel):
    run_id: str
    patient_id: str
    prompt_version: str
    generator_model: str
    generation_metadata: dict[str, Any] = Field(default_factory=dict)
    requested_count: int
    scenarios: list[QueryScenario] = Field(default_factory=list)
    rejected: list[dict[str, Any]] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=datetime.now)


class ResidentTurn(BaseModel):
    """Only observable speech and provenance, never hidden reasoning."""

    utterance: str = Field(default="", max_length=500)
    facts_used: list[str] = Field(default_factory=list)
    grounding_refs: list[str] = Field(default_factory=list)
    stop: bool = False
    stop_reason: str = ""
