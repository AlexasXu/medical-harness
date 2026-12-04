"""Pydantic 数据模型 —— 与生产版结构保持一致，demo 阶段只换持久化实现。

升级路径：生产版把存储换成 Postgres(pgvector) + Redis 时，本文件不动；
`HealthProblem` / 方案 schema 与 ai_label 标注管线共用同一套定义，
demo 产出的数据格式可直接喂回 ai_label 的标注/训练流程。
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional, get_args

from pydantic import BaseModel, Field

# 健康问题分类 —— 与 ai_label 抽取管线的「急症-慢病与肿瘤-风险-其它」三层逻辑对齐
HealthCategory = Literal["acute", "chronic", "tumor", "risk", "other"]

# CGA 领域（老年综合评估六大域）
CGADomain = Literal["medical", "functional", "cognitive", "nutrition", "medication", "psychosocial"]

# 生活画像领域（独立于 CGA 的六大域，回答"这个人日常怎么生活、怎么配合管理"）
LifestyleDomain = Literal["diet", "activity", "sleep", "adherence", "motivation", "interaction_pref"]

# 风险筛查结果状态。量表计算与 LLM 解耦：模型可抽取候选事实，但适用性、缺失项、
# 分值和阈值必须由版本化规则代码确定。
RiskAssessmentStatus = Literal["completed", "incomplete", "ineligible", "not_implemented"]
RiskInputStatus = Literal["observed", "reported", "derived", "missing"]


class HealthProblem(BaseModel):
    """单个健康问题（字段对应 ai_label 抽取管线的输出要素）。"""

    problem_id: str = Field(description="稳定 ID，如 prb-htn")
    name: str
    category: HealthCategory
    control_status: str = Field(description="客观控制状态，如：稳定但需加强监控 / 控制不佳 / 终末期")
    evidence: list[str] = Field(default_factory=list, description="最相关证据（带时间）")
    medication_note: Optional[str] = Field(default=None, description="用药关联 / 老年用药风险")
    key_focus: str = Field(default="", description="重点关注：当前核心矛盾或潜在风险，一句话")
    action_plan: list[str] = Field(default_factory=list, description="分层干预建议（立即 / 短期）")
    confidence: float = Field(ge=0.0, le=1.0, description="来源于证据优先级表（数据采集0.9/标签0.8/随访0.7/就诊0.2）或 LLM 自评")
    derived_from_llm: bool = False
    source_events: list[str] = Field(default_factory=list, description="支撑该问题的 raw event id")
    priority: int = Field(default=0, description="优先级排序，越小越靠前（对齐 ai_label 的优先级输出）")
    keywords: list[str] = Field(default_factory=list,
                                description="检索/事件关联用关键词（≤10 个，LLM 抽取）")


class CGADomainSnapshot(BaseModel):
    """某个 CGA 领域在某时间点的一份快照；画像更新 = 对应领域 append 一条新快照。"""

    domain: CGADomain
    as_of: datetime
    summary: str = Field(description="该领域当前状态的一句话概括")
    problems: list[HealthProblem] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    derived_from_llm: bool = True


class PatientCGAProfile(BaseModel):
    """完整 CGA 画像：domains 为扁平快照列表（按时间序 append）。"""

    patient_id: str
    gender: str = "unknown"
    age: Optional[int] = None
    deceased: bool = False
    domains: list[CGADomainSnapshot] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.now)

    # ---------- helpers ----------
    def latest_snapshot(self, domain: str) -> Optional[CGADomainSnapshot]:
        snaps = [s for s in self.domains if s.domain == domain]
        return max(snaps, key=lambda s: s.as_of) if snaps else None

    def effective_problems(self, domain: str) -> list[HealthProblem]:
        """该领域用于画像上下文的问题清单：
        若最新快照是仅 summary 的 LLM 增量（problems 为空），回退到最近一个有问题的快照，
        保证问题层不被增量快照"盖住"。"""
        snaps = [s for s in self.domains if s.domain == domain and s.problems]
        return max(snaps, key=lambda s: s.as_of).problems if snaps else []

    def latest_problems(self, category: Optional[str] = None) -> list[HealthProblem]:
        """全部领域最新快照中的问题，按 problem_id 去重（后写入的覆盖旧的）。"""
        out: dict[str, HealthProblem] = {}
        for s in self.domains:
            for p in s.problems:
                if category and p.category != category:
                    continue
                out[p.problem_id] = p
        return list(out.values())

    def add_snapshot(self, snapshot: CGADomainSnapshot) -> None:
        self.domains.append(snapshot)
        self.updated_at = datetime.now()


class RiskAssessmentInput(BaseModel):
    """量表单项输入及证据，用于分值回放和临床审计。"""

    name: str
    value: Any = None
    unit: str = ""
    observed_at: Optional[str] = None
    source_ref: str = ""
    status: RiskInputStatus = "missing"
    points: Optional[int] = None


class RiskAssessmentResult(BaseModel):
    """一次版本化风险筛查的完整结果；高风险不等同疾病诊断。"""

    assessment_id: str
    patient_id: str
    tool_code: str
    tool_name: str
    tool_version: str
    as_of: str
    status: RiskAssessmentStatus
    eligibility_reasons: list[str] = Field(default_factory=list)
    inputs: list[RiskAssessmentInput] = Field(default_factory=list)
    missing_fields: list[str] = Field(default_factory=list)
    score: Optional[float] = None
    score_max: Optional[float] = None
    risk_level: Optional[str] = None
    recommendation: str = ""
    rule_trace: list[str] = Field(default_factory=list,
                                  description="可公开审计的规则命中明细，不是模型隐藏推理")
    derived_from_llm: bool = False
    generated_at: datetime = Field(default_factory=datetime.now)


class RiskAssessmentSet(BaseModel):
    """患者风险筛查历史；同一工具可随新随访产生多个带时间的结果。"""

    patient_id: str
    assessments: list[RiskAssessmentResult] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.now)

    def latest(self, tool_code: Optional[str] = None) -> Optional[RiskAssessmentResult]:
        rows = [r for r in self.assessments if not tool_code or r.tool_code == tool_code]
        return max(rows, key=lambda r: r.generated_at) if rows else None

    def latest_by_tool(self) -> list[RiskAssessmentResult]:
        latest: dict[str, RiskAssessmentResult] = {}
        for row in self.assessments:
            old = latest.get(row.tool_code)
            if old is None or row.generated_at >= old.generated_at:
                latest[row.tool_code] = row
        return sorted(latest.values(), key=lambda r: r.tool_code)


class EpisodicMemoryEntry(BaseModel):
    """情景记忆条目：metadata 存 jsonl，embedding 由 faiss 管理（互不重复存储）。"""

    entry_id: str
    occurred_at: str  # ISO 时间
    event_type: Literal[
        "assessment", "followup", "hospitalization", "vital",
        "medication", "consultation", "lab", "chat", "plan", "lifestyle_signal",
        "plan_review_feedback",
    ]
    category: str = Field(description="摘要分类，如：跌倒风险 / 营养 / 肺功能")
    summary: str = Field(description="一句话摘要")
    detail: str = ""
    linked_problem_ids: list[str] = Field(default_factory=list)
    embedding_text: str = Field(description="实际用于向量化的文本（summary+detail+关联问题）")
    source_ref: str = Field(default="", description="raw_events/<file>")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)
    derived_from_llm: bool = False
    lifestyle_domain: Optional[str] = Field(default=None,
                                            description="仅 lifestyle_signal 事件：生活画像领域（diet/activity/sleep/...）")


RECORD_EVENT_TYPES = tuple(
    kind for kind in get_args(EpisodicMemoryEntry.model_fields["event_type"].annotation)
    if kind not in {"chat", "plan", "lifestyle_signal", "plan_review_feedback"}
)


class GuidelineChunk(BaseModel):
    """医学指南知识库的 chunk 元数据（§5.1）；患者无关、只读、离线摄取。"""

    chunk_id: str
    source_name: str          # 指南文档名（如：老年人用药安全）
    version: str = ""
    effective_date: str = ""  # 用于判断是否过期；文档未声明时为构建时的默认值
    section_title: str = ""
    applicable_population: str = ""   # 适用人群/分期；提取不到留空
    text: str
    chunk_index: int = 0      # 在原文中的顺序，方便追溯上下文
    source: str = ""          # 文献名（cateGrade，如「2022版《ada_kdigo…》_姚慧娟.pdf」）
    level: str = ""           # 证据等级（cateGrade2，如「II级」）
    year: str = ""            # 年份（cateGrade3）
    source_type: str = ""     # 源类型（cateGrade4，如指南/共识解读/系统综述）
    disease_tags: str = ""    # 疾病标签（源 disease 字段）
    evidence_type: str = "other"       # 标准化文献类型
    evidence_grade: str = "ungraded"   # high/moderate/low/very_low/ungraded
    evidence_quality: float = 0.5        # 检索重排分；不等同正式人工 GRADE
    recency_score: float = 0.6
    recommendation_strength: str = "unspecified"


class LifestyleDomainSnapshot(BaseModel):
    """生活画像某个领域在某时间点的一份快照。

    source / authority_level 区分两类来源的权威度：
    - inferred_chat=1（对话弱信号，噪声大）
    - user_self_report=2 / device_data=2
    - family_doctor_followup=3（医生随访，可覆盖/修正之前的推断）
    取"当前有效值"时全局权威优先：authority 最高者生效，相同时取最新 as_of。
    """

    domain: LifestyleDomain
    as_of: datetime
    fields: dict[str, Any] = Field(default_factory=dict,
                                   description="自由键值（不强制 schema），惯例含 summary 一句话")
    source: Literal["inferred_chat", "family_doctor_followup", "device_data", "user_self_report"]
    authority_level: int = Field(ge=1, le=3, description="权威度：1 推断 / 2 自述·设备 / 3 医生随访")
    source_event_ids: list[str] = Field(default_factory=list, description="支撑该快照的 episodic entry id / 事件 id")
    confidence: float = Field(default=0.7, ge=0.0, le=1.0)


class LifestyleProfile(BaseModel):
    """生活画像：与 CGA 同构（扁平快照序列 append），但更新机制不同——
    高频弱信号周期聚合（inferred_chat）+ 低频强信号立即覆盖（family_doctor_followup）。"""

    patient_id: str
    domains: list[LifestyleDomainSnapshot] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.now)

    def add_snapshot(self, snapshot: LifestyleDomainSnapshot) -> None:
        self.domains.append(snapshot)
        self.updated_at = datetime.now()

    def effective_value(self, domain: str) -> Optional[LifestyleDomainSnapshot]:
        """该域的当前有效值：全局权威优先（authority 最高；相同时 as_of 最新）。
        取值规则在代码层做掉，不交给 LLM 自行判断信任哪条（§8 Guardrail）。"""
        snaps = [s for s in self.domains if s.domain == domain]
        if not snaps:
            return None
        return max(snaps, key=lambda s: (s.authority_level, s.as_of))

    def all_effective_values(self) -> dict[str, LifestyleDomainSnapshot]:
        return {d: self.effective_value(d) for d in ("diet", "activity", "sleep",
                                                     "adherence", "motivation", "interaction_pref")}


# ==================== 管理方案版本（草稿 → 确认 → 淘汰） ====================

PlanStatus = Literal["draft", "confirmed", "superseded"]


class EvidenceReference(BaseModel):
    """计划使用的结构化循证引用，支持前端证据卡片与审计。"""

    citation_id: str
    source: str
    title: str = ""
    evidence_type: str = "other"
    evidence_level: str = ""
    evidence_grade: str = "ungraded"
    evidence_quality: float = 0.5
    publication_year: str = ""
    population: str = ""
    applicability: str = ""
    excerpt: str = ""
    score: float = 0.0


class PlanVersion(BaseModel):
    """方案轮次内的一个版本。draft 是未生效草稿；confirmed 是「当前生效计划」（唯一可被
    harness 注入 prompt 的状态）；superseded 是被新确认版本替代的旧方案。"""

    plan_id: str                    # 轮次 id，如 "pln-20260810-001"；一次随访触发 = 一个新 plan_id
    version: int                    # 该 plan_id 内版本号，从 1 递增
    status: PlanStatus = "draft"
    title: str
    content: str                    # 方案正文（「立即：/短期：/记录：」分层，对齐 procedural 模板）
    trigger_event_id: str           # 触发随访的 raw event id
    feedback: str = ""              # 生成本版时采纳的医生意见原文；首版为空，revise 重生成时写入
    generated_at: datetime
    confirmed_at: Optional[datetime] = None
    superseded_at: Optional[datetime] = None
    superseded_by: Optional[str] = None   # "pln-xxx-v2" 格式
    source_refs: list[str] = Field(default_factory=list,
                                   description="生成依据（模板/指南 chunk 来源），便于追溯")
    evidence_refs: list[EvidenceReference] = Field(
        default_factory=list, description="结构化循证引用；旧方案缺失时自动为空")


class PlanVersionSet(BaseModel):
    """plan_versions.json 根模型 —— 镜像 PatientCGAProfile 的整文件覆盖写模式。"""

    patient_id: str
    versions: list[PlanVersion] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=datetime.now)

    # ---------- helpers（★ 硬 Guardrail 的查询语义，唯一实现点；store 层委托这里） ----------
    def latest_draft(self) -> Optional[PlanVersion]:
        """最新一版未确认草稿（max generated_at）；无则 None。"""
        drafts = [v for v in self.versions if v.status == "draft"]
        if not drafts:
            return None
        return max(drafts, key=lambda v: v.generated_at)

    def current_confirmed(self) -> Optional[PlanVersion]:
        """★ 当前生效计划 —— 唯一硬卡出口：只 filter status=='confirmed'，
        按 confirmed_at 取最新。draft/superseded 在此数据层就流不出去。
        防御：手改文件出现多个 confirmed → 取最新并警告。"""
        conf = [v for v in self.versions if v.status == "confirmed"]
        if not conf:
            return None
        if len(conf) > 1:
            print(f"[plan] ⚠️ 检测到 {len(conf)} 个 confirmed 版本，按 confirmed_at 取最新")
        return max(conf, key=lambda v: v.confirmed_at or v.generated_at)
