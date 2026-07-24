from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from uuid import uuid4
from pydantic import BaseModel, Field


class Role(str, Enum):
    MAFIA = "mafia"
    CITIZEN = "citizen"
    POLICE = "police"
    DOCTOR = "doctor"


class Phase(str, Enum):
    LOBBY = "lobby"
    ROLE_ASSIGNMENT = "role_assignment"
    NIGHT = "night"
    MORNING = "morning"
    DISCUSSION = "discussion"
    REBUTTAL = "rebuttal"
    NOMINATION_VOTE = "nomination_vote"
    CANDIDATE_DEFENSE = "candidate_defense"
    EXECUTION_VOTE = "execution_vote"
    # 아래 두 값은 저장된 이전 게임을 복구하기 위한 호환 단계다.
    FINAL_STATEMENT = "final_statement"
    VOTE = "vote"
    EXECUTION = "execution"
    WIN_CHECK = "win_check"
    FINISHED = "finished"


class Personality(BaseModel):
    aggressiveness: float = Field(ge=0, le=1)
    talkativeness: float = Field(ge=0, le=1)
    risk_aversion: float = Field(ge=0, le=1)
    conformity: float = Field(ge=0, le=1)
    analytical: float = Field(ge=0, le=1)
    deceptiveness: float = Field(default=0.5, ge=0, le=1)
    persuasiveness: float = Field(default=0.5, ge=0, le=1)
    memory_reliability: float = Field(default=0.75, ge=0, le=1)
    emotionality: float = Field(default=0.5, ge=0, le=1)


class StrategyProfile(BaseModel):
    key: str
    description: str
    focus: list[str] = Field(default_factory=list)
    early_aggression: float = Field(default=0.5, ge=0, le=1)
    ally_protection: float = Field(default=0.5, ge=0, le=1)
    sacrifice_willingness: float = Field(default=0.2, ge=0, le=1)


class CognitiveBias(BaseModel):
    """화면에는 노출하지 않는 참가자별 판단 습관."""

    anchoring: float = Field(default=0.5, ge=0, le=1)
    contrarianism: float = Field(default=0.5, ge=0, le=1)
    retaliation: float = Field(default=0.35, ge=0, le=1)
    authority_trust: float = Field(default=0.5, ge=0, le=1)
    talkative_suspicion: float = Field(default=0.3, ge=0, le=1)
    silence_suspicion: float = Field(default=0.3, ge=0, le=1)
    stubbornness: float = Field(default=0.5, ge=0, le=1)
    post_mistake_caution: float = Field(default=0.5, ge=0, le=1)


class RelationshipEvent(BaseModel):
    counterpart_id: str
    kind: str
    source_event_id: str
    round: int = Field(ge=1)
    summary: str


class NarrativeLedger(BaseModel):
    primary_suspect: str | None = None
    primary_reason: str = ""
    primary_set_event_index: int = Field(default=-1, ge=-1)
    secondary_suspect: str | None = None
    secondary_reason: str = ""
    intended_vote: str | None = None
    role_hypotheses: dict[str, str] = Field(default_factory=dict)
    what_changed_today: str = ""
    origin_event_ids: list[str] = Field(default_factory=list)
    public_stances: dict[str, str] = Field(default_factory=dict)
    unresolved_goal: str = ""
    admitted_mistakes: list[str] = Field(default_factory=list)
    cover_role: str | None = None
    cover_results: dict[str, str] = Field(default_factory=dict)
    last_updated_round: int = Field(default=1, ge=1)


class BeliefEntry(BaseModel):
    player_id: str
    mafia_probability: float = Field(default=0.5, ge=0, le=1)
    confidence: float = Field(default=0.0, ge=0, le=1)
    supporting_event_ids: list[str] = Field(default_factory=list)
    contradicting_event_ids: list[str] = Field(default_factory=list)
    reason: str = "아직 판단 근거가 없음"
    updated_round: int = Field(default=1, ge=1)


class BeliefUpdate(BaseModel):
    player_id: str
    mafia_probability: float = Field(ge=0, le=1)
    confidence: float = Field(ge=0, le=1)
    evidence_event_ids: list[str] = Field(default_factory=list)
    reason: str


class EvidenceClaim(BaseModel):
    subject: str
    claim_type: str
    summary: str
    evidence_event_ids: list[str] = Field(default_factory=list)


class AgentAssessment(BaseModel):
    situation_summary: str = ""
    speech_act: Literal[
        "observe", "accuse", "question", "answer", "defend", "support",
        "challenge", "withdraw", "commit_vote", "reveal_role", "redirect",
        "provoke", "agree", "admit_error", "demand_role_claim",
    ] = "observe"
    target: str | None = None
    stance: str = ""
    confidence: float = Field(default=0.3, ge=0, le=1)
    claims: list[EvidenceClaim] = Field(default_factory=list)
    belief_updates: list[BeliefUpdate] = Field(default_factory=list)
    should_speak: bool = True
    role_action: str | None = None


class Player(BaseModel):
    id: str
    name: str
    role: Role
    is_human: bool = False
    personality: Personality
    strategy: StrategyProfile
    alive: bool = True
    suspicion: dict[str, float] = Field(default_factory=dict)
    trust: dict[str, float] = Field(default_factory=dict)
    private_notes: list[str] = Field(default_factory=list)
    private_memories: list[str] = Field(default_factory=list)
    memory_event_cursor: int = Field(default=0, ge=0)
    decision_history: list[str] = Field(default_factory=list)
    last_dialogue_intent: str = ""
    dialogue_target: str | None = None
    last_spoke_event_index: int = Field(default=-1, ge=-1)
    evasion_count: int = Field(default=0, ge=0)
    silence_count: int = Field(default=0, ge=0)
    public_claims: list[str] = Field(default_factory=list)
    relationship_state: dict[str, str] = Field(default_factory=dict)
    relationship_events: list[RelationshipEvent] = Field(default_factory=list)
    cognitive_bias: CognitiveBias = Field(default_factory=CognitiveBias)
    narrative: NarrativeLedger = Field(default_factory=NarrativeLedger)
    recent_speech_acts: list[str] = Field(default_factory=list)
    current_plan: str = ""
    role_claim: str | None = None
    investigation_results: dict[str, str] = Field(default_factory=dict)
    shared_investigation_results: list[str] = Field(default_factory=list)
    belief_state: dict[str, BeliefEntry] = Field(default_factory=dict)
    round_summaries: list[str] = Field(default_factory=list)
    last_assessment: AgentAssessment | None = None


class PublicEvent(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    round: int
    phase: Phase
    kind: str
    actor: str | None = None
    target: str | None = None
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationHook(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex)
    round: int
    kind: str
    target: str | None = None
    asker: str | None = None
    subject: str | None = None
    text: str
    source_event_id: str | None = None
    resolved: bool = False
    resolution: str | None = None
    evasions: int = Field(default=0, ge=0)
    priority: float = Field(default=1.0, ge=0)


class RoleClaimRecord(BaseModel):
    actor: str
    role: str
    round: int
    source_event_id: str
    claimed_results: dict[str, str] = Field(default_factory=dict)


class GameState(BaseModel):
    id: str
    mode: str = "simulation"
    human_player_id: str | None = None
    human_token_hash: str | None = None
    waiting_for_action: str | None = None
    action_deadline: str | None = None
    speaker_order: list[str] = Field(default_factory=list)
    speaker_cursor: int = 0
    automation_task: str | None = None
    accepted_target: str | None = None
    accepted_vote_reason: str | None = None
    reply_queue: dict[str, str] = Field(default_factory=dict)
    conversation_hooks: list[ConversationHook] = Field(default_factory=list)
    declared_vote_intentions: dict[str, str] = Field(default_factory=dict)
    role_claim_records: list[RoleClaimRecord] = Field(default_factory=list)
    mafia_team_plan: dict[str, Any] = Field(default_factory=dict)
    dialogue_reaction_count: int = Field(default=0, ge=0)
    discussion_topic_counts: dict[str, int] = Field(default_factory=dict)
    pending_vote_reveal: list[dict[str, str]] = Field(default_factory=list)
    vote_reveal_cursor: int = 0
    vote_reveal_started_at: str | None = None
    pending_elimination: str | None = None
    nomination_candidates: list[str] = Field(default_factory=list)
    nomination_attempt: int = Field(default=0, ge=0, le=1)
    nomination_votes: dict[str, str] = Field(default_factory=dict)
    nomination_tally: dict[str, int] = Field(default_factory=dict)
    execution_votes: dict[str, bool] = Field(default_factory=dict)
    execution_tally: dict[str, int] = Field(default_factory=dict)
    vote_grace_deadline: str | None = None
    vote_grace_max_deadline: str | None = None
    human_drafting: bool = False
    revision: int = 0
    human_safety_bonus: float = Field(default=0.0, ge=0, le=0.35)
    human_history_recorded: bool = False
    round: int = 1
    phase: Phase = Phase.NIGHT
    players: list[Player]
    events: list[PublicEvent] = Field(default_factory=list)
    winner: str | None = None
    night_target: str | None = None
    pending_investigation: tuple[str, str] | None = None
    night_protected: str | None = None
    pending_protection: tuple[str, str] | None = None
    last_votes: dict[str, str] = Field(default_factory=dict)
    llm_calls: list[dict[str, Any]] = Field(default_factory=list)
    conversation_state: dict[str, Any] = Field(default_factory=dict)
    day_ledgers: list[dict[str, Any]] = Field(default_factory=list)
    prompt_version: str = "v8-role-claim-stability"
    seed: int = 42


class AgentSpeech(BaseModel):
    public_statement: str
    target: str | None = None
    evidence_event_ids: list[str] = Field(default_factory=list)
    evidence_by_player: dict[str, list[str]] = Field(default_factory=dict)
    suspicion_updates: dict[str, float] = Field(default_factory=dict)
    trust_updates: dict[str, float] = Field(default_factory=dict)
    questions: list[dict[str, str]] = Field(default_factory=list)
    response_to: str | None = None
    public_role_claim: str | None = None
    private_note: str = ""
    assessment: AgentAssessment | None = None
    validation_retry_count: int = Field(default=0, ge=0)
    safe_fallback_used: bool = False
    prompt_version: str = "v8-role-claim-stability"


class AgentVote(BaseModel):
    target: str
    public_reason: str
    evidence_event_ids: list[str] = Field(default_factory=list)
    evidence_by_player: dict[str, list[str]] = Field(default_factory=dict)
    confidence: float = Field(default=0.5, ge=0, le=1)
    suspicion_updates: dict[str, float] = Field(default_factory=dict)
    private_note: str = ""
    validation_retry_count: int = Field(default=0, ge=0)
    safe_fallback_used: bool = False
    prompt_version: str = "v8-role-claim-stability"


class AgentExecutionVote(BaseModel):
    approve: bool
    confidence: float = Field(default=0.5, ge=0, le=1)
    private_note: str = ""
