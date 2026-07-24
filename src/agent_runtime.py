from __future__ import annotations

from dataclasses import dataclass

from src.dialogue import dialogue_director
from src.models import (
    AgentAssessment, AgentSpeech, AgentVote, GameState, Personality, Player, RelationshipEvent,
    Role, StrategyProfile,
)
from src.provider import AgentProvider


NEUTRAL_PERSONALITY = Personality(
    aggressiveness=0.5,
    talkativeness=0.5,
    risk_aversion=0.5,
    conformity=0.5,
    analytical=0.5,
)
HIDDEN_STRATEGY = StrategyProfile(
    key="unknown",
    description="다른 참가자에게 공개되지 않은 전략",
)


@dataclass
class AgentRuntime:
    """한 AI 플레이어의 관점, 기억과 판단 이력을 격리하는 실행 단위."""

    player_id: str
    provider: AgentProvider

    def _actor(self, state: GameState) -> Player:
        actor = next((player for player in state.players if player.id == self.player_id), None)
        if actor is None or actor.is_human:
            raise KeyError("실행 가능한 AI Agent를 찾을 수 없습니다.")
        return actor

    def observe(self, state: GameState) -> None:
        """새 공개 사건을 Agent 자신의 장기 기억에만 추가한다."""
        actor = self._actor(state)
        start = min(actor.memory_event_cursor, len(state.events))
        for event in state.events[start:]:
            if event.kind in {"llm_call", "agent_fallback", "agent_error"}:
                continue
            speaker = next((p.name for p in state.players if p.id == event.actor), "진행자")
            target = next((p.name for p in state.players if p.id == event.target), None)
            memory = (
                f"{event.round}일차 {event.phase.value} [event_id={event.id}]: "
                f"{speaker} - {event.text}"
            )
            actor.private_memories.append(memory)
            if event.actor and event.actor != actor.id and event.target == actor.id:
                speech_act = event.metadata.get("speech_act")
                relation_kind = (
                    "voted_against_me" if event.kind == "vote"
                    else "supported_me" if speech_act in {"support", "agree"}
                    else "challenged_me"
                )
                actor.relationship_state[event.actor] = {
                    "voted_against_me": "나에게 투표함",
                    "supported_me": "공개적으로 나를 편들거나 몰이를 제지함",
                    "challenged_me": "나를 지목하거나 추궁함",
                }[relation_kind]
                if not any(
                    item.source_event_id == event.id
                    for item in actor.relationship_events
                ):
                    actor.relationship_events.append(RelationshipEvent(
                        counterpart_id=event.actor,
                        kind=relation_kind,
                        source_event_id=event.id,
                        round=event.round,
                        summary=event.text,
                    ))
            if event.kind == "elimination" and event.target:
                revealed = event.metadata.get("revealed_role")
                voted_wrong = any(
                    vote.kind == "vote"
                    and vote.round == event.round
                    and vote.actor == actor.id
                    and vote.target == event.target
                    for vote in state.events[:state.events.index(event)]
                )
                if revealed == Role.CITIZEN.value and voted_wrong:
                    mistake = f"{event.round}일차 시민 처형에 표를 보탬: {event.text}"
                    if mistake not in actor.narrative.admitted_mistakes:
                        actor.narrative.admitted_mistakes.append(mistake)
        actor.memory_event_cursor = len(state.events)
        actor.private_memories = actor.private_memories[-40:]
        actor.relationship_events = actor.relationship_events[-24:]
        actor.narrative.admitted_mistakes = actor.narrative.admitted_mistakes[-6:]
        completed_rounds = sorted({
            event.round for event in state.events
            if event.round < state.round
        })
        summarized = {
            int(summary.split("일차", 1)[0])
            for summary in actor.round_summaries
            if summary.split("일차", 1)[0].isdigit()
        }
        for round_number in completed_rounds:
            if round_number in summarized:
                continue
            important = [
                event.text for event in state.events
                if event.round == round_number
                and event.kind in {
                    "night_kill", "doctor_save", "elimination", "vote",
                    "speech", "rebuttal", "final_statement",
                }
                and (
                    event.kind not in {"speech", "rebuttal", "final_statement"}
                    or event.metadata.get("grounding_version") == 1
                    or event.actor == state.human_player_id
                )
            ]
            if important:
                actor.round_summaries.append(
                    f"{round_number}일차 요약: " + " / ".join(important[-8:])
                )
        actor.round_summaries = actor.round_summaries[-4:]

    def perspective(self, state: GameState) -> tuple[GameState, Player]:
        """해당 Agent에게 허용된 정보만 남긴 깊은 복사본을 만든다."""
        self.observe(state)
        source_actor = self._actor(state)
        view = state.model_copy(deep=True)
        view.human_token_hash = None
        view.llm_calls = []
        view.accepted_target = None
        view.accepted_vote_reason = None
        view.pending_vote_reveal = []
        view.pending_elimination = None
        view.nomination_votes = {}
        view.execution_votes = {}
        view.night_target = None
        view.night_protected = None
        view.pending_investigation = None
        view.pending_protection = None
        if source_actor.role != Role.MAFIA:
            view.mafia_team_plan = {}

        for player in view.players:
            if player.id == self.player_id:
                continue
            teammate = source_actor.role == Role.MAFIA and player.role == Role.MAFIA
            player.role = Role.MAFIA if teammate else Role.CITIZEN
            player.personality = NEUTRAL_PERSONALITY.model_copy(deep=True)
            player.strategy = HIDDEN_STRATEGY.model_copy(deep=True)
            player.suspicion = {}
            player.trust = {}
            player.private_notes = []
            player.private_memories = []
            player.relationship_state = {}
            player.relationship_events = []
            player.cognitive_bias = player.cognitive_bias.model_copy(
                update={
                    "anchoring": 0.5,
                    "contrarianism": 0.5,
                    "retaliation": 0.35,
                    "authority_trust": 0.5,
                    "talkative_suspicion": 0.3,
                    "silence_suspicion": 0.3,
                    "stubbornness": 0.5,
                    "post_mistake_caution": 0.5,
                }
            )
            player.narrative = player.narrative.model_copy(
                update={
                    "primary_suspect": None,
                    "primary_set_event_index": -1,
                    "origin_event_ids": [],
                    "public_stances": {},
                    "unresolved_goal": "",
                    "admitted_mistakes": [],
                    "cover_role": None,
                    "cover_results": {},
                }
            )
            player.recent_speech_acts = []
            player.current_plan = ""
            player.investigation_results = {}
            player.shared_investigation_results = []
            player.decision_history = []
            player.memory_event_cursor = 0
            player.last_dialogue_intent = ""
            player.dialogue_target = None
            player.last_spoke_event_index = -1
            player.evasion_count = 0
            player.silence_count = 0
            player.belief_state = {}
            player.round_summaries = []
            player.last_assessment = None

        actor = next(player for player in view.players if player.id == self.player_id)
        return view, actor

    def _remember(self, state: GameState, action: str, detail: str) -> None:
        actor = self._actor(state)
        actor.current_plan = f"{action}: {detail}"
        actor.decision_history.append(f"{state.round}일차 {actor.current_plan}")
        actor.decision_history = actor.decision_history[-24:]

    @staticmethod
    def _target_name(state: GameState, target_id: str) -> str:
        return next((player.name for player in state.players if player.id == target_id), target_id)

    def prepare_dialogue(self, state: GameState, phase_kind: str) -> dict[str, str | bool | None]:
        actor = self._actor(state)
        plan = dialogue_director.plan_for(state, actor, phase_kind)
        actor.last_dialogue_intent = str(plan["intent"])
        actor.dialogue_target = str(plan["target"]) if plan["target"] else None
        actor.current_plan = str(plan["instruction"])
        if plan["silence"]:
            actor.silence_count += 1
        else:
            actor.silence_count = 0
        return plan

    async def speak(
        self,
        state: GameState,
        rebuttal: bool = False,
        prepare: bool = True,
    ) -> AgentSpeech:
        if prepare:
            self.prepare_dialogue(state, "rebuttal" if rebuttal else state.phase.value)
        view, actor = self.perspective(state)
        result = await self.provider.speak(view, actor, rebuttal=rebuttal)
        if result.assessment is None:
            act_map = {
                "opening": "observe", "day_bridge": "observe",
                "shift_topic": "redirect", "evade": "defend",
                "respond": "defend", "explain_change": "admit_error",
                "explain_vote": "answer", "explain_claim": "answer",
                "challenge_claim": "challenge", "counter_bandwagon": "challenge",
                "bluff": "reveal_role", "redirect": "redirect",
                "commit_vote": "commit_vote", "question": "question",
                "commit_vote_change": "commit_vote",
                "form_suspect": "accuse", "commit_execution": "commit_vote",
                "compare_candidates": "accuse",
                "assess_role_claim": (
                    "support" if actor.cognitive_bias.authority_trust >= 0.55 else "challenge"
                ),
                "role_claim_skeptic": "challenge",
                "role_claim_conditional": "support",
                "support": "support", "provoke": "provoke", "accuse": "accuse",
                "defend": "defend", "admit_error": "admit_error",
                "deny_investigation": "defend",
                "question_police": "challenge",
                "weigh_police": "challenge",
                "claim_role": "reveal_role",
                "clarify_role_inference": "question",
                "respond_pressure": "defend",
            }
            valid_target = (
                actor.dialogue_target
                if any(
                    player.id == actor.dialogue_target and player.alive
                    for player in view.players
                )
                else None
            )
            result.assessment = AgentAssessment(
                speech_act=act_map.get(actor.last_dialogue_intent, "observe"),
                target=valid_target,
                stance=result.public_statement,
                confidence=0.25,
            )
        if result.assessment:
            source = self._actor(state)
            source.recent_speech_acts.append(result.assessment.speech_act)
            source.recent_speech_acts = source.recent_speech_acts[-8:]
            source.narrative.last_updated_round = state.round
            if (
                result.assessment.target
                and result.assessment.speech_act in {"accuse", "challenge", "commit_vote"}
                and actor.last_dialogue_intent not in {
                    "assess_role_claim", "role_claim_skeptic", "role_claim_conditional",
                    "question_police", "weigh_police", "challenge_claim",
                }
            ):
                previous_primary = source.narrative.primary_suspect
                if previous_primary and previous_primary != result.assessment.target:
                    source.narrative.secondary_suspect = previous_primary
                    source.narrative.secondary_reason = source.narrative.primary_reason
                source.narrative.primary_suspect = result.assessment.target
                source.narrative.primary_reason = (
                    result.assessment.stance or result.public_statement
                )[:180]
                source.narrative.primary_set_event_index = len(state.events)
                source.narrative.origin_event_ids = [
                    event_id
                    for claim in result.assessment.claims
                    for event_id in claim.evidence_event_ids
                ][-6:]
                if result.assessment.speech_act == "commit_vote":
                    source.narrative.intended_vote = result.assessment.target
            if result.assessment.target:
                source.narrative.public_stances[result.assessment.target] = (
                    result.assessment.stance or result.public_statement
                )
            if actor.last_dialogue_intent in {
                "assess_role_claim", "role_claim_skeptic", "role_claim_conditional",
                "question_police", "weigh_police",
            } and result.assessment.target:
                claim = next(
                    (
                        item for item in reversed(state.role_claim_records)
                        if item.actor == result.assessment.target
                    ),
                    None,
                )
                if claim:
                    verdict = (
                        "주장을 일부 신뢰"
                        if result.assessment.speech_act in {"support", "agree"}
                        else "사칭 가능성을 의심"
                    )
                    source.narrative.role_hypotheses[result.assessment.target] = (
                        f"{claim.role} {verdict}"
                    )
            if result.assessment.role_action:
                source.narrative.unresolved_goal = result.assessment.role_action
        self._remember(state, "반론" if rebuttal else "발언", result.public_statement)
        return result

    async def vote(self, state: GameState) -> AgentVote:
        view, actor = self.perspective(state)
        result = await self.provider.vote(view, actor)
        self._actor(state).narrative.intended_vote = result.target
        self._remember(
            state,
            "투표",
            f"{self._target_name(state, result.target)} - {result.public_reason}",
        )
        return result

    async def decide_execution(self, state: GameState, candidate_id: str):
        view, actor = self.perspective(state)
        result = await self.provider.decide_execution(view, actor, candidate_id)
        self._remember(
            state,
            "처형 찬반",
            f"{self._target_name(state, candidate_id)} - {'찬성' if result.approve else '반대'}",
        )
        return result

    async def choose_night_target(self, state: GameState) -> str:
        view, actor = self.perspective(state)
        target = await self.provider.choose_night_target(view, actor)
        self._remember(state, "밤 공격", self._target_name(state, target))
        return target

    async def choose_investigation_target(self, state: GameState) -> str:
        view, actor = self.perspective(state)
        target = await self.provider.choose_investigation_target(view, actor)
        self._remember(state, "경찰 조사", self._target_name(state, target))
        return target

    async def choose_protection_target(self, state: GameState) -> str:
        view, actor = self.perspective(state)
        target = await self.provider.choose_protection_target(view, actor)
        self._remember(state, "의사 보호", self._target_name(state, target))
        return target
