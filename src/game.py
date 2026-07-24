from __future__ import annotations

import asyncio
import json
import random
import uuid
from collections import Counter
from pathlib import Path
from typing import Callable

from src.agent_runtime import AgentRuntime
from src.dialogue import dialogue_director
from src.models import (
    BeliefEntry, BeliefUpdate, CognitiveBias, GameState, Personality, Phase, Player,
    PublicEvent, Role, StrategyProfile,
)
from src.provider import AgentProvider
from src.agents import sanitize_public_text
from src.config import settings


NAMES = ["김민수", "이서연", "박준호", "최유진", "정도윤", "한지우", "오현석", "윤하린"]

PERSONALITIES = [
    Personality(aggressiveness=0.82, talkativeness=0.90, risk_aversion=0.22, conformity=0.25, analytical=0.66),
    Personality(aggressiveness=0.30, talkativeness=0.62, risk_aversion=0.78, conformity=0.58, analytical=0.84),
    Personality(aggressiveness=0.55, talkativeness=0.47, risk_aversion=0.51, conformity=0.72, analytical=0.44),
    Personality(aggressiveness=0.68, talkativeness=0.76, risk_aversion=0.41, conformity=0.32, analytical=0.78),
    Personality(aggressiveness=0.24, talkativeness=0.35, risk_aversion=0.86, conformity=0.80, analytical=0.52),
    Personality(aggressiveness=0.73, talkativeness=0.82, risk_aversion=0.36, conformity=0.43, analytical=0.60),
    Personality(aggressiveness=0.41, talkativeness=0.71, risk_aversion=0.67, conformity=0.46, analytical=0.88, persuasiveness=0.72),
    Personality(aggressiveness=0.64, talkativeness=0.56, risk_aversion=0.48, conformity=0.35, analytical=0.73, deceptiveness=0.70),
]

STRATEGIES = [
    StrategyProfile(key="consistency", description="발언과 투표가 바뀌는 사람을 추적한다.", focus=["vote_change", "claim_conflict"]),
    StrategyProfile(key="cautious_reveal", description="확실한 근거 전에는 역할을 공개하지 않는다.", focus=["role_claim"], early_aggression=0.2),
    StrategyProfile(key="independent", description="다수 의견을 참고하되 모순이 보이면 반대한다.", focus=["majority", "contradiction"]),
    StrategyProfile(key="interrogator", description="질문과 반론으로 일관성을 시험한다.", focus=["questions", "rebuttal"], early_aggression=0.8),
    StrategyProfile(key="late_game", description="초반 생존 후 누적 기록을 활용한다.", focus=["survival", "history"], early_aggression=0.15),
    StrategyProfile(key="relationship", description="신뢰 관계를 만들고 영향력 있는 판단을 검증한다.", focus=["trust", "influence"]),
    StrategyProfile(key="evidence", description="공개 기록과 역할 주장의 충돌을 우선 검증한다.", focus=["evidence", "role_claim"], early_aggression=0.4),
    StrategyProfile(key="adaptive", description="생존 인원과 투표 흐름에 따라 공격 대상을 바꾼다.", focus=["vote_flow", "survival"], sacrifice_willingness=0.55),
]
ROLE_LABELS_KO = {
    Role.MAFIA: "마피아", Role.CITIZEN: "시민",
    Role.POLICE: "경찰", Role.DOCTOR: "의사",
}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def player_name(state: GameState, player_id: str | None) -> str:
    player = next((p for p in state.players if p.id == player_id), None)
    return player.name if player else (player_id or "없음")


def format_vote_tally(state: GameState, tally: dict[str, int]) -> str:
    ordered = sorted(tally.items(), key=lambda item: (-item[1], player_name(state, item[0])))
    return " · ".join(
        f"{player_name(state, player_id)} {amount}표"
        for player_id, amount in ordered
    )


class GameEngine:
    def __init__(
        self,
        data_dir: str = "data",
        provider_factory: Callable[[], AgentProvider] | None = None,
    ) -> None:
        self.games: dict[str, GameState] = {}
        self.providers: dict[str, AgentProvider] = {}
        self.agent_runtimes: dict[str, dict[str, AgentRuntime]] = {}
        self.locks: dict[str, asyncio.Lock] = {}
        self.provider_factory = provider_factory
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(exist_ok=True)

    def create_game(
        self,
        seed: int = 42,
        human_name: str | None = None,
        human_token_hash: str | None = None,
    ) -> GameState:
        rng = random.Random(seed)
        roles = [
            Role.MAFIA,
            Role.MAFIA,
            Role.POLICE,
            Role.DOCTOR,
            Role.CITIZEN,
            Role.CITIZEN,
            Role.CITIZEN,
            Role.CITIZEN,
        ]
        rng.shuffle(roles)

        if human_name:
            ai_names = [name for name in NAMES if name != human_name][:7]
            participants = [(name, False) for name in ai_names] + [(human_name, True)]
        else:
            participants = [(name, False) for name in NAMES]
        rng.shuffle(participants)
        players: list[Player] = []
        human_player_id: str | None = None

        for idx, ((name, is_human), role) in enumerate(zip(participants, roles)):
            player_id = f"p{idx + 1}"
            if is_human:
                human_player_id = player_id
            other_ids = [f"p{j + 1}" for j in range(len(roles)) if j != idx]
            suspicion = {pid: 0.5 for pid in other_ids}
            trust = {pid: 0.5 for pid in other_ids}
            belief_state = {
                pid: BeliefEntry(player_id=pid)
                for pid in other_ids
            }
            personality = PERSONALITIES[idx]
            cognitive_bias = CognitiveBias(
                anchoring=clamp(0.25 + personality.risk_aversion * 0.55),
                contrarianism=clamp(0.15 + (1.0 - personality.conformity) * 0.70),
                retaliation=clamp(0.15 + personality.emotionality * 0.55),
                authority_trust=clamp(0.25 + personality.conformity * 0.50),
                talkative_suspicion=clamp(0.15 + personality.analytical * 0.35),
                silence_suspicion=clamp(0.15 + personality.aggressiveness * 0.40),
                stubbornness=clamp(
                    0.20 + personality.aggressiveness * 0.35
                    + (1.0 - personality.analytical) * 0.25
                ),
                post_mistake_caution=clamp(0.25 + personality.risk_aversion * 0.55),
            )
            players.append(
                Player(
                    id=player_id,
                    name=name,
                    role=role,
                    is_human=is_human,
                    personality=personality,
                    strategy=STRATEGIES[idx],
                    suspicion=suspicion,
                    trust=trust,
                    belief_state=belief_state,
                    cognitive_bias=cognitive_bias,
                )
            )

        game = GameState(
            id=str(uuid.uuid4()),
            players=players,
            seed=seed,
            mode="human" if human_name else "simulation",
            human_player_id=human_player_id,
            human_token_hash=human_token_hash,
            phase=Phase.ROLE_ASSIGNMENT if human_name else Phase.NIGHT,
            waiting_for_action="role_ack" if human_name else None,
            prompt_version=settings.prompt_version,
        )
        game.events.append(
            PublicEvent(
                round=1,
                phase=game.phase,
                kind="game_start",
                text=(
                    "8명의 참가자가 모두 모였습니다. 역할 배정이 완료되었습니다."
                    if human_name
                    else "게임이 시작되었습니다. 모두 눈을 감고 첫 번째 밤을 맞이합니다."
                ),
            )
        )
        self.games[game.id] = game
        if self.provider_factory is None:
            raise RuntimeError("AgentProvider factory가 설정되지 않았습니다.")
        self.providers[game.id] = self.provider_factory()
        self._create_agent_runtimes(game)
        self.locks[game.id] = asyncio.Lock()
        self._persist(game)
        return game

    def get(self, game_id: str) -> GameState:
        if game_id not in self.games:
            raise KeyError("게임을 찾을 수 없습니다.")
        return self.games[game_id]

    def restore(self, game: GameState) -> GameState:
        """외부 저장소에서 읽은 진행 중 게임을 실행 가능한 상태로 복구한다."""
        self.games[game.id] = game
        if self.provider_factory is None:
            raise RuntimeError("AgentProvider factory가 설정되지 않았습니다.")
        self.providers[game.id] = self.provider_factory()
        self._create_agent_runtimes(game)
        self.locks[game.id] = asyncio.Lock()
        return game

    def _provider(self, game_id: str) -> AgentProvider:
        return self.providers[game_id]

    def _create_agent_runtimes(self, game: GameState) -> None:
        provider = self.providers[game.id]
        self.agent_runtimes[game.id] = {
            player.id: AgentRuntime(player.id, provider)
            for player in game.players
            if not player.is_human
        }

    def agent(self, game_id: str, player_id: str) -> AgentRuntime:
        try:
            return self.agent_runtimes[game_id][player_id]
        except KeyError as exc:
            raise KeyError("AI Agent Runtime을 찾을 수 없습니다.") from exc

    def _event(
        self,
        game: GameState,
        kind: str,
        text: str,
        actor: str | None = None,
        target: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        game.events.append(
            PublicEvent(
                round=game.round,
                phase=game.phase,
                kind=kind,
                actor=actor,
                target=target,
                text=text,
                metadata=metadata or {},
            )
        )

    def _living(self, game: GameState, role: Role | None = None) -> list[Player]:
        players = [p for p in game.players if p.alive]
        if role:
            players = [p for p in players if p.role == role]
        return players

    def _check_winner(self, game: GameState) -> bool:
        mafia_count = len(self._living(game, Role.MAFIA))
        citizen_count = len(self._living(game)) - mafia_count

        if mafia_count == 0:
            game.winner = "citizen"
        elif mafia_count >= citizen_count:
            game.winner = "mafia"

        if game.winner:
            game.phase = Phase.FINISHED
            label = "시민 팀" if game.winner == "citizen" else "마피아 팀"
            self._event(game, "game_over", f"게임 종료. {label}이 승리했습니다.")
            self._persist(game)
            return True
        return False

    def _apply_updates(self, actor: Player, updates: dict[str, float]) -> None:
        for pid, delta in updates.items():
            if pid == actor.id:
                continue
            actor.suspicion[pid] = clamp(actor.suspicion.get(pid, 0.5) + delta)

    def _apply_trust_updates(self, actor: Player, updates: dict[str, float]) -> None:
        for pid, delta in updates.items():
            if pid != actor.id:
                actor.trust[pid] = clamp(actor.trust.get(pid, 0.5) + delta)

    def _apply_belief_updates(
        self,
        actor: Player,
        updates: list[BeliefUpdate],
        valid_event_ids: set[str],
        round_number: int,
    ) -> None:
        for update in updates:
            if update.player_id == actor.id or update.player_id not in actor.belief_state:
                continue
            evidence = [
                event_id for event_id in update.evidence_event_ids
                if event_id in valid_event_ids
            ][:6]
            if not evidence and update.confidence > 0.35:
                continue
            entry = actor.belief_state[update.player_id]
            seen_evidence = {
                *entry.supporting_event_ids,
                *entry.contradicting_event_ids,
            }
            new_evidence = [event_id for event_id in evidence if event_id not in seen_evidence]
            # Rephrasing the same public event must not repeatedly push a
            # belief in the same direction. A genuinely new event can.
            if evidence and not new_evidence:
                continue
            if evidence:
                evidence = new_evidence
            previous_probability = entry.mafia_probability
            incoming = update.mafia_probability
            if entry.confidence > 0:
                weight = max(
                    0.18,
                    update.confidence * (1.0 - actor.cognitive_bias.anchoring * 0.55),
                )
                reversal = (
                    entry.mafia_probability >= 0.65 and incoming <= 0.35
                ) or (
                    entry.mafia_probability <= 0.35 and incoming >= 0.65
                )
                if reversal:
                    weight *= 1.0 - actor.cognitive_bias.stubbornness * 0.45
                incoming = entry.mafia_probability * (1.0 - weight) + incoming * weight
            if any(
                relation.counterpart_id == update.player_id
                and relation.kind in {"challenged_me", "voted_against_me"}
                for relation in actor.relationship_events[-8:]
            ):
                incoming += actor.cognitive_bias.retaliation * 0.035
            entry.mafia_probability = clamp(incoming)
            confidence_cap = 0.35 if not evidence else 1.0
            if actor.narrative.admitted_mistakes:
                confidence_cap = min(
                    confidence_cap,
                    1.0 - actor.cognitive_bias.post_mistake_caution * 0.25,
                )
            entry.confidence = min(update.confidence, confidence_cap)
            if evidence:
                destination = (
                    entry.supporting_event_ids
                    if update.mafia_probability >= previous_probability
                    else entry.contradicting_event_ids
                )
                destination.extend(
                    event_id for event_id in evidence if event_id not in destination
                )
                del destination[:-6]
            entry.reason = update.reason[:160]
            entry.updated_round = round_number
            actor.suspicion[update.player_id] = entry.mafia_probability
            actor.trust[update.player_id] = 1.0 - entry.mafia_probability

    async def step(self, game_id: str) -> GameState:
        game = self.get(game_id)
        async with self.locks[game_id]:
            return await self._step_unlocked(game)

    async def _step_unlocked(self, game: GameState) -> GameState:
        if game.phase == Phase.FINISHED:
            return game

        if game.phase == Phase.NIGHT:
            await self._night(game)
        elif game.phase == Phase.MORNING:
            self._morning(game)
        elif game.phase == Phase.DISCUSSION:
            await self._discussion(game, rebuttal=False)
        elif game.phase == Phase.REBUTTAL:
            await self._discussion(game, rebuttal=True)
        elif game.phase == Phase.NOMINATION_VOTE:
            await self._nomination_vote(game)
        elif game.phase == Phase.CANDIDATE_DEFENSE:
            await self._candidate_defense(game)
        elif game.phase == Phase.EXECUTION_VOTE:
            await self._execution_vote(game)
        elif game.phase == Phase.FINAL_STATEMENT:
            await self._final_statement(game)
        elif game.phase == Phase.VOTE:
            await self._vote(game)
        elif game.phase == Phase.EXECUTION:
            self._execution(game)
        elif game.phase == Phase.WIN_CHECK:
            self._win_check(game)

        self._record_provider_calls(game)
        self._persist(game)
        return game

    def _record_provider_calls(self, game: GameState) -> None:
        for record in self._provider(game.id).drain_call_records():
            game.llm_calls.append(record)
            self._event(
                game,
                "agent_fallback" if record.get("fallback_used") else "llm_call",
                "Agent 호출에 fallback을 사용했습니다."
                if record.get("fallback_used")
                else "Agent 호출이 완료되었습니다.",
                metadata={
                    "request_type": record.get("request_type"),
                    "prompt_version": record.get("prompt_version", game.prompt_version),
                    "validation_retry_count": record.get("validation_retry_count", 0),
                    "safe_fallback_used": record.get("safe_fallback_used", False),
                },
            )

    async def run_until_finished(self, game_id: str, max_steps: int = 100) -> GameState:
        game = self.get(game_id)
        async with self.locks[game_id]:
            for _ in range(max_steps):
                if game.phase == Phase.FINISHED:
                    break
                await self._step_unlocked(game)
        return game

    async def _night(self, game: GameState) -> None:
        dialogue_director.update_mafia_plan(game)
        mafias = self._living(game, Role.MAFIA)
        police = next(iter(self._living(game, Role.POLICE)), None)
        doctor = next(iter(self._living(game, Role.DOCTOR)), None)

        mafia_choices = await asyncio.gather(
            *[self.agent(game.id, mafia.id).choose_night_target(game) for mafia in mafias]
        )
        target_counts = Counter(mafia_choices)
        target_id = target_counts.most_common(1)[0][0]
        game.night_target = target_id

        if police:
            investigation_target = await self.agent(game.id, police.id).choose_investigation_target(game)
            target_role = next(p.role for p in game.players if p.id == investigation_target)
            result = "mafia" if target_role == Role.MAFIA else "not_mafia"
            police.investigation_results[investigation_target] = result
            police.private_notes.append(
                f"{game.round}일차 밤: {player_name(game, investigation_target)} 조사 결과={result}"
            )
            game.pending_investigation = (police.id, investigation_target)

        if doctor:
            protection_target = await self.agent(game.id, doctor.id).choose_protection_target(game)
            valid_targets = {p.id for p in self._living(game)}
            if protection_target not in valid_targets:
                raise ValueError("잘못된 의사 보호 대상")
            game.night_protected = protection_target
            game.pending_protection = (doctor.id, protection_target)
            doctor.private_notes.append(
                f"{game.round}일차 밤: {player_name(game, protection_target)} 보호"
            )

        self._event(
            game,
            "night_complete",
            f"{game.round}일차 밤이 끝났습니다.",
        )
        game.phase = Phase.MORNING

    def _morning(self, game: GameState) -> None:
        if game.night_target:
            if game.night_target == game.night_protected:
                self._event(
                    game,
                    "doctor_save",
                    "아침이 밝았습니다. 밤사이 아무도 제거되지 않았습니다.",
                )
            else:
                victim = next(p for p in game.players if p.id == game.night_target)
                victim.alive = False
                dialogue_director.on_player_death(game, victim.id)
                self._event(
                    game,
                    "night_kill",
                    f"아침이 밝았습니다. {victim.name}이(가) 밤사이 제거되었습니다.",
                    target=victim.id,
                )
            game.night_target = None
        game.night_protected = None
        game.pending_protection = None

        if self._check_winner(game):
            return

        game.phase = Phase.DISCUSSION
        dialogue_director.begin_day(game)
        # 자동 시뮬레이션과 인간 참여 서비스가 같은 경찰 공개 규칙을 사용한다.
        dialogue_director.queue_police_disclosure(game)
        self._event(
            game,
            "discussion_start",
            f"{game.round}일차 낮 토론을 시작합니다.",
        )

    async def _discussion(self, game: GameState, rebuttal: bool) -> None:
        actors = self._living(game)
        dialogue_director.assign_conversation_moves(
            game,
            [actor.id for actor in actors],
            "rebuttal" if rebuttal else "speech",
        )
        speeches = await asyncio.gather(
            *[self.agent(game.id, actor.id).speak(game, rebuttal=rebuttal) for actor in actors],
            return_exceptions=True,
        )

        for actor, speech in zip(actors, speeches):
            if isinstance(speech, Exception):
                self._event(
                    game,
                    "agent_error",
                    f"{actor.name}의 발언 생성 중 오류가 발생했습니다: {speech}",
                    actor=actor.id,
                )
                continue

            valid_ids = {p.id for p in self._living(game) if p.id != actor.id}
            target = speech.target if speech.target in valid_ids else None
            updates = {k: v for k, v in speech.suspicion_updates.items() if k in valid_ids}
            self._apply_updates(actor, updates)
            trust_updates = {k: v for k, v in speech.trust_updates.items() if k in valid_ids}
            self._apply_trust_updates(actor, trust_updates)
            self._apply_belief_updates(
                actor,
                speech.assessment.belief_updates if speech.assessment else [],
                {event.id for event in game.events},
                game.round,
            )
            actor.last_assessment = speech.assessment
            if speech.public_role_claim in {role.value for role in Role}:
                actor.role_claim = speech.public_role_claim
                actor.public_claims.append(speech.public_role_claim)
            if speech.private_note:
                actor.private_notes.append(speech.private_note)

            self._event(
                game,
                "rebuttal" if rebuttal else "speech",
                f"{actor.name}: {sanitize_public_text(game, speech.public_statement)}",
                actor=actor.id,
                target=(
                    actor.dialogue_target
                    if actor.last_dialogue_intent in {
                        "answer", "respond", "evade", "explain_change",
                        "explain_vote", "explain_claim", "challenge_claim", "counter_bandwagon",
                    }
                    and actor.dialogue_target in valid_ids
                    else target
                ),
                metadata={
                    "grounding_version": 1,
                    "dialogue_intent": actor.last_dialogue_intent,
                    **(
                        {"speech_act": speech.assessment.speech_act}
                        if speech.assessment else {}
                    ),
                    **(
                        {"stance": speech.assessment.stance}
                        if speech.assessment and speech.assessment.stance else {}
                    ),
                    **(
                        {"public_role_claim": speech.public_role_claim}
                        if speech.public_role_claim else {}
                    ),
                    **({"suspicion_target": target} if target else {}),
                    **(
                        {"evidence_event_ids": speech.evidence_event_ids}
                        if speech.evidence_event_ids else {}
                    ),
                    **(
                        {"evidence_by_player": speech.evidence_by_player}
                        if speech.evidence_by_player else {}
                    ),
                },
            )
            dialogue_director.record_event(
                game,
                game.events[-1],
                supplied_role_claim=speech.public_role_claim,
                supplied_questions=speech.questions,
            )

        if rebuttal:
            game.phase = Phase.NOMINATION_VOTE
            game.nomination_attempt = 0
            game.nomination_candidates = [p.id for p in self._living(game)]
            self._event(game, "nomination_vote_start", "처형 후보를 정하는 투표를 시작합니다.")
        else:
            game.phase = Phase.REBUTTAL
            self._event(game, "rebuttal_start", "반론 시간을 시작합니다.")

    async def _final_statement(self, game: GameState) -> None:
        """기존 provider와 호환되는 최종 발언 단계.

        ChatKU provider가 별도 최종 발언 메서드를 제공하기 전까지는 반론 생성
        인터페이스를 재사용하되, 단계 자체는 엔진이 명확하게 관리한다.
        """
        actors = self._living(game)
        speeches = await asyncio.gather(
            *[self.agent(game.id, actor.id).speak(game, rebuttal=True) for actor in actors],
            return_exceptions=True,
        )
        for actor, speech in zip(actors, speeches):
            if isinstance(speech, Exception):
                self._event(
                    game,
                    "agent_error",
                    f"{actor.name}의 최종 발언 생성 중 오류가 발생했습니다: {speech}",
                    actor=actor.id,
                )
                continue
            valid_ids = {p.id for p in actors if p.id != actor.id}
            updates = {k: v for k, v in speech.suspicion_updates.items() if k in valid_ids}
            self._apply_updates(actor, updates)
            trust_updates = {k: v for k, v in speech.trust_updates.items() if k in valid_ids}
            self._apply_trust_updates(actor, trust_updates)
            self._apply_belief_updates(
                actor,
                speech.assessment.belief_updates if speech.assessment else [],
                {event.id for event in game.events},
                game.round,
            )
            actor.last_assessment = speech.assessment
            if speech.private_note:
                actor.private_notes.append(speech.private_note)
            self._event(
                game,
                "final_statement",
                f"{actor.name}: {sanitize_public_text(game, speech.public_statement)}",
                actor=actor.id,
                target=(
                    actor.dialogue_target
                    if actor.dialogue_target in valid_ids
                    else speech.target if speech.target in valid_ids else None
                ),
                metadata={
                    "grounding_version": 1,
                    **(
                        {"speech_act": speech.assessment.speech_act}
                        if speech.assessment else {}
                    ),
                    **(
                        {"suspicion_target": speech.target}
                        if speech.target in valid_ids else {}
                    ),
                    **(
                        {"evidence_event_ids": speech.evidence_event_ids}
                        if speech.evidence_event_ids else {}
                    ),
                    **(
                        {"evidence_by_player": speech.evidence_by_player}
                        if speech.evidence_by_player else {}
                    ),
                },
            )
            dialogue_director.record_event(
                game,
                game.events[-1],
                supplied_role_claim=speech.public_role_claim,
                supplied_questions=speech.questions,
            )
        game.phase = Phase.VOTE
        self._event(game, "vote_start", "비공개 최종 투표를 시작합니다.")

    async def _vote(self, game: GameState) -> None:
        """이전 저장 게임의 VOTE 단계를 새 후보 지목 단계로 이어준다."""
        game.phase = Phase.NOMINATION_VOTE
        game.nomination_candidates = [p.id for p in self._living(game)]
        await self._nomination_vote(game)

    async def _nomination_vote(self, game: GameState) -> None:
        actors = self._living(game)
        votes_raw = await asyncio.gather(
            *[self.agent(game.id, actor.id).vote(game) for actor in actors],
            return_exceptions=True,
        )

        votes: dict[str, str] = {}
        for actor, vote in zip(actors, votes_raw):
            if isinstance(vote, Exception):
                self._event(
                    game,
                    "agent_error",
                    f"{actor.name}의 투표 생성 중 오류가 발생했습니다: {vote}",
                    actor=actor.id,
                )
                continue

            valid_ids = {p.id for p in self._living(game) if p.id != actor.id}
            if vote.target not in valid_ids:
                continue

            votes[actor.id] = vote.target
            updates = {k: v for k, v in vote.suspicion_updates.items() if k in valid_ids}
            self._apply_updates(actor, updates)
            if vote.private_note:
                actor.private_notes.append(vote.private_note)

        initial_counts = Counter(votes.values())
        if initial_counts:
            crowded, amount = initial_counts.most_common(1)[0]
            if amount >= max(3, int(len(votes) * 0.6 + 0.999)):
                switched = 0
                for actor, decision in zip(actors, votes_raw):
                    if (
                        isinstance(decision, Exception)
                        or votes.get(actor.id) != crowded
                        or actor.personality.conformity >= 0.48
                        or decision.confidence >= 0.72
                        or switched >= max(1, len(votes) // 4)
                    ):
                        continue
                    alternatives = [
                        player.id for player in actors
                        if player.id not in {actor.id, crowded}
                        and actor.suspicion.get(player.id, 0.5)
                        >= actor.suspicion.get(crowded, 0.5) - 0.12
                    ]
                    if alternatives:
                        votes[actor.id] = max(
                            alternatives, key=lambda pid: actor.suspicion.get(pid, 0.5)
                        )
                        switched += 1

        game.nomination_votes = votes
        count = Counter(votes.values())
        if not count:
            self._event(game, "nomination_result", "유효한 투표가 없어 처형 없이 넘어갑니다.")
            game.pending_elimination = None
            game.phase = Phase.EXECUTION
        else:
            top_count = count.most_common(1)[0][1]
            tied = sorted([pid for pid, n in count.items() if n == top_count])
            game.nomination_tally = dict(count)
            if len(tied) > 1:
                # 자동 모드에서는 한 차례 재평가 후에도 동률이면 처형하지 않는다.
                runoff = Counter()
                for actor in actors:
                    choices = [pid for pid in tied if pid != actor.id]
                    if choices:
                        runoff[max(choices, key=lambda pid: actor.suspicion.get(pid, 0.5))] += 1
                if runoff:
                    best = max(runoff.values())
                    tied = sorted(pid for pid, amount in runoff.items() if amount == best)
                    game.nomination_tally = dict(runoff)
            if len(tied) > 1:
                game.pending_elimination = None
                self._event(
                    game, "nomination_result",
                    f"재투표 결과: {format_vote_tally(game, game.nomination_tally)}. "
                    "다시 동률이라 오늘은 처형 후보가 없습니다.",
                    metadata={"tally": game.nomination_tally},
                )
                game.phase = Phase.EXECUTION
                return
            candidate_id = tied[0]
            candidate = next(p for p in game.players if p.id == candidate_id)
            game.pending_elimination = candidate_id
            self._event(
                game,
                "nomination_result",
                f"후보 지목 결과: {format_vote_tally(game, game.nomination_tally)}. "
                f"{candidate.name}이(가) 최후 변론 후보가 되었습니다.",
                target=candidate.id,
                metadata={"tally": game.nomination_tally},
            )
            game.phase = Phase.CANDIDATE_DEFENSE

    async def _candidate_defense(self, game: GameState) -> None:
        candidate = next(p for p in game.players if p.id == game.pending_elimination)
        candidate.last_dialogue_intent = "defend"
        candidate.dialogue_target = None
        candidate.current_plan = "처형 후보로서 최후 변론을 짧고 구체적으로 한다."
        speech = await self.agent(game.id, candidate.id).speak(game, rebuttal=True, prepare=False)
        self._event(
            game,
            "candidate_defense",
            f"{candidate.name}: {sanitize_public_text(game, speech.public_statement)}",
            actor=candidate.id,
            metadata={"grounding_version": 1},
        )
        game.phase = Phase.EXECUTION_VOTE
        self._event(
            game, "execution_vote_start",
            f"{candidate.name}을(를) 처형할지 찬반 투표합니다.",
            target=candidate.id,
        )

    async def _execution_vote(self, game: GameState) -> None:
        candidate_id = game.pending_elimination
        eligible = [p for p in self._living(game) if p.id != candidate_id]
        decisions = await asyncio.gather(*[
            self.agent(game.id, actor.id).decide_execution(game, candidate_id)
            for actor in eligible
        ])
        votes = {actor.id: decision.approve for actor, decision in zip(eligible, decisions)}
        approve = sum(votes.values())
        reject = len(votes) - approve
        game.execution_votes = votes
        game.execution_tally = {"approve": approve, "reject": reject}
        passed = approve > len(eligible) / 2
        candidate = next(p for p in game.players if p.id == candidate_id)
        self._event(
            game,
            "execution_vote_result",
            f"찬성 {approve}표, 반대 {reject}표로 "
            + (f"{candidate.name}의 처형이 결정되었습니다." if passed else f"{candidate.name}은(는) 살아남았습니다."),
            target=candidate_id,
            metadata={"approve": approve, "reject": reject, "passed": passed},
        )
        if not passed:
            game.pending_elimination = None
        game.phase = Phase.EXECUTION

    def _execution(self, game: GameState) -> None:
        if game.pending_elimination:
            eliminated = next(p for p in game.players if p.id == game.pending_elimination)
            eliminated.alive = False
            dialogue_director.on_player_death(game, eliminated.id)
            self._event(
                game,
                "elimination",
                f"{eliminated.name}이(가) 투표로 처형되었습니다.",
                target=eliminated.id,
                metadata={"cause": "execution"},
            )
            game.pending_elimination = None
        else:
            self._event(game, "execution_skipped", "처형 없이 넘어갑니다.")
        game.phase = Phase.WIN_CHECK

    def _win_check(self, game: GameState) -> None:
        if self._check_winner(game):
            return
        dialogue_director.capture_day_ledger(game)
        game.declared_vote_intentions = {}
        game.discussion_topic_counts = {}
        game.conversation_state = {}
        game.nomination_votes = {}
        game.nomination_tally = {}
        game.execution_votes = {}
        game.execution_tally = {}
        game.nomination_attempt = 0
        game.round += 1
        game.phase = Phase.NIGHT
        self._event(game, "night_start", f"{game.round}일차 밤이 시작되었습니다.")

    def public_view(self, game: GameState, omniscient: bool = False) -> dict:
        payload = game.model_dump(mode="json")
        if not omniscient:
            payload["human_token_hash"] = None
            payload["speaker_order"] = []
            payload["speaker_cursor"] = 0
            payload["accepted_target"] = None
            payload["accepted_vote_reason"] = None
            payload["reply_queue"] = {}
            payload["conversation_hooks"] = []
            payload["declared_vote_intentions"] = {}
            payload["role_claim_records"] = []
            payload["day_ledgers"] = []
            payload["mafia_team_plan"] = {}
            payload["dialogue_reaction_count"] = 0
            payload["discussion_topic_counts"] = {}
            payload["pending_vote_reveal"] = []
            payload["nomination_votes"] = {}
            payload["execution_votes"] = {}
            payload["automation_task"] = None
            payload["human_safety_bonus"] = 0.0
            payload["human_history_recorded"] = False
            payload["llm_calls"] = []
            payload["conversation_state"] = {}
            payload["night_target"] = None
            payload["pending_investigation"] = None
            payload["night_protected"] = None
            payload["pending_protection"] = None
            payload["pending_elimination"] = None
            for player in payload["players"]:
                player["role"] = "hidden"
                player["personality"] = {}
                player["strategy"] = ""
                player["private_notes"] = []
                player["private_memories"] = []
                player["memory_event_cursor"] = 0
                player["decision_history"] = []
                player["last_dialogue_intent"] = ""
                player["dialogue_target"] = None
                player["last_spoke_event_index"] = -1
                player["evasion_count"] = 0
                player["silence_count"] = 0
                player["investigation_results"] = {}
                player["shared_investigation_results"] = []
                player["suspicion"] = {}
                player["trust"] = {}
                player["relationship_state"] = {}
                player["relationship_events"] = []
                player["cognitive_bias"] = {}
                player["narrative"] = {}
                player["recent_speech_acts"] = []
                player["current_plan"] = ""
                player["belief_state"] = {}
                player["round_summaries"] = []
                player["last_assessment"] = None
        return payload

    def player_view(self, game: GameState, player_id: str) -> dict:
        """인간 참여 모드에서 해당 플레이어에게 허용된 정보만 반환한다."""
        viewer = next((p for p in game.players if p.id == player_id), None)
        if viewer is None:
            raise KeyError("플레이어를 찾을 수 없습니다.")

        payload = self.public_view(game, omniscient=False)
        payload["processing"] = bool(game.automation_task)
        own_payload = next(p for p in payload["players"] if p["id"] == player_id)
        own_source = viewer.model_dump(mode="json")
        own_payload.update(own_source)
        # 인지 편향과 Agent 서사는 UI/API에 수치로 노출하지 않고 대사에만 반영한다.
        own_payload["cognitive_bias"] = {}
        own_payload["relationship_events"] = []
        own_payload["narrative"] = {}
        own_payload["recent_speech_acts"] = []

        if viewer.role == Role.MAFIA:
            mafia_ids = {p.id for p in game.players if p.role == Role.MAFIA}
            for player in payload["players"]:
                if player["id"] in mafia_ids:
                    player["role"] = Role.MAFIA.value
        return payload

    def human_view(self, game: GameState) -> dict:
        if game.mode != "human" or not game.human_player_id:
            raise KeyError("인간 참여 게임이 아닙니다.")
        viewer = next(p for p in game.players if p.id == game.human_player_id)
        payload = self.public_view(game, omniscient=False)
        payload["processing"] = bool(game.automation_task)
        payload["human_token_hash"] = None
        payload["events"] = [
            event for event in payload["events"]
            if event["kind"] not in {"llm_call", "agent_fallback", "agent_error"}
        ]

        own_payload = next(p for p in payload["players"] if p["id"] == viewer.id)
        own_payload["role"] = viewer.role.value
        own_payload["investigation_results"] = dict(viewer.investigation_results)
        own_payload["private_notes"] = list(viewer.private_notes)

        if viewer.role == Role.MAFIA:
            for player in payload["players"]:
                source = next(p for p in game.players if p.id == player["id"])
                if source.role == Role.MAFIA:
                    player["role"] = Role.MAFIA.value

        if game.phase == Phase.FINISHED:
            for player in payload["players"]:
                source = next(p for p in game.players if p.id == player["id"])
                player["role"] = source.role.value

        targets: list[dict[str, str]] = []
        action = game.waiting_for_action if viewer.alive else None
        if (
            viewer.alive
            and action is None
            and game.phase in {Phase.DISCUSSION, Phase.REBUTTAL, Phase.FINAL_STATEMENT}
        ):
            action = "speech"
        if action in {"vote", "nomination_vote"}:
            allowed = set(game.nomination_candidates)
            candidates = [
                p for p in game.players
                if p.alive and p.id != viewer.id and (not allowed or p.id in allowed)
            ]
        elif action == "night_kill" and viewer.role == Role.MAFIA:
            candidates = [p for p in game.players if p.alive and p.role != Role.MAFIA]
        elif action == "investigate" and viewer.role == Role.POLICE:
            candidates = [p for p in game.players if p.alive and p.id != viewer.id]
        elif action == "protect" and viewer.role == Role.DOCTOR:
            candidates = [p for p in game.players if p.alive]
        else:
            candidates = []
        targets = [{"id": p.id, "name": p.name} for p in candidates]
        if action == "execution_vote":
            targets = [
                {"id": "approve", "name": "처형 찬성"},
                {"id": "reject", "name": "처형 반대"},
            ]
        payload["me"] = {
            "id": viewer.id,
            "name": viewer.name,
            "role": viewer.role.value,
            "alive": viewer.alive,
            "teammates": [
                {"id": p.id, "name": p.name}
                for p in game.players
                if viewer.role == Role.MAFIA and p.role == Role.MAFIA and p.id != viewer.id
            ],
            "investigation_results": dict(viewer.investigation_results),
        }
        payload["action"] = {"kind": action, "targets": targets}
        payload["spectating"] = not viewer.alive and game.phase != Phase.FINISHED
        if game.phase == Phase.FINISHED:
            report_kinds = {
                "doctor_save", "night_kill", "elimination", "vote_reveal_start",
                "game_over",
            }
            payload["debrief"] = [
                {
                    "round": event.round,
                    "phase": event.phase.value,
                    "kind": event.kind,
                    "text": event.text,
                }
                for event in game.events
                if event.kind in report_kinds
            ]
        else:
            payload["debrief"] = []
        return payload

    def _persist(self, game: GameState) -> None:
        path = self.data_dir / f"{game.id}.json"
        path.write_text(
            json.dumps(game.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
