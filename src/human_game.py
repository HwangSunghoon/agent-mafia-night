from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import random
import secrets
from collections import Counter
from datetime import datetime, timedelta, timezone

from src.agent_runtime import AgentRuntime
from src.config import settings
from src.agents import MockAgentProvider, sanitize_public_text
from src.dialogue import dialogue_director
from src.game import GameEngine, clamp, format_vote_tally, player_name
from src.infrastructure.game_repository import postgres_games
from src.infrastructure.redis_store import redis_games
from src.models import ConversationHook, GameState, Phase, Player, Role
from src.realtime import connections


logger = logging.getLogger(__name__)


TEXT_ACTIONS = {"speech", "rebuttal", "final_statement", "candidate_defense"}
NIGHT_ACTIONS = {Role.MAFIA: "night_kill", Role.POLICE: "investigate", Role.DOCTOR: "protect"}


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class HumanGameService:
    def __init__(self, engine: GameEngine) -> None:
        self.engine = engine
        self.timeout_tasks: dict[str, asyncio.Task] = {}
        self.background_tasks: dict[str, asyncio.Task] = {}

    async def create(self, name: str, seed: int) -> tuple[GameState, str]:
        token = secrets.token_urlsafe(32)
        early_death_streak = await redis_games.early_death_streak(name)
        game = self.engine.create_game(
            seed=seed,
            human_name=name,
            human_token_hash=token_hash(token),
        )
        game.human_safety_bonus = min(early_death_streak * 0.10, 0.30)
        # 역할을 충분히 읽고 명시적으로 확인할 시간을 준다.
        game.action_deadline = (
            datetime.now(timezone.utc) + timedelta(seconds=60)
        ).isoformat()
        self._schedule_timeout(game, "role_ack", 60)
        await self._emit(game, "game.started")
        return game, token

    def resume(self, game: GameState) -> None:
        if game.phase == Phase.FINISHED:
            return
        if game.automation_task:
            self._schedule_automation(game)
            return
        human = self._human(game)
        if not human.alive and not game.waiting_for_action:
            self._start_dead_user_autoplay(game)
            return
        if game.waiting_for_action:
            remaining = self._timeout_for(game.waiting_for_action)
            if game.action_deadline:
                try:
                    deadline = datetime.fromisoformat(game.action_deadline)
                    remaining = max(1, round((deadline - datetime.now(timezone.utc)).total_seconds()))
                except ValueError:
                    pass
            self._schedule_timeout(game, game.waiting_for_action, remaining)
        elif game.phase == Phase.CANDIDATE_DEFENSE and game.pending_elimination:
            if game.pending_elimination == human.id and human.alive:
                self._schedule_timeout(game, "candidate_defense", self._timeout_for("candidate_defense"))
            else:
                game.automation_task = "candidate_defense"
                self._schedule_automation(game)
        elif human.alive and game.phase in {Phase.DISCUSSION, Phase.REBUTTAL, Phase.FINAL_STATEMENT}:
            kind = {
                Phase.DISCUSSION: "speech",
                Phase.REBUTTAL: "rebuttal",
                Phase.FINAL_STATEMENT: "final_statement",
            }[game.phase]
            self._queue_text_round(game, kind)
            self._schedule_automation(game)

    async def set_drafting(self, game: GameState, token: str, active: bool) -> None:
        """투표 직전 사용자가 작성 중인지 알려 단계 전환을 잠시 유예한다."""
        self.authenticate(game, token)
        async with self.engine.locks[game.id]:
            game.human_drafting = bool(
                active
                and self._human(game).alive
                and game.phase in {Phase.DISCUSSION, Phase.REBUTTAL, Phase.FINAL_STATEMENT}
            )
            self.engine._persist(game)
            await redis_games.save(game)

    def authenticate(self, game: GameState, token: str) -> None:
        if game.mode != "human" or not game.human_token_hash:
            raise PermissionError("인간 참여 게임이 아닙니다.")
        if not hmac.compare_digest(game.human_token_hash, token_hash(token)):
            raise PermissionError("게임 세션이 올바르지 않습니다.")

    async def submit(
        self,
        game: GameState,
        token: str,
        kind: str,
        text: str | None = None,
        target: str | None = None,
        reply_to: str | None = None,
    ) -> GameState:
        self.authenticate(game, token)
        should_continue = False
        async with self.engine.locks[game.id]:
            free_day_speech = (
                kind == "speech"
                and self._human(game).alive
                and game.phase in {Phase.DISCUSSION, Phase.REBUTTAL, Phase.FINAL_STATEMENT}
            )
            if game.waiting_for_action != kind and not free_day_speech:
                raise ValueError("현재 요청된 행동이 아닙니다.")
            normalized_text = self._validate_action(game, kind, text, target, reply_to=reply_to)
            if not free_day_speech:
                self._cancel_timeout(game.id)
            await self._accept_action(
                game,
                kind,
                text=normalized_text,
                target=target,
                reply_to=reply_to,
                free_day_speech=free_day_speech,
            )
            should_continue = bool(game.automation_task)
        if should_continue:
            self._schedule_automation(game)
        return game

    def _validate_action(
        self,
        game: GameState,
        kind: str,
        text: str | None,
        target: str | None,
        timed_out: bool = False,
        reply_to: str | None = None,
    ) -> str | None:
        human = self._human(game)
        if kind != "role_ack" and (not human.alive or game.phase == Phase.FINISHED):
            raise ValueError("사망했거나 종료된 게임에서는 행동할 수 없습니다.")
        if kind in TEXT_ACTIONS:
            message = (text or "").strip()
            if timed_out and not message:
                return "이번에는 발언을 건너뛸게."
            if not message:
                raise ValueError("발언 내용을 입력해 주세요.")
            if reply_to and not any(event.id == reply_to and event.actor for event in game.events):
                raise ValueError("답장할 메시지를 찾을 수 없습니다.")
            if target:
                valid = {p.id for p in game.players if p.alive and p.id != human.id}
                if target not in valid:
                    raise ValueError("대화할 수 없는 대상입니다.")
            return message
        if kind in {"vote", "nomination_vote"}:
            valid = (set(game.nomination_candidates) or {
                p.id for p in game.players if p.alive and p.id != human.id
            }) - {human.id}
            if target not in valid:
                raise ValueError("투표할 수 없는 대상입니다.")
            return None
        if kind == "execution_vote":
            if target not in {"approve", "reject"}:
                raise ValueError("처형 찬성 또는 반대를 선택해 주세요.")
            if human.id == game.pending_elimination:
                raise ValueError("처형 후보는 찬반 투표에 참여할 수 없습니다.")
            return None
        elif kind in {"night_kill", "investigate", "protect"}:
            self._validate_night_action(game, human, kind, target)
        elif kind != "role_ack":
            raise ValueError("지원하지 않는 행동입니다.")
        return None

    async def _accept_action(
        self,
        game: GameState,
        kind: str,
        text: str | None = None,
        target: str | None = None,
        reply_to: str | None = None,
        free_day_speech: bool = False,
    ) -> None:
        human = self._human(game)
        if not free_day_speech:
            game.waiting_for_action = None
            game.action_deadline = None

        if kind == "role_ack":
            game.phase = Phase.NIGHT
            self.engine._event(game, "night_start", "1일 차 첫 번째 밤이 시작되었습니다.")
            await self._begin_night(game)
            return

        if kind in TEXT_ACTIONS:
            # 이전 버전 저장 게임의 필수 사용자 발언 슬롯을 제거한다.
            if not free_day_speech and human.id in game.speaker_order:
                position = game.speaker_order.index(human.id)
                game.speaker_order.pop(position)
                if position < game.speaker_cursor:
                    game.speaker_cursor -= 1
            metadata = {"reply_to": reply_to} if reply_to else {}
            inferred_target = dialogue_director.infer_target(
                game,
                text or "",
                actor_id=human.id,
                explicit_target=target,
                reply_to=reply_to,
            )
            event_kind = "candidate_defense" if kind == "candidate_defense" else "speech"
            self.engine._event(
                game,
                event_kind,
                f"{human.name}: {text}",
                actor=human.id,
                target=inferred_target,
                metadata=metadata,
            )
            dialogue_director.record_event(game, game.events[-1])
            if kind != "candidate_defense":
                self._queue_ai_response(game, game.events[-1].id, from_human=True)
            game.human_drafting = False
            await self._emit(game, "participant.message", {"participant_id": human.id})
            if kind == "candidate_defense":
                await self._begin_execution_vote(game)
            return

        if kind in {"vote", "nomination_vote"}:
            game.accepted_target = target
            game.accepted_vote_reason = None
            game.automation_task = "resolve_nomination"
            await self._emit(game, "action.accepted", {"action": kind})
            return

        if kind == "execution_vote":
            game.accepted_target = target
            game.automation_task = "resolve_execution_vote"
            await self._emit(game, "action.accepted", {"action": kind})
            return

        if kind in {"night_kill", "investigate", "protect"}:
            game.accepted_target = target
            game.automation_task = f"resolve_night:{kind}"
            await self._emit(game, "action.accepted", {"action": kind})
            return

    def _queue_text_round(self, game: GameState, kind: str) -> None:
        """성격과 단계에 따라 말하거나 침묵할 AI를 매번 다르게 고른다."""
        living = [player for player in game.players if player.alive and not player.is_human]
        game.dialogue_reaction_count = 0
        cycle = int(game.conversation_state.get("rebuttal_cycle", 0))
        rng = random.Random(
            f"{game.seed}:{game.round}:{kind}:{cycle}:speaker-order"
        )
        conflict_score = float(game.conversation_state.get("conflict_score", 0.0))
        unresolved_count = int(game.conversation_state.get("unresolved_count", 0))
        base = {"speech": 0.68, "rebuttal": 0.43, "final_statement": 0.32}[kind]
        base += min(0.24, conflict_score * 0.06)
        selected = [
            player.id for player in living
            if rng.random() < min(0.95, base + player.personality.talkativeness * 0.32)
        ]
        obligated = {
            hook.target for hook in game.conversation_hooks
            if not hook.resolved
            and any(player.id == hook.target for player in living)
        }
        selected.extend(player_id for player_id in obligated if player_id not in selected)
        requested_minimum = {
            "speech": 5 if conflict_score < 2.5 else 6,
            "rebuttal": 3 if unresolved_count == 0 and conflict_score < 1.5 else 4,
            "final_statement": 3,
        }[kind]
        minimum = min(len(living), requested_minimum)
        if len(selected) < minimum:
            selected.extend(player.id for player in living if player.id not in selected)
        selected_players = [
            player for player in living
            if player.id in selected[:max(minimum, len(selected))]
        ]
        game.speaker_order = [
            player.id for player in dialogue_director.prioritize(game, selected_players, kind)
        ]
        dialogue_director.assign_conversation_moves(game, game.speaker_order, kind)
        game.speaker_cursor = 0
        game.automation_task = f"advance_text:{kind}"

    @staticmethod
    def _should_extend_rebuttal(game: GameState) -> bool:
        cycle = int(game.conversation_state.get("rebuttal_cycle", 1))
        dialogue_count = sum(
            1 for event in game.events
            if event.round == game.round
            and event.kind in {"speech", "reaction", "rebuttal"}
        )
        critical_hooks = [
            hook for hook in game.conversation_hooks
            if not hook.resolved
            and hook.round == game.round
            and hook.priority >= 3.0
        ]
        current_claims = [
            claim for claim in game.role_claim_records
            if claim.round == game.round
        ]
        return bool(
            game.phase == Phase.REBUTTAL
            and cycle < settings.max_rebuttal_cycles
            and (
                dialogue_count < settings.day_min_dialogue_messages
                or critical_hooks
                or (cycle == 1 and current_claims)
            )
        )

    def _queue_ai_response(
        self,
        game: GameState,
        event_id: str,
        from_human: bool = False,
    ) -> None:
        """사용자 발언 뒤 일부 AI가 독립적으로 반응하도록 다음 순서를 조정한다."""
        if not from_human and game.dialogue_reaction_count >= 3:
            return
        if game.phase == Phase.FINAL_STATEMENT and not from_human:
            return
        source_event = next(event for event in game.events if event.id == event_id)
        candidates = [
            player for player in game.players
            if player.alive and not player.is_human and player.id != source_event.actor
        ]
        if not candidates:
            return
        if not from_human and source_event.target == game.human_player_id:
            return
        direct_target = next(
            (player for player in candidates if player.id == source_event.target),
            None,
        )
        requires_response = bool(source_event.metadata.get("requires_response"))
        # 답장은 참고 맥락일 뿐 수신자의 즉답 차례를 강제하지 않는다.
        forced_direct_response = bool(direct_target and requires_response)
        if not forced_direct_response and not from_human:
            reaction_rng = random.Random(
                f"{game.seed}:{game.round}:{source_event.id}:unsolicited-reaction"
            )
            if reaction_rng.random() >= 0.32:
                return
            already_spoke = {
                event.actor for event in game.events
                if event.round == game.round
                and event.phase == game.phase
                and event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
            }
            candidates = [player for player in candidates if player.id not in already_spoke]
            if not candidates:
                return
        if forced_direct_response:
            responder = direct_target
        else:
            ranked = dialogue_director.prioritize(game, candidates, "human-response")
            if direct_target and direct_target in ranked:
                # 이름을 부른 상대는 반응 가능성만 높이고, 다른 참가자의 개입도 허용한다.
                rng = random.Random(f"{game.seed}:{game.round}:{event_id}:reply-hint")
                responder = direct_target if rng.random() < 0.45 else ranked[0]
            else:
                responder = ranked[0]
        if not from_human:
            game.dialogue_reaction_count += 1
        unsupported_inference = source_event.metadata.get("unsupported_role_inference")
        if from_human and isinstance(unsupported_inference, dict):
            subject_id = unsupported_inference.get("subject")
            if any(player.id == subject_id and player.alive for player in game.players):
                dialogue_director._add_hook(game, ConversationHook(
                    round=game.round,
                    kind="clarify_role_inference",
                    target=responder.id,
                    asker=source_event.actor,
                    subject=subject_id,
                    text="사용자가 공개 근거 없이 역할을 추측함",
                    source_event_id=source_event.id,
                ))
        game.reply_queue[responder.id] = event_id
        try:
            queued_position = game.speaker_order.index(responder.id, game.speaker_cursor)
        except ValueError:
            queued_position = None
        if queued_position is not None:
            game.speaker_order.pop(queued_position)
        game.speaker_order.insert(game.speaker_cursor, responder.id)
        if not game.automation_task:
            phase_kind = {
                Phase.DISCUSSION: "speech",
                Phase.REBUTTAL: "rebuttal",
                Phase.FINAL_STATEMENT: "final_statement",
            }.get(game.phase)
            if phase_kind:
                game.automation_task = f"advance_text:{phase_kind}"

    def _schedule_automation(self, game: GameState) -> None:
        current = self.background_tasks.get(game.id)
        if current and not current.done():
            return
        self.background_tasks[game.id] = asyncio.create_task(
            self._run_automation(game.id)
        )

    async def _run_automation(self, game_id: str) -> None:
        try:
            while True:
                try:
                    game = self.engine.get(game_id)
                except KeyError:
                    return
                if not game.automation_task or game.phase == Phase.FINISHED:
                    return
                task = game.automation_task
                if task.startswith("advance_text:"):
                    await self._advance_text_round(game, task.split(":", 1)[1])
                    continue
                if task == "pre_vote_grace":
                    await self._wait_before_vote(game)
                    continue
                async with redis_games.lock(game_id):
                    async with self.engine.locks[game_id]:
                        task = game.automation_task
                        if task in {"resolve_vote", "resolve_nomination"}:
                            await self._resolve_nomination_vote(game, game.accepted_target or "")
                        elif task == "candidate_defense":
                            await self._run_candidate_defense(game)
                        elif task == "resolve_execution_vote":
                            await self._resolve_execution_vote(game, game.accepted_target)
                        elif task == "after_vote":
                            await self._after_vote(game)
                        elif task == "reveal_vote":
                            await self._reveal_next_vote(game)
                        elif task.startswith("resolve_night:"):
                            kind = task.split(":", 1)[1]
                            await self._resolve_night(game, kind if kind != "auto" else None, game.accepted_target)
                        elif task == "after_night":
                            await self._after_night(game)
                        else:
                            game.automation_task = None
                            await self._emit(game, "automation.invalid")
                            return
        finally:
            current = self.background_tasks.get(game_id)
            if current is asyncio.current_task():
                self.background_tasks.pop(game_id, None)
            try:
                game = self.engine.get(game_id)
            except KeyError:
                return
            if (
                game.phase != Phase.FINISHED
                and not self._human(game).alive
                and not game.automation_task
            ):
                self._start_dead_user_autoplay(game)

    async def _advance_text_round(self, game: GameState, kind: str) -> None:
        """AI 차례만 예약하고 느린 모델 호출 동안 게임 락은 해제한다."""
        actor: Player | None = None
        reply_to: str | None = None
        async with redis_games.lock(game.id):
            async with self.engine.locks[game.id]:
                if game.automation_task != f"advance_text:{kind}":
                    return
                while game.speaker_cursor < len(game.speaker_order):
                    actor_id = game.speaker_order[game.speaker_cursor]
                    candidate = next(
                        (p for p in game.players if p.id == actor_id and p.alive and not p.is_human),
                        None,
                    )
                    game.speaker_cursor += 1
                    if candidate:
                        plan = self.engine.agent(game.id, candidate.id).prepare_dialogue(game, kind)
                        if plan["silence"]:
                            has_unanswered_question = any(
                                not hook.resolved
                                and hook.kind == "question"
                                and hook.target == candidate.id
                                for hook in game.conversation_hooks
                            )
                            remaining = game.speaker_order[game.speaker_cursor:]
                            if has_unanswered_question and candidate.id not in remaining:
                                game.speaker_order.append(candidate.id)
                            self.engine._persist(game)
                            await redis_games.save(game)
                            continue
                        actor = candidate
                        reply_to = game.reply_queue.pop(actor.id, None)
                        # 생성 중 재시작되더라도 같은 차례가 중복되지 않게 커서를 먼저 저장한다.
                        self.engine._persist(game)
                        await redis_games.save(game)
                        break

                if actor is None:
                    game.speaker_order = []
                    game.speaker_cursor = 0
                    if kind == "speech":
                        game.phase = Phase.REBUTTAL
                        game.conversation_state["rebuttal_cycle"] = 1
                        self.engine._event(game, "rebuttal_start", "자유롭게 반론을 이어갑니다.")
                        self._queue_text_round(game, "rebuttal")
                        await self._emit(game, "phase.changed")
                    elif kind == "rebuttal":
                        cycle = int(game.conversation_state.get("rebuttal_cycle", 1))
                        if self._should_extend_rebuttal(game):
                            game.conversation_state["rebuttal_cycle"] = cycle + 1
                            self._queue_text_round(game, "rebuttal")
                            await self._emit(game, "phase.changed")
                        else:
                            await self._begin_vote_grace(game)
                    else:
                        await self._begin_vote_grace(game)
                    return

        await self._speak_one(game, actor, kind, reply_to=reply_to)

    async def _speak_one(
        self,
        game: GameState,
        actor: Player,
        kind: str,
        reply_to: str | None = None,
    ) -> None:
        await connections.broadcast(game.id, {
            "type": "participant.typing",
            "participant_id": actor.id,
            "name": actor.name,
        })
        await self._delay()
        try:
            speech = await asyncio.wait_for(
                self.engine.agent(game.id, actor.id).speak(
                    game, rebuttal=kind == "rebuttal", prepare=False
                ),
                timeout=settings.ai_turn_timeout_seconds,
            )
        except Exception:
            speech = await AgentRuntime(actor.id, MockAgentProvider()).speak(
                game, rebuttal=kind == "rebuttal", prepare=False
            )
        finally:
            await connections.broadcast(game.id, {
                "type": "participant.typing",
                "participant_id": None,
                "name": None,
            })
        async with redis_games.lock(game.id):
            async with self.engine.locks[game.id]:
                if not actor.alive or game.phase == Phase.FINISHED:
                    return
                valid_ids = {p.id for p in game.players if p.alive and p.id != actor.id}
                self.engine._apply_updates(actor, {
                    key: value for key, value in speech.suspicion_updates.items() if key in valid_ids
                })
                self.engine._apply_trust_updates(actor, {
                    key: value for key, value in speech.trust_updates.items() if key in valid_ids
                })
                self.engine._apply_belief_updates(
                    actor,
                    speech.assessment.belief_updates if speech.assessment else [],
                    {event.id for event in game.events},
                    game.round,
                )
                actor.last_assessment = speech.assessment
                if speech.private_note:
                    actor.private_notes.append(speech.private_note)
                if speech.public_role_claim in {role.value for role in Role}:
                    actor.role_claim = speech.public_role_claim
                    actor.public_claims.append(speech.public_role_claim)
                conversational_target = (
                    actor.dialogue_target
                    if actor.last_dialogue_intent in {
                        "answer", "respond", "evade", "explain_change",
                        "explain_vote", "explain_claim", "challenge_claim", "counter_bandwagon",
                    }
                    and actor.dialogue_target in valid_ids
                    else speech.target if speech.target in valid_ids else None
                )
                self.engine._event(
                    game,
                    kind,
                    f"{actor.name}: {sanitize_public_text(game, speech.public_statement)}",
                    actor=actor.id,
                    target=conversational_target,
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
                        **({"suspicion_target": speech.target} if speech.target in valid_ids else {}),
                        **(
                            {"evidence_event_ids": speech.evidence_event_ids}
                            if speech.evidence_event_ids else {}
                        ),
                        **(
                            {"evidence_by_player": speech.evidence_by_player}
                            if speech.evidence_by_player else {}
                        ),
                        **({"reply_to": reply_to} if reply_to else {}),
                    },
                )
                dialogue_director.record_event(
                    game,
                    game.events[-1],
                    supplied_role_claim=speech.public_role_claim,
                    supplied_questions=speech.questions,
                )
                self._queue_ai_response(game, game.events[-1].id)
                self.engine._record_provider_calls(game)
                await self._emit(game, "participant.message", {"participant_id": actor.id})

    async def _begin_vote_grace(self, game: GameState) -> None:
        now = datetime.now(timezone.utc)
        game.vote_grace_deadline = (
            now + timedelta(seconds=settings.vote_grace_seconds)
        ).isoformat()
        game.vote_grace_max_deadline = (
            now
            + timedelta(
                seconds=settings.vote_grace_seconds
                + settings.vote_grace_max_extension_seconds
            )
        ).isoformat()
        game.action_deadline = game.vote_grace_deadline
        game.automation_task = "pre_vote_grace"
        self.engine._event(
            game,
            "vote_warning",
            f"곧 투표가 시작됩니다. {settings.vote_grace_seconds}초 동안 마지막 의견을 정리해 주세요.",
        )
        await self._emit(game, "vote.warning")

    async def _wait_before_vote(self, game: GameState) -> None:
        """최소 10초를 보장하고 작성 중이면 제한 시간 안에서 조금 더 기다린다."""
        while True:
            deadline_text = game.vote_grace_deadline
            if not deadline_text:
                return
            deadline = datetime.fromisoformat(deadline_text)
            remaining = max(0.0, (deadline - datetime.now(timezone.utc)).total_seconds())
            if remaining and not settings.fast_game:
                await asyncio.sleep(remaining)

            async with redis_games.lock(game.id):
                async with self.engine.locks[game.id]:
                    if game.automation_task != "pre_vote_grace":
                        return
                    now = datetime.now(timezone.utc)
                    max_deadline = datetime.fromisoformat(game.vote_grace_max_deadline or deadline_text)
                    if game.human_drafting and now < max_deadline and not settings.fast_game:
                        next_deadline = min(now + timedelta(seconds=2), max_deadline)
                        game.vote_grace_deadline = next_deadline.isoformat()
                        game.action_deadline = game.vote_grace_deadline
                        await self._emit(game, "vote.warning.extended")
                        continue

                    game.phase = Phase.NOMINATION_VOTE
                    game.human_drafting = False
                    game.vote_grace_deadline = None
                    game.vote_grace_max_deadline = None
                    game.action_deadline = None
                    game.nomination_attempt = 0
                    game.nomination_candidates = [
                        p.id for p in game.players if p.alive
                    ]
                    self.engine._event(game, "nomination_vote_start", "처형 후보를 정하는 투표를 시작합니다.")
                    if self._human(game).alive:
                        await self._request(game, "nomination_vote")
                    else:
                        game.automation_task = "resolve_nomination"
                        await self._emit(game, "vote.started")
                    return

    async def _resolve_nomination_vote(self, game: GameState, human_target: str | None) -> None:
        human = self._human(game)
        votes: dict[str, str] = {}
        if human.alive and human_target:
            votes[human.id] = human_target
        ai_actors = [p for p in game.players if p.alive and not p.is_human]
        allowed = set(game.nomination_candidates) or {
            p.id for p in game.players if p.alive
        }

        async def decide_vote(actor: Player):
            try:
                return await asyncio.wait_for(
                    self.engine.agent(game.id, actor.id).vote(game),
                    timeout=settings.ai_turn_timeout_seconds,
                )
            except Exception:
                return await AgentRuntime(actor.id, MockAgentProvider()).vote(game)

        ai_votes = await asyncio.gather(*(decide_vote(actor) for actor in ai_actors))
        for actor, vote in zip(ai_actors, ai_votes):
            valid = allowed & {p.id for p in game.players if p.alive and p.id != actor.id}
            if vote.target in valid:
                votes[actor.id] = vote.target
                self.engine._apply_updates(actor, {vote.target: 0.06})
            elif valid:
                votes[actor.id] = max(
                    valid,
                    key=lambda player_id: actor.suspicion.get(player_id, 0.5),
                )
        # 과반이 한 후보에게 너무 빨리 몰리면 독립 성향이 강하고 확신이 낮은
        # 일부 참가자만 자신의 차선 후보를 다시 검토한다. 강한 실제 근거는 유지한다.
        initial_counts = Counter(votes.values())
        if initial_counts:
            crowded, amount = initial_counts.most_common(1)[0]
            if amount >= max(3, int(len(votes) * 0.6 + 0.999)):
                switched = 0
                for actor, decision in zip(ai_actors, ai_votes):
                    if (
                        votes.get(actor.id) != crowded
                        or actor.personality.conformity >= 0.48
                        or decision.confidence >= 0.72
                        or switched >= max(1, len(votes) // 4)
                    ):
                        continue
                    alternatives = [
                        pid for pid in allowed
                        if pid not in {actor.id, crowded}
                        and actor.suspicion.get(pid, 0.5)
                        >= actor.suspicion.get(crowded, 0.5) - 0.12
                    ]
                    if alternatives:
                        votes[actor.id] = max(
                            alternatives, key=lambda pid: actor.suspicion.get(pid, 0.5)
                        )
                        switched += 1
        self.engine._record_provider_calls(game)
        counts = Counter(votes.values())
        if not counts:
            game.pending_elimination = None
            game.nomination_tally = {}
            self.engine._event(game, "nomination_result", "유효한 표가 없어 처형 후보가 정해지지 않았습니다.")
            game.automation_task = "after_vote"
            await self._emit(game, "vote.result")
            return
        top = max(counts.values())
        tied = sorted(pid for pid, count in counts.items() if count == top)
        game.nomination_votes = votes
        game.nomination_tally = dict(counts)
        game.accepted_target = None
        game.accepted_vote_reason = None
        game.last_votes = {}
        if len(tied) > 1 and game.nomination_attempt == 0:
            game.nomination_attempt = 1
            game.nomination_candidates = tied
            self.engine._event(
                game,
                "nomination_runoff",
                f"후보 지목 결과: {format_vote_tally(game, dict(counts))}. "
                "동률 후보만 놓고 한 번 더 투표합니다.",
                metadata={"tally": dict(counts), "candidate_ids": tied},
            )
            if human.alive:
                await self._request(game, "nomination_vote")
            else:
                game.automation_task = "resolve_nomination"
                await self._emit(game, "vote.runoff")
            return
        if len(tied) > 1:
            game.pending_elimination = None
            self.engine._event(
                game,
                "nomination_result",
                f"재투표 결과: {format_vote_tally(game, dict(counts))}. "
                "다시 동률이라 오늘은 처형 후보가 없습니다.",
                metadata={"tally": dict(counts), "candidate_ids": tied},
            )
            game.automation_task = "after_vote"
            await self._emit(game, "vote.result")
            return

        candidate_id = tied[0]
        game.pending_elimination = candidate_id
        game.phase = Phase.CANDIDATE_DEFENSE
        self.engine._event(
            game,
            "nomination_result",
            f"후보 지목 결과: {format_vote_tally(game, dict(counts))}. "
            f"{player_name(game, candidate_id)}님이 최후 변론 후보가 되었습니다.",
            target=candidate_id,
            metadata={"tally": dict(counts), "candidate_id": candidate_id},
        )
        if candidate_id == human.id:
            await self._request(game, "candidate_defense")
        else:
            game.automation_task = "candidate_defense"
            await self._emit(game, "candidate.defense.started")

    async def _run_candidate_defense(self, game: GameState) -> None:
        candidate = next(p for p in game.players if p.id == game.pending_elimination)
        candidate.last_dialogue_intent = "defend"
        candidate.dialogue_target = None
        candidate.current_plan = "처형 후보로서 최후 변론을 짧고 구체적으로 한다."
        try:
            speech = await asyncio.wait_for(
                self.engine.agent(game.id, candidate.id).speak(game, rebuttal=True, prepare=False),
                timeout=settings.ai_turn_timeout_seconds,
            )
        except Exception:
            speech = await AgentRuntime(candidate.id, MockAgentProvider()).speak(
                game, rebuttal=True, prepare=False
            )
        self.engine._event(
            game,
            "candidate_defense",
            f"{candidate.name}: {sanitize_public_text(game, speech.public_statement)}",
            actor=candidate.id,
            metadata={"grounding_version": 1},
        )
        await self._begin_execution_vote(game)

    async def _begin_execution_vote(self, game: GameState) -> None:
        game.phase = Phase.EXECUTION_VOTE
        game.accepted_target = None
        self.engine._event(
            game,
            "execution_vote_start",
            f"{player_name(game, game.pending_elimination)}님을 처형할지 찬반 투표합니다.",
            target=game.pending_elimination,
        )
        human = self._human(game)
        if human.alive and human.id != game.pending_elimination:
            await self._request(game, "execution_vote")
        else:
            game.automation_task = "resolve_execution_vote"
            await self._emit(game, "execution.vote.started")

    async def _resolve_execution_vote(self, game: GameState, human_choice: str | None) -> None:
        candidate_id = game.pending_elimination
        if not candidate_id:
            game.automation_task = "after_vote"
            return
        human = self._human(game)
        eligible = [p for p in game.players if p.alive and p.id != candidate_id]
        votes: dict[str, bool] = {}
        if human in eligible and human_choice in {"approve", "reject"}:
            votes[human.id] = human_choice == "approve"

        async def decide(actor: Player):
            try:
                return await asyncio.wait_for(
                    self.engine.agent(game.id, actor.id).decide_execution(game, candidate_id),
                    timeout=settings.ai_turn_timeout_seconds,
                )
            except Exception:
                return await AgentRuntime(actor.id, MockAgentProvider()).decide_execution(
                    game, candidate_id
                )

        ai_actors = [p for p in eligible if not p.is_human]
        decisions = await asyncio.gather(*(decide(actor) for actor in ai_actors))
        for actor, decision in zip(ai_actors, decisions):
            votes[actor.id] = decision.approve
        approve = sum(votes.values())
        reject = len(votes) - approve
        game.execution_votes = votes
        game.execution_tally = {"approve": approve, "reject": reject}
        passed = approve > len(eligible) / 2
        candidate = next(p for p in game.players if p.id == candidate_id)
        self.engine._event(
            game,
            "execution_vote_result",
            (
                f"찬성 {approve}표, 반대 {reject}표로 {candidate.name}님의 처형이 결정되었습니다."
                if passed else
                f"찬성 {approve}표, 반대 {reject}표로 {candidate.name}님은 살아남았습니다."
            ),
            target=candidate_id,
            metadata={"approve": approve, "reject": reject, "passed": passed},
        )
        if passed:
            candidate.alive = False
            dialogue_director.on_player_death(game, candidate.id)
            if candidate.is_human:
                await self._record_human_outcome(game, early_death=game.round <= 2)
            self.engine._event(
                game,
                "elimination",
                f"{candidate.name}님이 투표로 처형되었습니다.",
                target=candidate.id,
                metadata={"cause": "execution"},
            )
        game.pending_elimination = None
        game.nomination_candidates = []
        game.automation_task = "after_vote"
        await self._emit(game, "execution.result")

    async def _reveal_next_vote(self, game: GameState) -> None:
        if game.vote_reveal_cursor < len(game.pending_vote_reveal):
            item = game.pending_vote_reveal[game.vote_reveal_cursor]
            if not settings.fast_game:
                await asyncio.sleep(settings.vote_reveal_delay_seconds)
            game.last_votes[item["voter"]] = item["target"]
            game.vote_reveal_cursor += 1
            self.engine._event(
                game,
                "vote",
                f"{player_name(game, item['voter'])} → {player_name(game, item['target'])}: {item['reason']}",
                actor=item["voter"],
                target=item["target"],
                metadata={"reveal_index": game.vote_reveal_cursor},
            )
            await self._emit(game, "vote.revealed")
            return

        eliminated = next(p for p in game.players if p.id == game.pending_elimination)
        eliminated.alive = False
        dialogue_director.on_player_death(game, eliminated.id)
        if eliminated.is_human:
            await self._record_human_outcome(game, early_death=game.round <= 2)
        counts = Counter(game.last_votes.values())
        self.engine._event(
            game,
            "elimination",
            f"투표 결과 {eliminated.name}님이 처형되었습니다.",
            target=eliminated.id,
            metadata={
                "vote_count": dict(counts),
                "cause": "execution",
            },
        )
        game.pending_vote_reveal = []
        game.vote_reveal_cursor = 0
        game.vote_reveal_started_at = None
        game.pending_elimination = None
        game.automation_task = "after_vote"
        await self._emit(game, "vote.result")

    async def _after_vote(self, game: GameState) -> None:
        game.phase = Phase.WIN_CHECK
        if self.engine._check_winner(game):
            game.automation_task = None
            await self._finish(game)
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
        self.engine._event(game, "night_start", f"{game.round}일 차 밤이 되었습니다.")
        await self._begin_night(game)

    async def _begin_night(self, game: GameState) -> None:
        human = self._human(game)
        if human.alive and human.role in NIGHT_ACTIONS:
            game.automation_task = None
            await self._emit(game, "night.started")
            await self._request(game, NIGHT_ACTIONS[human.role])
        else:
            game.automation_task = "resolve_night:auto"
            await self._emit(game, "night.started")

    def _validate_night_action(self, game: GameState, human: Player, kind: str, target: str | None) -> None:
        if game.phase != Phase.NIGHT or NIGHT_ACTIONS.get(human.role) != kind:
            raise ValueError("현재 역할로 수행할 수 없는 밤 행동입니다.")
        candidate = next((p for p in game.players if p.id == target and p.alive), None)
        if candidate is None:
            raise ValueError("선택할 수 없는 대상입니다.")
        if kind in {"night_kill", "investigate"} and candidate.id == human.id:
            raise ValueError("자기 자신을 선택할 수 없습니다.")
        if kind == "night_kill" and candidate.role == Role.MAFIA:
            raise ValueError("동료 마피아를 제거할 수 없습니다.")

    async def _resolve_night(
        self,
        game: GameState,
        human_kind: str | None,
        human_target: str | None,
    ) -> None:
        human = self._human(game)
        ai_mafias = [p for p in game.players if p.alive and p.role == Role.MAFIA and not p.is_human]
        dialogue_director.update_mafia_plan(game)
        await self._night_progress(game, "mafia", "마피아가 행동하고 있습니다…")
        if human.alive and human.role == Role.MAFIA and human_kind == "night_kill":
            game.night_target = human_target
        else:
            choices = []
            fallback = MockAgentProvider()
            for mafia in ai_mafias:
                try:
                    choice = await asyncio.wait_for(
                        self.engine.agent(game.id, mafia.id).choose_night_target(game),
                        timeout=settings.ai_turn_timeout_seconds,
                    )
                except Exception:
                    choice = await AgentRuntime(mafia.id, fallback).choose_night_target(game)
                choices.append(choice)
            if choices:
                game.night_target = Counter(choices).most_common(1)[0][0]

        # 같은 이름으로 초반 사망이 반복된 경우에만 작동하는 약한 안전장치다.
        if (
            game.night_target == human.id
            and human.alive
            and game.round <= 2
            and game.human_safety_bonus > 0
        ):
            safety_rng = random.Random(f"{game.seed}:{game.round}:early-death-safety")
            if safety_rng.random() < game.human_safety_bonus:
                alternatives = [
                    player.id for player in game.players
                    if player.alive and player.role != Role.MAFIA and not player.is_human
                ]
                if alternatives:
                    game.night_target = safety_rng.choice(alternatives)

        await self._night_progress(game, "police", "경찰이 수사하고 있습니다…")
        police = next(iter(p for p in game.players if p.alive and p.role == Role.POLICE), None)
        if police:
            if police.is_human:
                investigation = human_target if human_kind == "investigate" else None
            else:
                try:
                    investigation = await asyncio.wait_for(
                        self.engine.agent(game.id, police.id).choose_investigation_target(game),
                        timeout=settings.ai_turn_timeout_seconds,
                    )
                except Exception:
                    investigation = await AgentRuntime(
                        police.id, MockAgentProvider()
                    ).choose_investigation_target(game)
            if investigation:
                target_role = next(p.role for p in game.players if p.id == investigation)
                result = target_role.value
                police.investigation_results[investigation] = result
                police.private_notes.append(
                    f"{game.round}일차 밤: {player_name(game, investigation)} 조사 결과={result}"
                )
                game.pending_investigation = (police.id, investigation)

        await self._night_progress(game, "doctor", "의사가 치료하고 있습니다…")
        doctor = next(iter(p for p in game.players if p.alive and p.role == Role.DOCTOR), None)
        if doctor:
            if doctor.is_human:
                protection = human_target if human_kind == "protect" else None
            else:
                try:
                    protection = await asyncio.wait_for(
                        self.engine.agent(game.id, doctor.id).choose_protection_target(game),
                        timeout=settings.ai_turn_timeout_seconds,
                    )
                except Exception:
                    protection = await AgentRuntime(
                        doctor.id, MockAgentProvider()
                    ).choose_protection_target(game)
            if protection:
                game.night_protected = protection
                game.pending_protection = (doctor.id, protection)
                doctor.private_notes.append(
                    f"{game.round}일차 밤: {player_name(game, protection)} 보호"
                )

        self.engine._record_provider_calls(game)
        self.engine._event(game, "night_complete", "밤이 끝났습니다.")
        game.waiting_for_action = None
        game.accepted_target = None
        game.automation_task = "after_night"
        await self._emit(game, "night.action.completed")

    async def _night_progress(self, game: GameState, role: str, text: str) -> None:
        """생존 여부를 노출하지 않도록 매일 밤 모든 역할 안내를 같은 순서로 보여준다."""
        self.engine._event(
            game,
            "night_progress",
            text,
            metadata={"role_step": role},
        )
        await self._emit(game, "night.progress", {"role_step": role})
        if not settings.fast_game:
            await asyncio.sleep(settings.night_role_step_delay_seconds)

    async def _after_night(self, game: GameState) -> None:
        if not settings.fast_game:
            await asyncio.sleep(settings.night_result_delay_seconds)
        game.phase = Phase.MORNING
        await self._emit(game, "morning.reveal")
        if not settings.fast_game:
            await asyncio.sleep(settings.morning_reveal_delay_seconds)
        human = self._human(game)
        human_was_alive = human.alive
        self.engine._morning(game)
        if human_was_alive and not human.alive:
            await self._record_human_outcome(game, early_death=game.round <= 2)
        if game.phase == Phase.FINISHED:
            game.automation_task = None
            await self._finish(game)
            return
        self._queue_text_round(game, "speech")
        await self._emit(game, "morning.started")

    async def _request(self, game: GameState, kind: str) -> None:
        seconds = self._timeout_for(kind)
        game.automation_task = None
        game.waiting_for_action = kind
        game.action_deadline = (
            datetime.now(timezone.utc) + timedelta(seconds=seconds)
        ).isoformat()
        self._schedule_timeout(game, kind, seconds)
        await self._emit(game, "turn.started", {"action": kind})

    async def _finish(self, game: GameState) -> None:
        game.waiting_for_action = None
        game.action_deadline = None
        game.automation_task = None
        self._cancel_timeout(game.id)
        if self._human(game).alive:
            await self._record_human_outcome(game, early_death=False)
        await self._emit(game, "game.finished")

    async def _record_human_outcome(self, game: GameState, early_death: bool) -> None:
        if game.human_history_recorded:
            return
        game.human_history_recorded = True
        await redis_games.record_game_survival(self._human(game).name, early_death)

    def _start_dead_user_autoplay(self, game: GameState) -> None:
        """사망 뒤에도 인간 참여형의 순차 연출과 규칙을 그대로 유지한다."""
        if game.phase in {Phase.DISCUSSION, Phase.REBUTTAL, Phase.FINAL_STATEMENT}:
            kind = {
                Phase.DISCUSSION: "speech",
                Phase.REBUTTAL: "rebuttal",
                Phase.FINAL_STATEMENT: "final_statement",
            }[game.phase]
            self._queue_text_round(game, kind)
        elif game.phase == Phase.NIGHT:
            game.automation_task = "resolve_night:auto"
        elif game.phase == Phase.MORNING:
            game.automation_task = "after_night"
        elif game.phase == Phase.VOTE:
            game.automation_task = "resolve_vote"
        elif game.phase == Phase.EXECUTION:
            game.automation_task = "reveal_vote" if game.pending_vote_reveal else "after_vote"
        elif game.phase == Phase.WIN_CHECK:
            game.automation_task = "after_vote"
        if game.automation_task:
            self._schedule_automation(game)

    def _schedule_timeout(self, game: GameState, kind: str, seconds: int) -> None:
        self._cancel_timeout(game.id)
        self.timeout_tasks[game.id] = asyncio.create_task(
            self._timeout(game.id, kind, seconds)
        )

    def _cancel_timeout(self, game_id: str) -> None:
        task = self.timeout_tasks.pop(game_id, None)
        if task and task is not asyncio.current_task() and not task.done():
            task.cancel()

    async def _timeout(self, game_id: str, kind: str, seconds: int) -> None:
        await asyncio.sleep(seconds)
        try:
            game = self.engine.get(game_id)
        except KeyError:
            return
        should_continue = False
        async with redis_games.lock(game_id):
            async with self.engine.locks[game_id]:
                if game.waiting_for_action != kind:
                    return
                target = None
                if kind in {
                    "vote", "nomination_vote", "execution_vote",
                    "night_kill", "investigate", "protect",
                }:
                    view = self.engine.human_view(game)
                    choices = view["action"]["targets"]
                    target = choices[0]["id"] if choices else None
                text = self._validate_action(
                    game,
                    kind,
                    None,
                    target,
                    timed_out=True,
                )
                await self._accept_action(game, kind, text=text, target=target)
                should_continue = bool(game.automation_task)
        if should_continue:
            self._schedule_automation(game)

    async def _emit(self, game: GameState, event_type: str, extra: dict | None = None) -> None:
        game.revision += 1
        self.engine._persist(game)
        if event_type != "participant.message" or len(game.events) % 5 == 0:
            try:
                await postgres_games.save(game)
            except Exception as exc:
                logger.warning("PostgreSQL 게임 저장 실패, 진행을 계속합니다: %s", exc)
        await redis_games.save(game)
        view = self.engine.human_view(game)
        if event_type == "participant.message" and view["events"]:
            payload = {
                "type": event_type,
                "game_id": game.id,
                "event": view["events"][-1],
                "event_index": len(view["events"]) - 1,
                "round": game.round,
                "phase": game.phase.value,
                "processing": bool(game.automation_task),
                "revision": game.revision,
            }
        else:
            payload = {
                "type": event_type,
                "game_id": game.id,
                "state": view,
            }
        if extra:
            payload.update(extra)
        await redis_games.publish(game.id, {"type": event_type, "game_id": game.id})
        await connections.broadcast(game.id, payload)

    async def _delay(self) -> None:
        if settings.fast_game:
            return
        await asyncio.sleep(random.uniform(settings.ai_message_delay_min, settings.ai_message_delay_max))

    @staticmethod
    def _human(game: GameState) -> Player:
        return next(p for p in game.players if p.id == game.human_player_id)

    @staticmethod
    def _timeout_for(kind: str) -> int:
        if kind == "speech":
            return settings.speech_timeout_seconds
        if kind in {"rebuttal", "final_statement", "candidate_defense"}:
            return settings.rebuttal_timeout_seconds
        if kind in {"vote", "nomination_vote", "execution_vote"}:
            return settings.vote_timeout_seconds
        if kind in {"night_kill", "investigate", "protect"}:
            return settings.night_action_timeout_seconds
        return 10
