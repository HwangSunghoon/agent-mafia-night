from __future__ import annotations

import random
import re
from collections import Counter

from src.models import ConversationHook, GameState, Phase, Player, PublicEvent, Role, RoleClaimRecord


QUESTION_MARKERS = ("?", "왜", "뭐", "어떻게", "말해봐", "궁금", "답해")
VOTE_MARKERS = ("투표", "찍", "표 줄", "표를", "정했", "처형")
ROLE_LABELS = {"경찰": "police", "의사": "doctor", "시민": "citizen", "마피아": "mafia"}


class DialogueDirector:
    """표정이나 감정 수치 없이 대화의 질문·약속·모순을 관리한다."""

    @staticmethod
    def player_name(game: GameState, player_id: str | None) -> str:
        return next((p.name for p in game.players if p.id == player_id), "그 사람")

    def infer_target(
        self,
        game: GameState,
        text: str,
        actor_id: str | None = None,
        explicit_target: str | None = None,
        reply_to: str | None = None,
    ) -> str | None:
        if explicit_target and explicit_target != actor_id:
            return explicit_target
        if reply_to:
            original = next((event for event in game.events if event.id == reply_to), None)
            if original and original.actor and original.actor != actor_id:
                return original.actor
        normalized = str(text or "")
        mentioned = [
            (normalized.find(player.name), player)
            for player in game.players
            if player.id != actor_id and player.name in normalized
        ]
        return min(mentioned, key=lambda item: item[0])[1].id if mentioned else None

    @staticmethod
    def _is_question(text: str) -> bool:
        return any(marker in text for marker in QUESTION_MARKERS)

    @staticmethod
    def _is_vote_statement(text: str) -> bool:
        return any(marker in text for marker in VOTE_MARKERS)

    def _extract_role_claim(self, game: GameState, event: PublicEvent, supplied: str | None) -> str | None:
        if supplied in ROLE_LABELS.values():
            return supplied
        if not event.actor:
            return None
        actor_name = self.player_name(game, event.actor)
        labels = "|".join(ROLE_LABELS)
        pattern = rf"(?:나|난|나는|내가|전|저는|제가|{re.escape(actor_name)}(?:은|는)?)\s*(?:진짜\s*)?({labels})(?:이야|야|입니다|임|다)?"
        match = re.search(pattern, event.text)
        return ROLE_LABELS.get(match.group(1)) if match else None

    def _claimed_results(self, game: GameState, event: PublicEvent) -> dict[str, str]:
        results: dict[str, str] = {}
        for player in game.players:
            if player.id == event.actor or player.name not in event.text:
                continue
            if re.search(rf"{re.escape(player.name)}.*마피아(?:로)?\s*(?:나왔|확인|였)", event.text):
                results[player.id] = "mafia"
            elif re.search(rf"{re.escape(player.name)}.*마피아\s*(?:아니|아님)", event.text):
                results[player.id] = "not_mafia"
            else:
                for label, role in ROLE_LABELS.items():
                    if re.search(
                        rf"{re.escape(player.name)}.*(?:조사|확인|결과).*{label}(?:로|라고|였|이었|입니다|임|$)",
                        event.text,
                    ):
                        results[player.id] = role
                        break
        return results

    def _add_hook(self, game: GameState, hook: ConversationHook) -> None:
        if hook.priority == 1.0:
            hook.priority = {
                "police_disclosure": 5.0,
                "role_counterclaim": 4.7,
                "investigation_conflict": 4.5,
                "role_conflict": 4.0,
                "claim_contradiction": 3.8,
                "investigation_defense": 4.4,
                "police_skeptic": 3.9,
                "police_conditional": 3.5,
                "pressure_response": 3.2,
                "question": 3.0,
                "changed_position": 2.8,
                "bandwagon": 2.5,
                "direct_address": 1.5,
                "clarify_role_inference": 3.7,
            }.get(hook.kind, 1.0)
        duplicate = any(
            not existing.resolved
            and existing.kind == hook.kind
            and existing.target == hook.target
            and existing.source_event_id == hook.source_event_id
            for existing in game.conversation_hooks
        )
        if not duplicate:
            game.conversation_hooks.append(hook)
            game.conversation_hooks = game.conversation_hooks[-40:]

    def assign_conversation_moves(
        self,
        game: GameState,
        player_ids: list[str],
        phase_kind: str,
    ) -> None:
        """Give speakers different conversational jobs without scripting lines."""
        moves = (
            [
                "maintain", "reconsider", "compare", "role_check",
                "new_candidate", "vote_consistency", "defend",
            ]
            if game.round >= 2
            else ["press", "challenge", "support", "alternative", "observe", "question"]
        )
        rng = random.Random(f"{game.seed}:{game.round}:{phase_kind}:move-assignments")
        rng.shuffle(moves)
        ordered_ids = list(dict.fromkeys(player_ids))
        game.conversation_state["move_assignments"] = {
            player_id: moves[index % len(moves)]
            for index, player_id in enumerate(ordered_ids)
        }

    def _assign_role_claim_reactions(
        self,
        game: GameState,
        claim: RoleClaimRecord,
    ) -> None:
        """Limit a role claim to a small, deliberately mixed reaction cohort."""
        if claim.role not in {"police", "doctor"}:
            return
        true_holders = {
            player.id for player in game.players
            if player.alive
            and player.id != claim.actor
            and player.role.value == claim.role
            and claim.role in {"police", "doctor"}
        }
        candidates = [
            player for player in game.players
            if player.alive
            and not player.is_human
            and player.id != claim.actor
            and player.id not in true_holders
            and player.id not in claim.claimed_results
        ]
        if not candidates:
            return
        skeptic = min(
            candidates,
            key=lambda player: (
                player.cognitive_bias.authority_trust,
                -player.personality.aggressiveness,
                player.id,
            ),
        )
        remaining = [player for player in candidates if player.id != skeptic.id]
        conditional = max(
            remaining,
            key=lambda player: (
                player.cognitive_bias.authority_trust,
                player.personality.analytical,
                player.id,
            ),
            default=None,
        )
        assignments = {skeptic.id: "skeptic"}
        if conditional:
            assignments[conditional.id] = "conditional"
        all_assignments = dict(
            game.conversation_state.get("role_claim_reaction_assignments", {})
        )
        all_assignments[claim.source_event_id] = assignments
        game.conversation_state["role_claim_reaction_assignments"] = all_assignments

    def _refresh_conversation_state(
        self,
        game: GameState,
        target: str | None = None,
    ) -> None:
        shifted_targets = list(game.conversation_state.get("shifted_targets", []))
        move_assignments = dict(game.conversation_state.get("move_assignments", {}))
        role_claim_reaction_assignments = dict(
            game.conversation_state.get("role_claim_reaction_assignments", {})
        )
        mafia_plan_spoken = list(game.conversation_state.get("mafia_plan_spoken", []))
        rebuttal_cycle = int(game.conversation_state.get("rebuttal_cycle", 0))
        unresolved = [hook for hook in game.conversation_hooks if not hook.resolved]
        round_topics = {
            key: count for key, count in game.discussion_topic_counts.items()
            if key.startswith(f"{game.round}:")
        }
        focus_counts = Counter(
            hook.subject or hook.target for hook in unresolved
            if hook.subject or hook.target
        )
        current_events = [
            event for event in game.events
            if event.round == game.round
            and event.actor
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement", "candidate_defense"}
        ]
        agendas: dict[str, dict[str, object]] = {}
        recent_targets: list[str] = []
        living_ids = {player.id for player in game.players if player.alive}
        for event in current_events:
            event_target = event.metadata.get("suspicion_target") or event.target
            if not event_target or event_target not in living_ids:
                continue
            recent_targets.append(event_target)
            agenda = agendas.setdefault(event_target, {
                "target": event_target,
                "mention_count": 0,
                "speakers": set(),
                "issue_kinds": set(),
                "evidence_event_ids": set(),
                "latest_event_id": None,
            })
            agenda["mention_count"] = int(agenda["mention_count"]) + 1
            agenda["speakers"].add(event.actor)
            topic_key = str(event.metadata.get("topic_key", ""))
            issue_kind = topic_key.split(":", 2)[1] if topic_key.count(":") >= 2 else "statement"
            agenda["issue_kinds"].add(issue_kind)
            agenda["evidence_event_ids"].update(event.metadata.get("evidence_event_ids", []))
            agenda["latest_event_id"] = event.id
        serializable_agendas: dict[str, dict[str, object]] = {}
        for player_id, agenda in agendas.items():
            serializable_agendas[player_id] = {
                **agenda,
                "speakers": sorted(agenda["speakers"]),
                "issue_kinds": sorted(agenda["issue_kinds"]),
                "evidence_event_ids": sorted(agenda["evidence_event_ids"]),
                "independent_speaker_count": len(agenda["speakers"]),
            }
        ranked_agendas = sorted(
            serializable_agendas.values(),
            key=lambda item: (
                int(item["independent_speaker_count"]),
                len(item["evidence_event_ids"]),
                int(item["mention_count"]),
            ),
            reverse=True,
        )
        substantive_targets = {
            event.actor for event in current_events
            if event.actor in living_ids
        } | {
            claim.actor for claim in game.role_claim_records
            if claim.round == game.round and claim.actor in living_ids
        }
        # A single mention is not a global agenda. Direct questions are still
        # handled by their private response hook without pulling everyone in.
        # A player who has not spoken or taken a public action cannot become a
        # shared suspect merely because somebody mentions their silence.
        qualified = [
            item for item in ranked_agendas
            if str(item["target"]) in substantive_targets
            and (
                int(item["independent_speaker_count"]) >= 2
                or focus_counts.get(str(item["target"]), 0) >= 2
            )
        ]
        active_focus = str(qualified[0]["target"]) if qualified else None
        alternative_focus = next(
            (
                str(item["target"])
                for item in ranked_agendas
                if item["target"] != active_focus
                and str(item["target"]) in substantive_targets
            ),
            None,
        )
        recent_window = recent_targets[-6:]
        concentration = (
            max(Counter(recent_window).values()) / len(recent_window)
            if recent_window else 0.0
        )
        conflict_score = min(
            5.0,
            sum(hook.priority for hook in unresolved) / 3.0
            + sum(max(0, count - 1) for count in round_topics.values()) * 0.25,
        )
        claim_checks: dict[str, dict[str, object]] = {}
        for claimant in {claim.actor for claim in game.role_claim_records}:
            records = [claim for claim in game.role_claim_records if claim.actor == claimant]
            roles = {claim.role for claim in records}
            results: dict[str, set[str]] = {}
            for claim in records:
                for player_id, result in claim.claimed_results.items():
                    results.setdefault(player_id, set()).add(result)
            contradictions = len(roles) > 1 or any(len(values) > 1 for values in results.values())
            claimed_targets = {player_id for claim in records for player_id in claim.claimed_results}
            impossible_timeline = len(claimed_targets) > game.round
            claim_checks[claimant] = {
                "status": (
                    "contradictory" if contradictions
                    else "impossible_timeline" if impossible_timeline
                    else "unverified_consistent"
                ),
                "claim_rounds": [claim.round for claim in records],
                "claimed_target_count": len(claimed_targets),
            }
        game.conversation_state = {
            "round": game.round,
            "active_focus": active_focus,
            "alternative_focus": alternative_focus,
            "agendas": serializable_agendas,
            "recent_target_concentration": round(concentration, 3),
            "recent_targets": recent_window,
            "shifted_targets": shifted_targets,
            "move_assignments": move_assignments,
            "role_claim_reaction_assignments": role_claim_reaction_assignments,
            "mafia_plan_spoken": mafia_plan_spoken,
            "rebuttal_cycle": rebuttal_cycle,
            "unresolved_count": len(unresolved),
            "conflict_score": round(conflict_score, 2),
            "role_claim_checks": claim_checks,
            "open_hooks": [
                {
                    "kind": hook.kind,
                    "target": hook.target,
                    "subject": hook.subject,
                    "priority": hook.priority,
                }
                for hook in sorted(unresolved, key=lambda item: item.priority, reverse=True)[:5]
            ],
        }

    def _expire_hooks(self, game: GameState) -> None:
        living_ids = {player.id for player in game.players if player.alive}
        short_lived = {"question", "direct_address", "changed_position"}
        for hook in game.conversation_hooks:
            if hook.resolved:
                continue
            if hook.target not in living_ids:
                hook.resolved = True
                hook.resolution = "target_dead"
            elif hook.kind in short_lived and hook.round < game.round:
                hook.resolved = True
                hook.resolution = "expired"
            elif hook.round < game.round - 1:
                hook.resolved = True
                hook.resolution = "expired"

    def begin_day(self, game: GameState) -> None:
        """새 낮은 새 대화로 시작하되 장기 기억과 공개 역할 기록은 보존한다."""
        for hook in game.conversation_hooks:
            if not hook.resolved and hook.round < game.round:
                hook.resolved = True
                hook.resolution = "new_day"
        game.reply_queue = {}
        game.declared_vote_intentions = {}
        game.discussion_topic_counts = {}
        game.conversation_state = {"round": game.round}
        game.dialogue_reaction_count = 0
        living_ids = {player.id for player in game.players if player.alive}
        morning_event = next(
            (
                event for event in reversed(game.events)
                if event.round == game.round
                and event.kind in {"night_kill", "doctor_save"}
            ),
            None,
        )
        morning_change = morning_event.text if morning_event else "오늘 아침 새로 확인된 사건 없음"
        for player in game.players:
            player.last_dialogue_intent = ""
            player.dialogue_target = None
            player.current_plan = ""
            player.recent_speech_acts = []
            player.silence_count = 0
            player.narrative.what_changed_today = morning_change
            if player.narrative.primary_suspect not in living_ids:
                player.narrative.primary_suspect = None
                player.narrative.primary_reason = ""
                player.narrative.primary_set_event_index = -1
                player.narrative.origin_event_ids = []
            if player.narrative.secondary_suspect not in living_ids:
                player.narrative.secondary_suspect = None
                player.narrative.secondary_reason = ""
            if player.narrative.intended_vote not in living_ids:
                player.narrative.intended_vote = None
            player.narrative.public_stances = {
                target: stance
                for target, stance in player.narrative.public_stances.items()
                if target in living_ids
            }
            player.narrative.role_hypotheses = {
                target: hypothesis
                for target, hypothesis in player.narrative.role_hypotheses.items()
                if target in living_ids
            }
            player.suspicion = {
                target: value for target, value in player.suspicion.items()
                if target in living_ids and target != player.id
            }
            player.trust = {
                target: value for target, value in player.trust.items()
                if target in living_ids and target != player.id
            }
            player.relationship_state = {
                target: value for target, value in player.relationship_state.items()
                if target in living_ids and target != player.id
            }
        self._refresh_conversation_state(game)

    def on_player_death(self, game: GameState, player_id: str) -> None:
        """사망자를 현재 대화 대상으로 남기는 예약 상태를 즉시 제거한다."""
        for hook in game.conversation_hooks:
            if (
                not hook.resolved
                and player_id in {hook.target, hook.subject, hook.asker}
            ):
                hook.resolved = True
                hook.resolution = "participant_dead"
        game.reply_queue.pop(player_id, None)
        game.speaker_order = [pid for pid in game.speaker_order if pid != player_id]
        game.declared_vote_intentions = {
            voter: target
            for voter, target in game.declared_vote_intentions.items()
            if voter != player_id and target != player_id
        }
        for player in game.players:
            if player.dialogue_target == player_id:
                player.dialogue_target = None
                if player.last_dialogue_intent in {
                    "answer", "respond", "evade", "question", "accuse", "challenge"
                }:
                    player.last_dialogue_intent = ""
            if player.narrative.primary_suspect == player_id:
                player.narrative.primary_suspect = None
                player.narrative.primary_reason = ""
                player.narrative.primary_set_event_index = -1
                player.narrative.origin_event_ids = []
            if player.narrative.secondary_suspect == player_id:
                player.narrative.secondary_suspect = None
                player.narrative.secondary_reason = ""
            if player.narrative.intended_vote == player_id:
                player.narrative.intended_vote = None
            player.narrative.public_stances.pop(player_id, None)
            player.narrative.role_hypotheses.pop(player_id, None)
            player.suspicion.pop(player_id, None)
            player.trust.pop(player_id, None)
            player.relationship_state.pop(player_id, None)
        self._refresh_conversation_state(game)

    def _topic_key(
        self,
        game: GameState,
        actor_id: str,
        target: str | None,
        is_question: bool,
        is_vote: bool,
        role_claim: str | None,
    ) -> str:
        if role_claim:
            return f"{game.round}:role_claim:{role_claim}"
        if is_vote and target:
            return f"{game.round}:vote_focus:{target}"
        if is_question and target:
            return f"{game.round}:question_focus:{target}"
        if target:
            return f"{game.round}:player_focus:{target}"
        return f"{game.round}:general:{actor_id}"

    def queue_police_disclosure(self, game: GameState) -> bool:
        """AI 경찰이 조사 결과의 위험과 가치를 보고 아침 공개 여부를 결정한다."""
        police = next(
            (
                player for player in game.players
                if player.alive and player.role == Role.POLICE and not player.is_human
            ),
            None,
        )
        if not police:
            return False
        unshared = [
            (target_id, result)
            for target_id, result in police.investigation_results.items()
            if target_id not in police.shared_investigation_results
        ]
        if not unshared:
            return False
        target_id, result = unshared[-1]
        target = next((player for player in game.players if player.id == target_id), None)
        if target is None:
            return False

        pressure = sum(
            1 for chosen in game.declared_vote_intentions.values()
            if chosen == police.id
        )
        competing_claim = any(
            claim.actor != police.id
            and claim.role == "police"
            and any(player.id == claim.actor and player.alive for player in game.players)
            for claim in game.role_claim_records
        )
        target_pressure = sum(
            1 for chosen in game.declared_vote_intentions.values()
            if chosen == target_id
        )
        if result == Role.MAFIA.value and target.alive:
            should_share = True
        elif competing_claim or pressure >= 2:
            should_share = len(unshared) >= 1
        elif result == Role.CITIZEN.value and target_pressure >= 2:
            should_share = True
        else:
            chance = 0.12
            if result == Role.CITIZEN.value:
                chance += 0.18
            if len(unshared) >= 2:
                chance += 0.28
            if game.round >= 3:
                chance += 0.18
            chance += (1.0 - police.personality.risk_aversion) * 0.18
            if result == Role.DOCTOR.value:
                chance *= 0.35
            rng = random.Random(
                f"{game.seed}:{game.round}:{police.id}:{target_id}:police-disclosure"
            )
            should_share = rng.random() < min(0.82, chance)
        if not should_share:
            return False

        role_label = next(
            (label for label, value in ROLE_LABELS.items() if value == result),
            result,
        )
        self._add_hook(game, ConversationHook(
            round=game.round,
            kind="police_disclosure",
            target=police.id,
            subject=target_id,
            text=(
                f"어젯밤 {target.name} 조사 결과는 {role_label}. "
                f"공개 이유: {'가짜 경찰과 충돌' if competing_claim else '처형 판단에 영향'}"
            ),
            priority=5.0 if result == Role.MAFIA.value or competing_claim else 3.6,
        ))
        return True

    def record_event(
        self,
        game: GameState,
        event: PublicEvent,
        supplied_role_claim: str | None = None,
        supplied_questions: list[dict[str, str]] | None = None,
    ) -> None:
        if not event.actor or event.kind not in {
            "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
        }:
            return
        self._expire_hooks(game)
        actor = next(player for player in game.players if player.id == event.actor)
        actor.last_spoke_event_index = len(game.events) - 1

        pending = [
            hook for hook in game.conversation_hooks
            if not hook.resolved and hook.target == actor.id
        ]
        if pending:
            hook = max(pending, key=lambda item: (item.priority, item.round, item.id))
            if actor.last_dialogue_intent == "evade" and hook.evasions < 2:
                hook.evasions += 1
                actor.evasion_count += 1
            else:
                expected_intents = {
                    "question": {"answer"},
                    "direct_address": {"respond"},
                    "changed_position": {"explain_change"},
                    "claim_contradiction": {"explain_claim"},
                    "role_conflict": {"challenge_claim"},
                    "role_counterclaim": {"counterclaim_role"},
                    "investigation_conflict": {"challenge_claim"},
                    "bandwagon": {"counter_bandwagon"},
                    "police_disclosure": {"share_investigation"},
                    "investigation_defense": {"deny_investigation"},
                    "police_skeptic": {"question_police"},
                    "police_conditional": {"weigh_police"},
                    "pressure_response": {"respond_pressure"},
                    "clarify_role_inference": {"clarify_role_inference"},
                }
                explicitly_replied = event.metadata.get("reply_to") == hook.source_event_id
                followed_plan = actor.last_dialogue_intent in expected_intents.get(hook.kind, set())
                if not explicitly_replied and not followed_plan:
                    hook = None
            if hook is not None and actor.last_dialogue_intent != "evade":
                hook.resolved = True
                hook.resolution = "answered"
                actor.evasion_count = 0

        target = self.infer_target(
            game,
            event.text,
            actor_id=actor.id,
            explicit_target=event.target,
            reply_to=event.metadata.get("reply_to"),
        )
        reply_to = event.metadata.get("reply_to")
        source_event = next(
            (item for item in game.events if item.id == reply_to),
            None,
        )
        event.metadata["thread_root_id"] = (
            source_event.metadata.get("thread_root_id", source_event.id)
            if source_event else event.id
        )
        event.metadata["thread_depth"] = (
            int(source_event.metadata.get("thread_depth", 0)) + 1
            if source_event else 0
        )
        is_question = self._is_question(event.text)
        recent_same_target_questions = [
            previous for previous in game.events[:-1][-6:]
            if previous.round == game.round
            and previous.target == target
            and previous.metadata.get("requires_response")
        ]
        unresolved_target_question = any(
            not hook.resolved and hook.kind == "question" and hook.target == target
            for hook in game.conversation_hooks
        )
        question_allowed = bool(
            is_question
            and target
            and int(event.metadata.get("thread_depth", 0)) <= 2
            and not recent_same_target_questions
            and not unresolved_target_question
        )
        if question_allowed:
            event.metadata["requires_response"] = True
            self._add_hook(game, ConversationHook(
                round=game.round,
                kind="question",
                target=target,
                asker=actor.id,
                subject=target,
                text=event.text,
                source_event_id=event.id,
            ))
        for question in supplied_questions or []:
            question_target = question.get("target")
            if (
                question_allowed
                and question_target == target
                and question_target != actor.id
                and any(
                    player.id == question_target and player.alive
                    for player in game.players
                )
            ):
                event.metadata["requires_response"] = True
                self._add_hook(game, ConversationHook(
                    round=game.round,
                    kind="question",
                    target=question_target,
                    asker=actor.id,
                    subject=question_target,
                    text=question.get("text") or event.text,
                    source_event_id=event.id,
                ))
        if is_question and target and not question_allowed:
            event.metadata["question_followup_suppressed"] = True

        prior_speakers = {
            previous.actor for previous in game.events[:-1]
            if previous.actor
            and previous.kind in {
                "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
            }
        }
        direct_pressure = event.metadata.get("speech_act") in {"accuse", "provoke"}
        has_open_target_hook = any(
            not hook.resolved and hook.target == target
            for hook in game.conversation_hooks
        )
        if (
            direct_pressure
            and target in prior_speakers
            and not is_question
            and not has_open_target_hook
        ):
            self._add_hook(game, ConversationHook(
                round=game.round,
                kind="direct_address",
                target=target,
                asker=actor.id,
                subject=target,
                text=f"{self.player_name(game, actor.id)}가 직접 의심을 제기함",
                source_event_id=event.id,
            ))

        vote_target = event.metadata.get("suspicion_target") or target
        if self._is_vote_statement(event.text) and vote_target:
            previous = game.declared_vote_intentions.get(actor.id)
            game.declared_vote_intentions[actor.id] = vote_target
            if previous and previous != vote_target:
                change_hook = ConversationHook(
                    round=game.round,
                    kind="changed_position",
                    target=actor.id,
                    subject=vote_target,
                    text=f"투표 의향을 {self.player_name(game, previous)}에서 {self.player_name(game, vote_target)}로 바꿈",
                    source_event_id=event.id,
                )
                if event.phase == Phase.FINAL_STATEMENT:
                    change_hook.resolved = True
                    change_hook.resolution = "answered"
                self._add_hook(game, change_hook)

        role_claim = self._extract_role_claim(game, event, supplied_role_claim)
        if role_claim:
            actor.role_claim = role_claim
            if role_claim not in actor.public_claims:
                actor.public_claims.append(role_claim)
            record = RoleClaimRecord(
                actor=actor.id,
                role=role_claim,
                round=game.round,
                source_event_id=event.id,
                claimed_results=self._claimed_results(game, event),
            )
            previous_claims = list(game.role_claim_records)
            game.role_claim_records.append(record)
            self._assign_role_claim_reactions(game, record)

            # A false special-role claim is private information only the real
            # holder can immediately recognise.  Let that holder sometimes
            # counterclaim, instead of making every observer omniscient or
            # forcing the same reaction in every game.
            true_holders = [
                player for player in game.players
                if player.alive
                and player.id != actor.id
                and player.role.value == role_claim
                and role_claim in {"police", "doctor"}
            ]
            for holder in true_holders:
                reveal_rng = random.Random(
                    f"{game.seed}:{game.round}:{holder.id}:{actor.id}:{role_claim}:counterclaim"
                )
                reveal_chance = (
                    0.34
                    + (1.0 - holder.personality.risk_aversion) * 0.30
                    + min(game.round, 3) * 0.07
                )
                if reveal_rng.random() < reveal_chance:
                    self._add_hook(game, ConversationHook(
                        round=game.round,
                        kind="role_counterclaim",
                        target=holder.id,
                        subject=actor.id,
                        text=f"{self.player_name(game, actor.id)}의 {role_claim} 주장이 실제 역할과 충돌함",
                        source_event_id=event.id,
                    ))

            for previous in previous_claims:
                changed_role = previous.actor == actor.id and previous.role != role_claim
                changed_result = previous.actor == actor.id and any(
                    target_id in record.claimed_results
                    and record.claimed_results[target_id] != result
                    for target_id, result in previous.claimed_results.items()
                )
                if changed_role or changed_result:
                    self._add_hook(game, ConversationHook(
                        round=game.round,
                        kind="claim_contradiction",
                        target=actor.id,
                        subject=actor.id,
                        text="같은 역할 주장자가 이전 역할 또는 조사 결과와 다른 내용을 말함",
                        source_event_id=event.id,
                    ))
                conflicting_result = (
                    previous.actor != actor.id
                    and previous.role == role_claim == "police"
                    and any(
                        target_id in record.claimed_results
                        and record.claimed_results[target_id] != result
                        for target_id, result in previous.claimed_results.items()
                    )
                )
                if conflicting_result:
                    for claimant in (actor.id, previous.actor):
                        self._add_hook(game, ConversationHook(
                            round=game.round,
                            kind="investigation_conflict",
                            target=claimant,
                            subject=previous.actor if claimant == actor.id else actor.id,
                            text="경찰 주장자들의 동일 대상 조사 결과가 서로 다름",
                            source_event_id=event.id,
                        ))
            rivals = {
                claim.actor for claim in previous_claims
                if claim.role == role_claim and claim.actor != actor.id
            }
            for rival in rivals:
                for claimant in (actor.id, rival):
                    self._add_hook(game, ConversationHook(
                        round=game.round,
                        kind="role_conflict",
                        target=claimant,
                        subject=rival if claimant == actor.id else actor.id,
                        text=f"{role_claim} 역할 주장이 서로 충돌함",
                        source_event_id=event.id,
                    ))

            if role_claim == "police" and record.claimed_results:
                investigated_id = next(reversed(record.claimed_results))
                claimed_result = record.claimed_results[investigated_id]
                if claimed_result == "mafia" and any(
                    player.id == investigated_id and player.alive
                    for player in game.players
                ):
                    self._add_hook(game, ConversationHook(
                        round=game.round,
                        kind="investigation_defense",
                        target=investigated_id,
                        asker=actor.id,
                        subject=actor.id,
                        text=(
                            f"{self.player_name(game, actor.id)}가 경찰이라고 주장하며 "
                            f"{self.player_name(game, investigated_id)}를 마피아라고 발표함"
                        ),
                        source_event_id=event.id,
                    ))
        # "X가 경찰인 것 같다"처럼 공개 근거가 없는 역할 추론은 다음
        # 참가자가 과거 화제로 돌아가지 않고 그 연결 이유를 묻게 할 수 있도록 표시한다.
        for subject in game.players:
            if subject.id == actor.id or subject.name not in event.text:
                continue
            match = re.search(
                rf"{re.escape(subject.name)}(?:은|는|이|가)?.{{0,18}}"
                rf"(경찰|의사|시민|마피아).{{0,14}}(?:같|생각|보여|의심)",
                event.text,
            )
            if match:
                publicly_supported = any(
                    claim.actor == subject.id and claim.role == ROLE_LABELS[match.group(1)]
                    for claim in game.role_claim_records
                )
                if not publicly_supported:
                    event.metadata["unsupported_role_inference"] = {
                        "subject": subject.id,
                        "role": ROLE_LABELS[match.group(1)],
                    }
                break

        if (
            actor.last_dialogue_intent == "share_investigation"
            and actor.dialogue_target in actor.investigation_results
            and actor.dialogue_target not in actor.shared_investigation_results
        ):
            actor.shared_investigation_results.append(actor.dialogue_target)

        topic_key = self._topic_key(
            game,
            actor.id,
            target,
            is_question,
            self._is_vote_statement(event.text),
            role_claim,
        )
        event.metadata["topic_key"] = topic_key
        game.discussion_topic_counts[topic_key] = (
            game.discussion_topic_counts.get(topic_key, 0) + 1
        )
        self._refresh_conversation_state(game, target)
        agenda = game.conversation_state.get("agendas", {}).get(target, {}) if target else {}
        distinct_speakers = int(agenda.get("independent_speaker_count", 0))
        already_pressured = any(
            hook.kind == "pressure_response"
            and hook.round == game.round
            and hook.subject == target
            for hook in game.conversation_hooks
        )
        if target and distinct_speakers >= 3 and not already_pressured:
            self._add_hook(game, ConversationHook(
                round=game.round,
                kind="pressure_response",
                target=target,
                asker=event.actor,
                subject=target,
                text=(
                    f"서로 다른 {distinct_speakers}명이 {self.player_name(game, target)}을(를) 거론함. "
                    "핵심 의심 하나에만 답하고 이후에는 새 근거 없이 같은 압박을 반복하지 않음"
                ),
                source_event_id=event.id,
            ))
            self._refresh_conversation_state(game)

    def record_votes(self, game: GameState, votes: dict[str, str]) -> None:
        self._expire_hooks(game)
        counts = Counter(votes.values())
        if counts:
            crowded_target, count = counts.most_common(1)[0]
            if count >= 3:
                candidates = [
                    player for player in game.players
                    if player.alive and not player.is_human and player.id != crowded_target
                ]
                if candidates:
                    reviewer = min(candidates, key=lambda player: player.personality.conformity)
                    self._add_hook(game, ConversationHook(
                        round=game.round,
                        kind="bandwagon",
                        target=reviewer.id,
                        subject=crowded_target,
                        text=f"{self.player_name(game, crowded_target)}에게 {count}표가 몰린 근거를 재검토",
                    ))
        self._refresh_conversation_state(game)

    def capture_day_ledger(self, game: GameState) -> None:
        """Persist decision-relevant day facts before transient state is reset."""
        day_events = [event for event in game.events if event.round == game.round]
        confirmed_kinds = {
            "nomination_result", "nomination_runoff", "execution_vote_result",
            "elimination", "execution_skipped",
        }
        confirmed = [
            {"event_id": event.id, "kind": event.kind, "text": event.text}
            for event in day_events
            if event.kind in confirmed_kinds
        ][-6:]
        last_positions: dict[str, PublicEvent] = {}
        declared_votes: dict[str, str] = {}
        for event in day_events:
            if not event.actor or event.kind not in {
                "speech", "reaction", "rebuttal", "final_statement", "candidate_defense"
            }:
                continue
            last_positions[event.actor] = event
            target = event.metadata.get("suspicion_target") or event.target
            if target and self._is_vote_statement(event.text):
                declared_votes[event.actor] = target
        positions = []
        for player_id, event in last_positions.items():
            target = event.metadata.get("suspicion_target") or event.target
            statement = re.sub(r"^[^:]{1,24}:\s*", "", event.text).strip()
            positions.append({
                "player_id": player_id,
                "event_id": event.id,
                "speech_act": str(event.metadata.get("speech_act", "observe")),
                "target": target,
                "reason": statement[:180],
            })
        actual_votes = dict(game.nomination_votes or game.last_votes)
        mismatches = [
            {
                "player_id": player_id,
                "declared": declared,
                "actual": actual_votes[player_id],
            }
            for player_id, declared in declared_votes.items()
            if player_id in actual_votes and actual_votes[player_id] != declared
        ]
        role_claims = [
            {
                "actor": claim.actor,
                "role": claim.role,
                "source_event_id": claim.source_event_id,
                "claimed_results": dict(claim.claimed_results),
            }
            for claim in game.role_claim_records
            if claim.round == game.round
        ]
        open_issues = [
            {
                "kind": hook.kind,
                "target": hook.target,
                "subject": hook.subject,
                "asker": hook.asker,
                "source_event_id": hook.source_event_id,
                "text": hook.text[:160],
            }
            for hook in game.conversation_hooks
            if hook.round == game.round and not hook.resolved and hook.priority >= 2.5
        ][-8:]
        ledger = {
            "round": game.round,
            "confirmed": confirmed,
            "positions": positions,
            "declared_votes": declared_votes,
            "actual_votes": actual_votes,
            "vote_mismatches": mismatches,
            "role_claims": role_claims,
            "open_issues": open_issues,
            "survivors_at_close": [player.id for player in game.players if player.alive],
        }
        game.day_ledgers = [
            previous for previous in game.day_ledgers
            if int(previous.get("round", 0)) != game.round
        ]
        game.day_ledgers.append(ledger)
        game.day_ledgers = game.day_ledgers[-4:]

    def update_mafia_plan(self, game: GameState) -> None:
        if game.mafia_team_plan.get("round") == game.round:
            return
        mafias = [p for p in game.players if p.alive and p.role == Role.MAFIA]
        candidates = [p for p in game.players if p.alive and p.role != Role.MAFIA]
        if not mafias or not candidates:
            game.mafia_team_plan = {}
            return
        scores = {
            target.id: (
                sum(mafia.suspicion.get(target.id, 0.5) for mafia in mafias) / len(mafias)
                + target.personality.persuasiveness * 0.14
                + target.personality.analytical * 0.08
            )
            for target in candidates
        }
        rng = random.Random(f"{game.seed}:{game.round}:mafia-dialogue-plan")
        ranked_targets = sorted(
            candidates,
            key=lambda target: scores[target.id] + rng.random() * 0.12,
            reverse=True,
        )
        preferred = ranked_targets[0]
        secondary = ranked_targets[1] if len(ranked_targets) > 1 else preferred
        fake_claimant = max(mafias, key=lambda player: player.personality.deceptiveness)
        previous_plan = dict(game.mafia_team_plan)
        previous_covers = previous_plan.get("cover_stories", {})
        previous_fake_cover = previous_covers.get(fake_claimant.id, {}).get("cover_role")
        fake_cover_role = (
            previous_fake_cover
            if previous_fake_cover in {"police", "doctor"}
            else rng.choice(["police", "doctor"])
        )
        pressured_allies = {
            mafia.id: sum(
                1 for target in game.declared_vote_intentions.values()
                if target == mafia.id
            )
            for mafia in mafias
        }
        public_police_claimants = [
            claim.actor for claim in game.role_claim_records
            if claim.role == "police"
            and any(player.id == claim.actor and player.alive for player in game.players)
        ]
        cover_stories: dict[str, dict] = {}
        ordered_mafias = sorted(mafias, key=lambda item: item.id)
        public_postures = {
            mafia.id: ("direct_pressure" if index == 0 else "alternative_pressure")
            for index, mafia in enumerate(ordered_mafias)
        }
        for index, mafia in enumerate(ordered_mafias):
            previous_cover = dict(previous_covers.get(mafia.id, {}))
            public_claims = [
                claim for claim in game.role_claim_records
                if claim.actor == mafia.id
            ]
            last_claim = public_claims[-1] if public_claims else None
            cover_stories[mafia.id] = {
                "cover_role": (
                    last_claim.role if last_claim else previous_cover.get("cover_role")
                    or (fake_cover_role if mafia.id == fake_claimant.id else "citizen")
                ),
                "claimed_results": (
                    dict(last_claim.claimed_results)
                    if last_claim else dict(previous_cover.get("claimed_results", {}))
                ),
                "public_anchor": previous_cover.get("public_anchor") or candidates[index % len(candidates)].id,
                "pressure_target": preferred.id,
                "ally_posture": (
                    "distance"
                    if mafia.strategy.sacrifice_willingness >= 0.5
                    else "indirect_support"
                ),
            }
            mafia.narrative.cover_role = cover_stories[mafia.id]["cover_role"]
            mafia.narrative.cover_results = dict(cover_stories[mafia.id]["claimed_results"])
        history = list(previous_plan.get("history", []))
        if previous_plan.get("round"):
            history.append({
                "round": previous_plan.get("round"),
                "preferred_day_target": previous_plan.get("preferred_day_target"),
                "ally_defense": previous_plan.get("ally_defense"),
            })
        game.mafia_team_plan = {
            "round": game.round,
            "preferred_day_target": preferred.id,
            "secondary_day_target": secondary.id,
            "public_postures": public_postures,
            "fake_claim_owner": fake_claimant.id,
            "ally_defense": (
                "distance" if max(pressured_allies.values(), default=0) >= 2 else "indirect"
            ),
            "pressured_allies": pressured_allies,
            "public_police_claimants": public_police_claimants,
            "night_priority": public_police_claimants[-1] if public_police_claimants else preferred.id,
            "cover_stories": cover_stories,
            "history": history[-4:],
            "claim_story": {
                "owner": fake_claimant.id,
                "role": fake_cover_role,
                "revealed": bool(fake_claimant.role_claim),
                "results": dict(cover_stories[fake_claimant.id]["claimed_results"]),
            },
        }

    def _progress_target(
        self,
        game: GameState,
        actor: Player,
        current_speeches: list[PublicEvent],
    ) -> str | None:
        """Pick a grounded temporary suspect so discussion can advance."""
        spoken_ids = {
            event.actor for event in current_speeches
            if event.actor and (
                event.metadata.get("grounding_version") == 1
                or event.actor == game.human_player_id
            )
        }
        valid_ids = {
            player.id for player in game.players
            if player.alive and player.id != actor.id and player.id in spoken_ids
        }
        if not valid_ids:
            return None

        target_counts = Counter(
            event.metadata.get("suspicion_target") or event.target
            for event in current_speeches
            if event.metadata.get("speech_act") in {
                "accuse", "challenge", "redirect", "commit_vote"
            }
            and (event.metadata.get("suspicion_target") or event.target) in valid_ids
        )

        def spread_if_crowded(preferred: str) -> str:
            if (
                target_counts.get(preferred, 0) < 2
                or actor.narrative.primary_suspect == preferred
                or game.declared_vote_intentions.get(actor.id) == preferred
            ):
                return preferred
            alternatives = [
                player_id for player_id in valid_ids
                if target_counts.get(player_id, 0) < target_counts.get(preferred, 0)
            ]
            if not alternatives:
                return preferred
            return max(
                alternatives,
                key=lambda player_id: (
                    actor.belief_state.get(player_id).mafia_probability
                    if actor.belief_state.get(player_id) else actor.suspicion.get(player_id, 0.5),
                    -target_counts.get(player_id, 0),
                    player_id,
                ),
            )

        if actor.role == Role.POLICE:
            known_mafia = next(
                (
                    player_id for player_id, result in actor.investigation_results.items()
                    if result == Role.MAFIA.value and player_id in valid_ids
                ),
                None,
            )
            if known_mafia:
                return known_mafia

        if actor.role == Role.MAFIA:
            self.update_mafia_plan(game)
            for key in ("preferred_day_target", "secondary_day_target"):
                target = game.mafia_team_plan.get(key)
                if target in valid_ids:
                    return target

        for target in (
            game.declared_vote_intentions.get(actor.id),
            actor.narrative.primary_suspect,
        ):
            if target in valid_ids:
                return target

        beliefs = [
            belief for belief in actor.belief_state.values()
            if belief.player_id in valid_ids
        ]
        if beliefs:
            preferred = max(
                beliefs,
                key=lambda belief: (
                    belief.mafia_probability,
                    belief.confidence,
                ),
            ).player_id
            return spread_if_crowded(preferred)

        for target in (
            game.conversation_state.get("active_focus"),
            game.conversation_state.get("alternative_focus"),
        ):
            if target in valid_ids:
                return spread_if_crowded(target)

        preferred = min(
            valid_ids,
            key=lambda player_id: (
                actor.trust.get(player_id, 0.5),
                actor.suspicion.get(player_id, 0.5) * -1,
                player_id,
            ),
        )
        return spread_if_crowded(preferred)

    @staticmethod
    def _committed_today(game: GameState, actor: Player) -> bool:
        return any(
            event.round == game.round
            and event.actor == actor.id
            and event.metadata.get("speech_act") == "commit_vote"
            for event in game.events
        )

    def vote_change_evidence(
        self,
        game: GameState,
        actor_id: str,
        previous_target: str,
        new_target: str,
    ) -> PublicEvent | None:
        """Return a public event that can legitimately justify a vote switch."""
        commitment_index = -1
        for index, event in enumerate(game.events):
            target = event.metadata.get("suspicion_target") or event.target
            if (
                event.round == game.round
                and event.actor == actor_id
                and target == previous_target
                and self._is_vote_statement(event.text)
            ):
                commitment_index = index
        if commitment_index < 0:
            return None
        for event in game.events[commitment_index + 1:]:
            if event.round != game.round or event.actor in {None, actor_id}:
                continue
            event_target = event.metadata.get("suspicion_target") or event.target
            if (
                event.metadata.get("public_role_claim")
                or event.metadata.get("speech_act") in {
                    "reveal_role", "admit_error", "withdraw"
                }
                or event.actor in {previous_target, new_target}
                or event_target in {actor_id, previous_target, new_target}
            ):
                return event
        return None

    def plan_for(self, game: GameState, actor: Player, phase_kind: str) -> dict[str, str | bool | None]:
        self._expire_hooks(game)
        pending = [
            hook for hook in game.conversation_hooks
            if not hook.resolved and hook.target == actor.id
        ]
        if pending:
            hook = max(
                pending,
                key=lambda item: (item.priority, item.round, item.id),
            )
            subject_name = self.player_name(game, hook.subject)
            asker_name = self.player_name(game, hook.asker)
            evade_rng = random.Random(f"{game.seed}:{game.round}:{actor.id}:{hook.id}:evade")
            can_evade = hook.evasions < 2 and actor.evasion_count < 2
            if (
                hook.kind == "question"
                and hook.evasions == 0
                and actor.silence_count == 0
                and evade_rng.random() < 0.14
            ):
                return {
                    "intent": "silence",
                    "target": hook.asker,
                    "hook_id": hook.id,
                    "instruction": "직접 질문에 바로 답하지 않고 다른 발언을 잠시 듣는다. 다음 기회에는 답해야 한다.",
                    "silence": True,
                }
            if hook.kind == "question" and can_evade and evade_rng.random() < (
                0.38 if actor.role == Role.MAFIA else 0.10
                ):
                return {
                    "intent": "evade",
                    "target": hook.asker,
                    "hook_id": hook.id,
                    "instruction": f"{asker_name}의 질문에 바로 단정하지 말고 짧게 일부만 답하거나 근거를 되물어라.",
                    "silence": False,
                }
            instructions = {
                "question": f"{asker_name}가 한 질문에 먼저 구체적으로 답하라: {hook.text}",
                "changed_position": f"왜 판단을 바꿨는지 새로 확인한 근거를 설명하라: {hook.text}",
                "role_conflict": f"{subject_name}와 역할 주장이 충돌한다. 날짜와 공개 정보를 근거로 상대 주장을 검증하라.",
                "role_counterclaim": (
                    f"{subject_name}가 자신의 실제 역할을 주장했다. 공개 위험을 감수하고 "
                    "자신이 진짜 역할 보유자임을 짧고 분명하게 밝히되 비공개 결과를 지어내지 마라."
                ),
                "bandwagon": f"{subject_name}에게 표가 몰린 과정에서 최초 근거와 따라간 사람을 구분해 재검토하라.",
                "direct_address": f"{asker_name}가 자신을 직접 지목했다. 방금 말의 핵심에 짧게 답하고 필요하면 근거를 되물어라.",
                "claim_contradiction": "자신의 이전 역할 또는 조사 주장과 달라진 부분을 날짜 순서대로 설명하라.",
                "investigation_conflict": f"{subject_name}의 조사 결과와 자신의 주장이 충돌한다. 조사 날짜와 대상을 분명하게 다시 말하라.",
                "police_disclosure": (
                    f"경찰임을 공개하고 {hook.text}라고 정확하게 발표하라. "
                    "결과를 바꾸거나 다른 대상을 덧붙이지 마라."
                ),
                "investigation_defense": (
                    f"{hook.text}. 이것은 확정 판정이 아니라 {subject_name}의 경찰 주장이다. "
                    "자신은 마피아가 아니라고 즉시 반박하고, 상대가 진짜 경찰인지 따져라."
                ),
                "police_skeptic": (
                    f"{hook.text}. 조사 대상의 태도를 평가하지 말고, 경찰 주장자의 공개 시점·"
                    "기존 주장·맞경찰 가능성 중 하나를 들어 진짜 경찰인지 의심하라."
                ),
                "police_conditional": (
                    f"{hook.text}. 확정 사실로 부르지 말고 '경찰 주장이 맞다면'이라는 조건을 붙여 "
                    "현재 판단이나 투표 의향이 어떻게 달라지는지 말하라."
                ),
                "pressure_response": (
                    "여러 사람이 자신을 같은 방향으로 보고 있다. 진행을 맡지 말고, "
                    "가장 구체적인 의심 하나에 답한 뒤 성급한 몰이라고 짧게 맞서라."
                ),
                "clarify_role_inference": (
                    f"{asker_name}가 {subject_name}의 역할을 추측했지만 공개 근거가 연결되지 않았다. "
                    "이전 화제로 돌아가지 말고 왜 그렇게 생각했는지 짧게 한 번만 물어라."
                ),
            }
            intents = {
                "question": "answer",
                "changed_position": "explain_change",
                "role_conflict": "challenge_claim",
                "role_counterclaim": "counterclaim_role",
                "bandwagon": "counter_bandwagon",
                "direct_address": "respond",
                "claim_contradiction": "explain_claim",
                "investigation_conflict": "challenge_claim",
                "police_disclosure": "share_investigation",
                "investigation_defense": "deny_investigation",
                "police_skeptic": "question_police",
                "police_conditional": "weigh_police",
                "pressure_response": "respond_pressure",
                "clarify_role_inference": "clarify_role_inference",
            }
            return {
                "intent": intents.get(hook.kind, "respond"),
                "target": hook.asker or hook.subject,
                "hook_id": hook.id,
                "instruction": instructions.get(hook.kind, hook.text),
                "silence": False,
            }

        current_speeches = [
            event for event in game.events
            if event.round == game.round
            and event.kind in {"speech", "reaction", "rebuttal", "final_statement", "candidate_defense"}
        ]
        reaction_assignments = game.conversation_state.get(
            "role_claim_reaction_assignments", {}
        )
        latest_claim = next(
            (
                claim for claim in reversed(game.role_claim_records)
                if claim.round == game.round
                and claim.actor != actor.id
                and actor.id in reaction_assignments.get(claim.source_event_id, {})
                and any(
                    player.id == claim.actor and player.alive
                    for player in game.players
                )
            ),
            None,
        )
        if (
            latest_claim
            and phase_kind in {"speech", "rebuttal"}
            and not any(
                event.round == game.round
                and event.actor == actor.id
                and event.target == latest_claim.actor
                and event.metadata.get("dialogue_intent") in {
                    "role_claim_skeptic", "role_claim_conditional"
                }
                for event in game.events
            )
        ):
            role_name = {"police": "경찰", "doctor": "의사", "citizen": "시민"}.get(
                latest_claim.role,
                latest_claim.role,
            )
            reaction_kind = reaction_assignments[latest_claim.source_event_id][actor.id]
            return {
                "intent": (
                    "role_claim_skeptic"
                    if reaction_kind == "skeptic"
                    else "role_claim_conditional"
                ),
                "target": latest_claim.actor,
                "hook_id": latest_claim.source_event_id,
                "instruction": (
                    f"{self.player_name(game, latest_claim.actor)}의 {role_name} 주장에 대해 "
                    + (
                        "사칭 가능성을 제기하되 그 사람이 마피아라고 곧바로 확정하지 마라."
                        if reaction_kind == "skeptic" else
                        "맞다면 중요한 정보라고 조건부로 받아들이되 진짜 역할로 확정하지 마라."
                    )
                ),
                "silence": False,
            }
        if (
            game.round == 1
            and phase_kind == "speech"
            and len(current_speeches) < 3
            and not game.declared_vote_intentions
        ):
            opening_instructions = {
                "consistency": "첫날이라 기록이 없다. 특정인을 캐묻지 말고 일단 서로의 말을 들어보겠다고 짧게 말하라.",
                "cautious_reveal": "아직 판단할 정보가 없다는 점을 편하게 인정하고, 조용히 대화를 들어보겠다고 말하라.",
                "independent": "첫 분위기에 휩쓸리지 않겠다는 태도만 짧게 밝히고 누구도 지목하지 마라.",
                "interrogator": "지금은 근거가 없으므로 질문으로 몰아붙이지 말고, 자신도 아직 판단이 없다고 짧게 말하라.",
                "late_game": "성급히 정하지 않고 조금 듣겠다는 짧은 한마디만 하라.",
                "relationship": "긴장을 조금 풀어주는 자연스러운 첫마디를 하고 특정인을 의심하지 마라.",
                "evidence": "첫날 첫 발언에는 확인할 기록이 없다는 사실만 말하고 기준이나 순서를 캐묻지 마라.",
                "adaptive": "초반부터 한 사람에게 몰리지 말자는 짧은 경고만 하고 이름을 거론하지 마라.",
            }
            return {
                "intent": "opening",
                "target": None,
                "hook_id": None,
                "instruction": opening_instructions.get(
                    actor.strategy.key,
                    "아직 정보가 없으니 자신의 판단을 보류한다는 첫마디만 하라.",
                ),
                "silence": False,
            }

        if (
            game.round >= 2
            and phase_kind == "speech"
            and len(current_speeches) < 4
            and not any(event.actor == actor.id for event in current_speeches)
        ):
            living_ids = {
                player.id for player in game.players
                if player.alive and player.id != actor.id
            }
            previous_target = (
                actor.narrative.primary_suspect or actor.narrative.intended_vote
            )
            if previous_target not in living_ids:
                previous_target = None
            assigned_move = game.conversation_state.get("move_assignments", {}).get(actor.id)
            bridge_instructions = {
                "maintain": "어제의 주 의심을 유지한다면 오늘 아침 사건 뒤에도 남는 이유 하나를 말하라.",
                "reconsider": "어제 판단에서 약했던 부분을 인정하고 오늘 바꿀지 말지 분명히 말하라.",
                "compare": "어제 보던 두 후보가 있다면 둘 중 지금 더 의심되는 사람과 이유 하나를 말하라.",
                "role_check": "전날 역할 주장이 있다면 믿는지 사칭으로 보는지 오늘 사건과 연결해 말하라.",
                "new_candidate": "전날 한 사람에게만 몰렸다면 다른 생존 후보 한 명도 검토하라.",
                "vote_consistency": "전날 말과 실제 투표가 달랐던 사람이 있다면 그 차이를 오늘 판단에 반영하라.",
                "defend": "어제 자신이나 다른 사람에게 쏠린 의심 중 근거가 약했던 하나를 짧게 반박하라.",
            }
            return {
                "intent": "day_bridge",
                "target": previous_target,
                "hook_id": None,
                "instruction": (
                    "새 게임처럼 시작하지 마라. D번호 전날 결산 한 가지와 오늘 아침 변화를 반드시 연결하고, "
                    "끝난 질문을 다시 이어가지 마라. "
                    + bridge_instructions.get(
                        assigned_move,
                        "어제의 마지막 판단을 유지할지 바꿀지 쉬운 말로 분명하게 말하라.",
                    )
                ),
                "silence": False,
            }

        progress_target = self._progress_target(game, actor, current_speeches)
        early_agendas = game.conversation_state.get("agendas", {})
        most_repeated_agenda = max(
            early_agendas.values(),
            key=lambda agenda: int(agenda.get("mention_count", 0)),
            default={},
        )
        needs_topic_shift = bool(
            int(most_repeated_agenda.get("mention_count", 0)) >= 3
            and float(game.conversation_state.get("recent_target_concentration", 0.0)) >= 0.5
            and not (
                set(most_repeated_agenda.get("issue_kinds", []))
                & {"role_claim", "vote_focus"}
            )
        )
        # 첫 세 명이 분위기를 연 뒤에는 최소한 임시 마피아 후보를 만든다.
        # 확신이 낮다는 이유만으로 하루 종일 관찰 발언에 머물지 않는다.
        if (
            phase_kind == "speech"
            and len(current_speeches) >= 3
            and progress_target
            and not needs_topic_shift
            and not any(
                event.actor == actor.id
                and event.metadata.get("speech_act") in {
                    "accuse", "challenge", "redirect", "commit_vote"
                }
                for event in current_speeches
            )
        ):
            return {
                "intent": "form_suspect",
                "target": progress_target,
                "hook_id": None,
                "instruction": (
                    f"확신이 낮아도 지금까지 나온 말만 기준으로 {self.player_name(game, progress_target)}가 "
                    "현재 가장 마피아 같다고 직접 말하라. 이유는 실제 공개 발언 하나만 붙이고, "
                    "새 정보가 나오면 바뀔 수 있다는 여지는 남겨라."
                ),
                "silence": False,
            }

        # 반론 단계는 의견 수집이 아니라 투표 선택을 좁히는 단계다.
        comparison_ids = [
            target for target in (
                actor.narrative.primary_suspect,
                actor.narrative.secondary_suspect,
            )
            if target
            and target != actor.id
            and any(player.id == target and player.alive for player in game.players)
        ]
        if (
            phase_kind == "rebuttal"
            and len(set(comparison_ids)) == 2
            and not self._committed_today(game, actor)
            and not any(
                event.round == game.round
                and event.actor == actor.id
                and event.metadata.get("dialogue_intent") == "compare_candidates"
                for event in game.events
            )
        ):
            primary, secondary = comparison_ids
            return {
                "intent": "compare_candidates",
                "target": primary,
                "hook_id": None,
                "instruction": (
                    f"{self.player_name(game, primary)}와 {self.player_name(game, secondary)} 둘을 비교해 "
                    "지금 더 처형해야 할 사람을 한 명 고르라. 같은 말을 되풀이하지 말고, 둘의 차이 한 가지만 쉬운 말로 말하라."
                ),
                "silence": False,
            }
        if (
            phase_kind == "rebuttal"
            and progress_target
            and not self._committed_today(game, actor)
        ):
            return {
                "intent": "commit_execution",
                "target": progress_target,
                "hook_id": None,
                "instruction": (
                    f"보류하지 말고 현재 선택으로는 {self.player_name(game, progress_target)}를 "
                    "오늘 처형 후보로 보겠다고 말하라. 확신이 낮다면 그 사실은 인정하되, "
                    "반드시 한 명을 선택하고 이유 하나를 붙여라."
                ),
                "silence": False,
            }

        agendas = game.conversation_state.get("agendas", {})
        shifted_targets = set(game.conversation_state.get("shifted_targets", []))
        saturated_id, saturated_agenda = max(
            agendas.items(),
            key=lambda item: int(item[1].get("mention_count", 0)),
            default=(None, {}),
        )
        saturated_count = int(saturated_agenda.get("mention_count", 0))
        concentration = float(game.conversation_state.get("recent_target_concentration", 0.0))
        high_value_issue = bool(
            set(saturated_agenda.get("issue_kinds", []))
            & {"role_claim", "vote_focus"}
        )
        if (
            saturated_id
            and saturated_count >= 3
            and concentration >= 0.5
            and saturated_id not in shifted_targets
            and not high_value_issue
            and phase_kind != "final_statement"
        ):
            saturated_player = next(
                (player for player in game.players if player.id == saturated_id and player.alive),
                None,
            )
            saturated_name = saturated_player.name if saturated_player else "같은 쟁점"
            alternatives = [
                player for player in game.players
                if player.alive and player.id not in {actor.id, saturated_id}
                and any(event.actor == player.id for event in current_speeches)
            ]
            alternative = min(
                alternatives,
                key=lambda player: actor.trust.get(player.id, 0.5),
                default=None,
            )
            game.conversation_state["shifted_targets"] = sorted({*shifted_targets, saturated_id})
            strategy_moves = {
                "consistency": "같은 말의 순서를 다시 해석하지 말고 실제로 달라진 발언이 있는지 없으면 없다고 정리하라.",
                "cautious_reveal": "그 쟁점만으로 몰아가기 이르다고 선을 긋고 판단을 유보하라.",
                "independent": f"{saturated_name}에게 몰린 시선에 명시적으로 반대하고 다른 가능성을 한 가지 제시하라.",
                "interrogator": "이미 나온 질문을 반복하지 말고 자신이 실제로 걸린 다른 발언 하나만 짚어라.",
                "late_game": "같은 얘기가 반복된다고 짧게 지적하고 새 정보가 나올 때까지 말을 아껴라.",
                "relationship": f"{saturated_name}의 말을 한 번 편들거나 오해일 가능성을 제시해 대립 구도를 만들어라.",
                "evidence": "사실로 확인된 내용과 참가자들의 추측을 분리해서 한 문장으로 정리하라.",
                "adaptive": "현재 반복되는 해석과 다른 자신의 의심이나 유보를 한 문장으로 말하라.",
            }
            return {
                "intent": "shift_topic",
                "target": alternative.id if alternative else None,
                "hook_id": None,
                "instruction": (
                    f"최근 대화가 {saturated_name} 관련 같은 쟁점을 반복하고 있다. "
                    f"{strategy_moves.get(actor.strategy.key, '같은 내용을 되풀이하지 말고 자신의 다른 해석을 말하라.')}"
                ),
                "silence": False,
            }

        if actor.role == Role.MAFIA and phase_kind != "final_statement":
            self.update_mafia_plan(game)
            mafia_plan_spoken = set(game.conversation_state.get("mafia_plan_spoken", []))
            target = game.mafia_team_plan.get("preferred_day_target")
            secondary_target = game.mafia_team_plan.get("secondary_day_target")
            spoken_target_ids = {
                event.actor for event in current_speeches if event.actor
            }
            if target not in spoken_target_ids:
                target = None
            if secondary_target not in spoken_target_ids:
                secondary_target = None
            posture = game.mafia_team_plan.get("public_postures", {}).get(
                actor.id, "direct_pressure"
            )
            claimant = game.mafia_team_plan.get("fake_claim_owner")
            pressure = sum(1 for chosen in game.declared_vote_intentions.values() if chosen == actor.id)
            role_threat = any(
                claim.role == "police"
                and any(
                    target_id in {player.id for player in game.players if player.role == Role.MAFIA}
                    and result == Role.MAFIA.value
                    for target_id, result in claim.claimed_results.items()
                )
                for claim in game.role_claim_records
                if claim.round == game.round
            )
            bluff_rng = random.Random(
                f"{game.seed}:{game.round}:{actor.id}:strategic-role-bluff"
            )
            proactive_bluff = (
                game.round >= 2
                and bluff_rng.random() < min(0.42, 0.12 + game.round * 0.08)
            )
            if (
                claimant == actor.id
                and not actor.role_claim
                and (pressure >= 2 or role_threat or proactive_bluff)
            ):
                cover_role = game.mafia_team_plan.get("claim_story", {}).get("role", "police")
                role_label = "경찰" if cover_role == "police" else "의사"
                return {
                    "intent": "bluff",
                    "target": target,
                    "hook_id": None,
                    "instruction": (
                        f"처형 압박을 피하기 위해 {role_label}이라고 짧게 사칭하라. "
                        "이미 공개한 위장 이야기와 모순되지 말고 확정되지 않은 세부 정보는 늘리지 마라."
                    ),
                    "silence": False,
                }
            if actor.id not in mafia_plan_spoken and posture == "alternative_pressure" and secondary_target:
                game.conversation_state["mafia_plan_spoken"] = sorted({*mafia_plan_spoken, actor.id})
                return {
                    "intent": "redirect",
                    "target": secondary_target,
                    "hook_id": None,
                    "instruction": (
                        f"동료와 같은 사람을 반복해서 몰지 말고 {self.player_name(game, secondary_target)}의 "
                        "공개 발언에서 별개의 의심 하나를 제시하라."
                    ),
                    "silence": False,
                }
            if actor.id not in mafia_plan_spoken and target:
                game.conversation_state["mafia_plan_spoken"] = sorted({*mafia_plan_spoken, actor.id})
                return {
                    "intent": "redirect",
                    "target": target,
                    "hook_id": None,
                    "instruction": f"동료를 직접 감싸지 말고 {self.player_name(game, target)}의 공개 발언에서 자신이 실제로 의심한 빈틈 하나를 말하라.",
                    "silence": False,
                }

        # 역할 공개는 기계적으로 매일 하지 않는다. 다만 압박을 받거나 2일차
        # 이후 논쟁이 커지면 시민·의사도 자신의 생존을 위해 실제 역할을 주장할
        # 수 있어야 역할 사칭과 맞반론이 발생한다.
        own_agenda = game.conversation_state.get("agendas", {}).get(actor.id, {})
        pressure_count = int(own_agenda.get("independent_speaker_count", 0))
        already_claimed = bool(actor.role_claim)
        claim_rng = random.Random(
            f"{game.seed}:{game.round}:{phase_kind}:{actor.id}:role-assertion"
        )
        if phase_kind in {"speech", "rebuttal"} and not already_claimed:
            if actor.role == Role.DOCTOR:
                competing_doctor = any(
                    claim.role == "doctor" and claim.actor != actor.id
                    and any(player.id == claim.actor and player.alive for player in game.players)
                    for claim in game.role_claim_records
                )
                reveal_chance = (
                    0.10
                    + pressure_count * 0.22
                    + (0.22 if game.round >= 2 else 0.0)
                    + (0.52 if competing_doctor else 0.0)
                    + (1.0 - actor.personality.risk_aversion) * 0.18
                )
                if claim_rng.random() < min(0.72, reveal_chance):
                    return {
                        "intent": "claim_role",
                        "target": None,
                        "hook_id": None,
                        "instruction": (
                            "자신이 의사라고 공개하되 보호 성공 여부나 보호 대상을 지어내지 마라. "
                            "왜 지금 공개하는지와 자신을 처형하면 안 되는 이유를 자연스럽게 말하라."
                        ),
                        "silence": False,
                    }
            elif actor.role == Role.CITIZEN and (
                pressure_count >= 2 or (game.round >= 2 and phase_kind == "rebuttal")
            ):
                reveal_chance = 0.24 + pressure_count * 0.13
                if claim_rng.random() < min(0.66, reveal_chance):
                    return {
                        "intent": "claim_role",
                        "target": None,
                        "hook_id": None,
                        "instruction": (
                            "자신은 특별한 정보가 없는 시민이라고 주장하고, 그래서 무엇을 근거로 "
                            "누구를 의심하는지 또는 왜 현재 의심이 부당한지 한 가지를 덧붙여라."
                        ),
                        "silence": False,
                    }
        recently_spoke = actor.last_spoke_event_index >= max(0, len(game.events) - 4)
        silence_rng = random.Random(f"{game.seed}:{game.round}:{phase_kind}:{actor.id}:silence")
        if (
            phase_kind != "final_statement"
            and recently_spoke
            and actor.silence_count < 1
            and silence_rng.random() > actor.personality.talkativeness
        ):
            return {
                "intent": "silence",
                "target": None,
                "hook_id": None,
                "instruction": "새로운 근거가 없으므로 이번에는 반복 발언을 하지 않는다.",
                "silence": True,
            }

        actor.silence_count = 0
        grounded_speakers = {
            event.actor for event in current_speeches
            if event.actor
            and (
                event.metadata.get("grounding_version") == 1
                or event.actor == game.human_player_id
            )
        }
        belief_candidates = [
            entry for entry in actor.belief_state.values()
            if entry.player_id in grounded_speakers
            and any(player.id == entry.player_id and player.alive for player in game.players)
        ]
        strongest_belief = max(
            belief_candidates,
            key=lambda entry: entry.mafia_probability * max(0.1, entry.confidence),
            default=None,
        )
        if phase_kind == "final_statement":
            declared_target = game.declared_vote_intentions.get(actor.id)
            declared_alive = any(
                player.id == declared_target and player.alive and player.id != actor.id
                for player in game.players
            )
            proposed_target = strongest_belief.player_id if strongest_belief else progress_target
            change_evidence = (
                self.vote_change_evidence(
                    game, actor.id, declared_target, proposed_target
                )
                if declared_alive and proposed_target and proposed_target != declared_target
                else None
            )
            final_target = (
                proposed_target
                if not declared_alive or change_evidence
                else declared_target
            )
            return {
                "intent": "commit_vote_change" if change_evidence else "commit_vote",
                "target": final_target,
                "hook_id": change_evidence.id if change_evidence else None,
                "instruction": (
                    (
                        f"새로 나온 사건 때문에 기존 표를 {self.player_name(game, final_target)} 쪽으로 바꾼다고 "
                        "먼저 인정하고, 그 사건 하나만 이유로 말하라. "
                        if change_evidence else
                        "새로운 근거가 없으므로 이미 공개한 투표 의향을 유지하라. "
                    )
                    + "대상과 이유 하나만 짧게 확정하고 여러 사람을 동시에 거론하지 마라."
                ),
                "silence": False,
            }
        living_ids = {player.id for player in game.players if player.alive and player.id != actor.id}
        focus = game.conversation_state.get("active_focus")
        if focus not in living_ids:
            focus = None
        alternative_focus = game.conversation_state.get("alternative_focus")
        if alternative_focus not in living_ids or alternative_focus == focus:
            alternative_focus = None
        candidates: list[tuple[float, str, str | None, str]] = []
        assigned_move = game.conversation_state.get("move_assignments", {}).get(actor.id)
        if strongest_belief and strongest_belief.confidence >= 0.30:
            target = strongest_belief.player_id
            candidates.append((
                0.40 + strongest_belief.confidence * 0.55
                + max(0.0, strongest_belief.mafia_probability - 0.5),
                "accuse" if strongest_belief.mafia_probability >= 0.56 else "support",
                target,
                (
                    f"{self.player_name(game, target)}에 대한 기존 입장을 실제 근거 하나와 연결해 말하라. "
                    "사실과 개인적인 해석을 분리하고, 입장이 바뀌었다면 그 이유를 인정하라."
                ),
            ))
        if focus:
            focus_penalty = max(0.0, concentration - 0.42) * 0.9
            candidates.extend([
                (
                    0.25 + actor.personality.analytical * 0.50 - focus_penalty,
                    "question",
                    focus,
                    "최근 실제 발언에서 아직 답하지 않은 내용 하나만 짧게 물어라.",
                ),
                (
                    0.20 + actor.cognitive_bias.contrarianism * 0.58 - focus_penalty * 0.45,
                    "challenge",
                    focus,
                    "현재 다수 해석에 바로 동조하지 말고 확인된 사실 하나를 기준으로 짧게 반대하라.",
                ),
                (
                    0.18 + (1.0 - actor.personality.aggressiveness) * 0.45 - focus_penalty * 0.35,
                    "support",
                    focus,
                    "한쪽으로 몰린 사람의 말에서 타당한 부분 하나를 짚어 성급한 몰이를 제지하라.",
                ),
                (
                    0.12 + actor.personality.aggressiveness * 0.62 - focus_penalty,
                    "provoke",
                    focus,
                    "확인된 쟁점을 벗어나지 않는 선에서 상대에게 짧고 직접적으로 따져라. 진행자처럼 해명을 주문하지 마라.",
                ),
            ])
        if alternative_focus:
            candidates.append((
                0.30 + actor.cognitive_bias.contrarianism * 0.42 + concentration * 0.22,
                "redirect",
                alternative_focus,
                (
                    f"{self.player_name(game, alternative_focus)}의 실제 발언에서 자신이 걸린 부분 하나를 말하라. "
                    f"{self.player_name(game, focus)} 관련 토론을 정리하거나 다른 사람에게 지시하지 마라."
                ),
            ))
        attacked = next(
            (
                item.counterpart_id for item in reversed(actor.relationship_events)
                if item.counterpart_id in living_ids
                and item.kind in {"challenged_me", "voted_against_me"}
            ),
            None,
        )
        if attacked:
            candidates.append((
                0.20 + actor.cognitive_bias.retaliation * 0.65,
                "defend",
                attacked,
                f"{self.player_name(game, attacked)}가 자신을 지목한 실제 사건에 반응하되, 감정과 사실을 섞어 확정적으로 말하지 마라.",
            ))
        if actor.narrative.admitted_mistakes:
            candidates.append((
                0.18 + actor.cognitive_bias.post_mistake_caution * 0.70,
                "admit_error",
                None,
                "이전 처형 판단이 틀렸음을 짧게 인정하고 이번에는 무엇을 다르게 볼지만 말하라.",
            ))
        candidates.append((
            0.28 + actor.personality.risk_aversion * 0.42,
            "observe",
            None,
            "새로운 근거가 없다면 억지로 지목하지 말고 자기 판단이 아직 흔들리는 이유만 자연스럽게 말하라.",
        ))
        recent = actor.recent_speech_acts[-3:]
        move_intents = {
            "press": {"accuse", "provoke"},
            "challenge": {"challenge"},
            "support": {"support"},
            "alternative": {"redirect"},
            "observe": {"observe", "admit_error"},
            "question": {"question"},
        }
        rng = random.Random(f"{game.seed}:{game.round}:{phase_kind}:{actor.id}:move")
        scored = [
            (
                score
                - (0.48 if intent in recent else 0.0)
                # A conversation job is a nudge, never stronger than the
                # player's own evidence, relationship, or explicit obligation.
                + (0.16 if intent in move_intents.get(assigned_move, set()) else 0.0)
                + rng.random() * 0.12,
                intent,
                target,
                instruction,
            )
            for score, intent, target, instruction in candidates
        ]
        _, intent, target, instruction = max(scored, key=lambda item: item[0])
        return {
            "intent": intent,
            "target": target,
            "hook_id": None,
            "instruction": instruction,
            "silence": False,
        }

    def prioritize(self, game: GameState, players: list[Player], kind: str) -> list[Player]:
        self._expire_hooks(game)
        latest = next((event for event in reversed(game.events) if event.actor), None)
        scored: list[tuple[float, Player]] = []
        for player in players:
            score = player.personality.talkativeness
            score += sum(
                3.0 for hook in game.conversation_hooks
                if not hook.resolved and hook.target == player.id
            )
            if latest and latest.target == player.id:
                score += 2.5
            if latest and latest.actor == player.id:
                score -= 1.5
            score += random.Random(
                f"{game.seed}:{game.round}:{kind}:{player.id}:dialogue-priority"
            ).random() * 0.35
            scored.append((score, player))
        return [player for _, player in sorted(scored, key=lambda item: item[0], reverse=True)]


dialogue_director = DialogueDirector()
