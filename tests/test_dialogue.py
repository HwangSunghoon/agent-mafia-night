import asyncio
import tempfile
import unittest

from src.agents import (
    ChatKUAgentProvider,
    MockAgentProvider,
    normalize_self_reference,
    sanitize_public_text,
    sanitize_vote_reason,
)
from src.dialogue import dialogue_director
from src.game import GameEngine
from src.models import AgentAssessment, BeliefUpdate, ConversationHook, Phase, Role


class DialogueDirectorTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.engine = GameEngine(self.temp_dir.name, provider_factory=MockAgentProvider)
        self.game = self.engine.create_game(seed=211)
        self.game.phase = Phase.DISCUSSION

    def add_speech(self, actor_id: str, text: str, target: str | None = None) -> None:
        self.engine._event(
            self.game,
            "speech",
            text,
            actor=actor_id,
            target=target,
            metadata={"grounding_version": 1},
        )
        dialogue_director.record_event(self.game, self.game.events[-1])

    def test_question_creates_answer_obligation(self) -> None:
        asker, target = self.game.players[:2]
        self.add_speech(asker.id, f"{target.name}, 어제 왜 투표를 바꿨어?", target.id)
        hook = self.game.conversation_hooks[-1]
        self.assertEqual((hook.kind, hook.target, hook.asker), ("question", target.id, asker.id))
        hook.evasions = 2
        plan = dialogue_director.plan_for(self.game, target, "speech")
        self.assertEqual(plan["intent"], "answer")

    def test_first_day_opens_without_interrogating_a_player(self) -> None:
        actor = self.game.players[0]
        plan = dialogue_director.plan_for(self.game, actor, "speech")
        self.assertEqual(plan["intent"], "opening")
        self.assertIsNone(plan["target"])
        self.assertIn("특정인", plan["instruction"])

    def test_self_name_is_rendered_as_first_person(self) -> None:
        actor = self.game.players[0]
        statement = normalize_self_reference(
            f"민수야, 너는 {actor.name}를 왜 계속 몰아? {actor.name}은 아직 확신 없어.",
            actor,
        )
        self.assertEqual(statement, "민수야, 너는 나를 왜 계속 몰아? 나는 아직 확신 없어.")

    def test_report_like_caution_term_is_rewritten(self) -> None:
        text = sanitize_public_text(self.game, "첫날 신중론으로 들었어.")
        self.assertEqual(text, "첫날 좀 더 지켜보자는 말로 들었어.")
        self.assertTrue(ChatKUAgentProvider._sounds_over_analytical("그건 신중론이야."))

    def test_discussion_forms_a_grounded_suspect_after_opening(self) -> None:
        opening_speakers = self.game.players[:3]
        actor = self.game.players[3]
        for speaker in opening_speakers:
            self.add_speech(speaker.id, "난 아직 좀 더 들어볼게.")

        plan = dialogue_director.plan_for(self.game, actor, "speech")

        self.assertEqual(plan["intent"], "form_suspect")
        self.assertIn(plan["target"], {speaker.id for speaker in opening_speakers})
        self.assertNotEqual(plan["target"], actor.id)

    def test_rebuttal_commits_to_execution_after_earlier_suspicion(self) -> None:
        target, actor, *others = self.game.players
        for speaker in [target, *others[:2]]:
            self.add_speech(speaker.id, "내 생각은 아직 안 바뀌었어.")
        self.game.phase = Phase.REBUTTAL
        actor.narrative.primary_suspect = target.id

        plan = dialogue_director.plan_for(self.game, actor, "rebuttal")

        self.assertEqual(plan["intent"], "commit_execution")
        self.assertEqual(plan["target"], target.id)

    def test_rebuttal_compares_two_live_candidates_before_commitment(self) -> None:
        primary, actor, secondary, *others = self.game.players
        for speaker in [primary, secondary, *others[:1]]:
            self.add_speech(speaker.id, "내 생각은 아직 안 바뀌었어.")
        self.game.phase = Phase.REBUTTAL
        actor.narrative.primary_suspect = primary.id
        actor.narrative.secondary_suspect = secondary.id

        plan = dialogue_director.plan_for(self.game, actor, "rebuttal")

        self.assertEqual(plan["intent"], "compare_candidates")
        self.assertEqual(plan["target"], primary.id)
        self.assertIn(secondary.name, plan["instruction"])

    def test_second_day_assigns_distinct_decision_jobs(self) -> None:
        self.game.round = 2
        player_ids = [player.id for player in self.game.players[:7]]
        dialogue_director.assign_conversation_moves(self.game, player_ids, "speech")

        assigned = self.game.conversation_state["move_assignments"]
        self.assertEqual(len(set(assigned.values())), len(player_ids))
        self.assertIn("vote_consistency", assigned.values())

    def test_final_statement_uses_grounded_target_even_with_low_confidence(self) -> None:
        target, actor, *others = self.game.players
        for speaker in [target, *others[:2]]:
            self.add_speech(speaker.id, "내 의견은 이 정도야.")
        actor.belief_state[target.id].confidence = 0.1
        actor.belief_state[target.id].mafia_probability = 0.51

        plan = dialogue_director.plan_for(self.game, actor, "final_statement")

        self.assertEqual(plan["intent"], "commit_vote")
        self.assertIsNotNone(plan["target"])

    def test_final_statement_keeps_declared_vote_without_new_evidence(self) -> None:
        declared, actor, alternative = self.game.players[:3]
        for speaker in [declared, alternative]:
            self.add_speech(speaker.id, "내 의견은 여기까지야.")
        self.add_speech(actor.id, f"난 오늘 {declared.name}에게 투표할게.", declared.id)
        actor.belief_state[alternative.id].mafia_probability = 0.95
        actor.belief_state[alternative.id].confidence = 0.9

        plan = dialogue_director.plan_for(self.game, actor, "final_statement")

        self.assertEqual(plan["intent"], "commit_vote")
        self.assertEqual(plan["target"], declared.id)

    def test_final_statement_can_switch_after_relevant_new_evidence(self) -> None:
        declared, actor, alternative = self.game.players[:3]
        for speaker in [declared, alternative]:
            self.add_speech(speaker.id, "내 의견은 여기까지야.")
        self.add_speech(actor.id, f"난 오늘 {declared.name}에게 투표할게.", declared.id)
        self.engine._event(
            self.game,
            "rebuttal",
            f"{alternative.name}: 방금 역할 주장을 새로 공개했어.",
            actor=alternative.id,
            target=actor.id,
            metadata={"grounding_version": 1, "speech_act": "reveal_role"},
        )
        actor.belief_state[alternative.id].mafia_probability = 0.95
        actor.belief_state[alternative.id].confidence = 0.9

        plan = dialogue_director.plan_for(self.game, actor, "final_statement")

        self.assertEqual(plan["intent"], "commit_vote_change")
        self.assertEqual(plan["target"], alternative.id)
        self.assertIsNotNone(plan["hook_id"])

    def test_special_role_claim_gets_a_clear_reaction_before_opening_smalltalk(self) -> None:
        claimant = self.game.players[0]
        self.add_speech(claimant.id, "난 의사야.")
        assignments = self.game.conversation_state["role_claim_reaction_assignments"]
        assigned = assignments[self.game.role_claim_records[-1].source_event_id]
        actor_id, reaction = next(iter(assigned.items()))
        actor = next(player for player in self.game.players if player.id == actor_id)

        plan = dialogue_director.plan_for(self.game, actor, "speech")

        self.assertEqual(
            plan["intent"],
            "role_claim_skeptic" if reaction == "skeptic" else "role_claim_conditional",
        )
        self.assertEqual(plan["target"], claimant.id)

    def test_special_role_claim_reactions_are_limited_and_mixed(self) -> None:
        claimant = self.game.players[0]
        self.add_speech(claimant.id, "난 경찰이야.")
        claim = self.game.role_claim_records[-1]
        assignments = self.game.conversation_state[
            "role_claim_reaction_assignments"
        ][claim.source_event_id]

        self.assertLessEqual(len(assignments), 2)
        self.assertIn("skeptic", assignments.values())
        if len(assignments) == 2:
            self.assertIn("conditional", assignments.values())

    def test_repeated_topic_is_redirected_after_three_mentions(self) -> None:
        repeated = self.game.players[0]
        speakers = self.game.players[1:4]
        next_actor = self.game.players[4]
        for speaker in speakers:
            self.add_speech(
                speaker.id,
                f"계속 {repeated.name} 얘기만 나오고 있네.",
                repeated.id,
            )
        plan = dialogue_director.plan_for(self.game, next_actor, "speech")
        self.assertEqual(plan["intent"], "shift_topic")
        self.assertIn(repeated.name, plan["instruction"])

    def test_single_mention_does_not_become_global_focus(self) -> None:
        speaker, mentioned, next_actor = self.game.players[:3]
        self.add_speech(speaker.id, f"나는 아직 {mentioned.name}이 조금 걸려.", mentioned.id)

        self.assertIsNone(self.game.conversation_state["active_focus"])
        plan = dialogue_director.plan_for(self.game, next_actor, "speech")
        self.assertNotEqual(plan.get("target"), mentioned.id)

    def test_two_independent_mentions_create_primary_and_alternative_agendas(self) -> None:
        primary, alternative = self.game.players[:2]
        speakers = self.game.players[2:5]
        self.add_speech(primary.id, "난 아직 판단을 보류할게.")
        self.add_speech(alternative.id, "나도 지금은 더 들어볼래.")
        self.add_speech(speakers[0].id, f"{primary.name} 말은 조금 걸려.", primary.id)
        self.add_speech(speakers[1].id, f"나도 {primary.name}은 더 볼게.", primary.id)
        self.add_speech(speakers[2].id, f"난 오히려 {alternative.name} 쪽도 궁금해.", alternative.id)

        self.assertEqual(self.game.conversation_state["active_focus"], primary.id)
        self.assertEqual(self.game.conversation_state["alternative_focus"], alternative.id)

    def test_repeated_questions_do_not_create_a_response_chain(self) -> None:
        first, second, target = self.game.players[:3]
        self.add_speech(first.id, f"{target.name}, 왜 그렇게 생각해?", target.id)
        self.add_speech(second.id, f"{target.name}, 왜 그렇게 생각한 거야?", target.id)

        questions = [
            hook for hook in self.game.conversation_hooks
            if hook.kind == "question" and hook.target == target.id
        ]
        self.assertEqual(len(questions), 1)
        self.assertTrue(self.game.events[-1].metadata["question_followup_suppressed"])

    def test_three_speakers_trigger_one_pressure_response(self) -> None:
        target = self.game.players[0]
        for speaker in self.game.players[1:4]:
            self.add_speech(speaker.id, f"난 {target.name} 쪽이 걸려.", target.id)

        pressure_hooks = [
            hook for hook in self.game.conversation_hooks
            if hook.kind == "pressure_response" and hook.target == target.id
        ]
        self.assertEqual(len(pressure_hooks), 1)
        plan = dialogue_director.plan_for(self.game, target, "speech")
        self.assertEqual(plan["intent"], "respond_pressure")

    def test_repeated_mentions_cannot_turn_a_silent_player_into_shared_focus(self) -> None:
        silent = self.game.players[0]
        for speaker in self.game.players[1:5]:
            self.add_speech(
                speaker.id,
                f"{silent.name}은 아직 말이 없네.",
                silent.id,
            )
        self.assertIsNone(self.game.conversation_state["active_focus"])

    def test_assigned_alternative_move_only_uses_a_grounded_competing_agenda(self) -> None:
        primary, alternative, first, second = self.game.players[:4]
        actor = next(
            player for player in self.game.players[4:]
            if player.role != Role.MAFIA
        )
        self.add_speech(primary.id, "난 아직 판단을 보류할게.")
        self.add_speech(alternative.id, "나도 좀 더 들어볼게.")
        self.add_speech(first.id, f"{primary.name}이 걸려.", primary.id)
        self.add_speech(second.id, f"나도 {primary.name}은 더 볼래.", primary.id)
        self.add_speech(first.id, f"그래도 {alternative.name} 가능성도 있어.", alternative.id)
        dialogue_director.assign_conversation_moves(self.game, [actor.id], "speech")
        self.game.conversation_state["move_assignments"][actor.id] = "alternative"

        plan = dialogue_director.plan_for(self.game, actor, "speech")

        if plan["intent"] == "redirect":
            self.assertEqual(plan["target"], alternative.id)

    def test_police_with_mafia_result_is_queued_to_disclose(self) -> None:
        police = next(player for player in self.game.players if player.role == Role.POLICE)
        mafia = next(player for player in self.game.players if player.role == Role.MAFIA)
        police.investigation_results[mafia.id] = "mafia"
        self.assertTrue(dialogue_director.queue_police_disclosure(self.game))
        plan = dialogue_director.plan_for(self.game, police, "speech")
        self.assertEqual(plan["intent"], "share_investigation")
        self.assertEqual(plan["target"], mafia.id)

    def test_dead_player_cannot_be_treated_as_current_suspect(self) -> None:
        dead = self.game.players[0]
        dead.alive = False
        self.assertTrue(ChatKUAgentProvider._treats_dead_player_as_active(
            self.game,
            f"난 아직 {dead.name}이 수상해서 다시 볼게.",
        ))
        self.assertFalse(ChatKUAgentProvider._treats_dead_player_as_active(
            self.game,
            f"죽은 {dead.name}이 남긴 말은 과거 증거로만 볼게.",
        ))

    def test_death_clears_live_conversation_obligations(self) -> None:
        dead, asker, observer = self.game.players[:3]
        observer.dialogue_target = dead.id
        observer.last_dialogue_intent = "question"
        self.game.reply_queue[dead.id] = asker.id
        self.game.conversation_hooks.append(ConversationHook(
            round=self.game.round,
            kind="question",
            target=dead.id,
            asker=asker.id,
            subject=dead.id,
            text="현재 입장을 묻는 질문",
        ))
        observer.narrative.primary_suspect = dead.id
        observer.narrative.primary_reason = "어제부터 의심"
        observer.narrative.secondary_suspect = dead.id
        observer.narrative.secondary_reason = "두 번째 후보"
        observer.narrative.intended_vote = dead.id
        observer.narrative.public_stances[dead.id] = "의심함"
        observer.narrative.role_hypotheses[dead.id] = "경찰 사칭 의심"
        observer.suspicion[dead.id] = 0.9
        observer.trust[dead.id] = 0.1
        dead.alive = False

        dialogue_director.on_player_death(self.game, dead.id)

        self.assertTrue(self.game.conversation_hooks[-1].resolved)
        self.assertNotIn(dead.id, self.game.reply_queue)
        self.assertIsNone(observer.dialogue_target)
        self.assertEqual(observer.last_dialogue_intent, "")
        self.assertIsNone(observer.narrative.primary_suspect)
        self.assertIsNone(observer.narrative.secondary_suspect)
        self.assertIsNone(observer.narrative.intended_vote)
        self.assertNotIn(dead.id, observer.narrative.public_stances)
        self.assertNotIn(dead.id, observer.narrative.role_hypotheses)
        self.assertNotIn(dead.id, observer.suspicion)
        self.assertNotIn(dead.id, observer.trust)

    def test_real_special_role_can_counterclaim_false_claim(self) -> None:
        police = next(player for player in self.game.players if player.role == Role.POLICE)
        claimant = next(player for player in self.game.players if player.id != police.id)
        self.game.conversation_hooks.append(ConversationHook(
            round=self.game.round,
            kind="role_counterclaim",
            target=police.id,
            subject=claimant.id,
            text="경찰 주장이 실제 역할과 충돌함",
        ))

        plan = dialogue_director.plan_for(self.game, police, "speech")

        self.assertEqual(plan["intent"], "counterclaim_role")
        self.assertEqual(plan["target"], claimant.id)
        self.assertIn("실제 역할", plan["instruction"])

    def test_unspoken_player_cannot_be_given_a_fake_statement(self) -> None:
        actor, silent = self.game.players[:2]
        problems = ChatKUAgentProvider._ungrounded_attributions(
            self.game,
            actor,
            f"{silent.name}이 아까 민수를 먼저 봤잖아.",
            [],
            silent.id,
            {},
        )
        self.assertIn(silent.name, problems)

    def test_unspoken_player_cannot_be_given_a_made_up_impression(self) -> None:
        actor, silent = self.game.players[:2]
        problems = ChatKUAgentProvider._ungrounded_attributions(
            self.game,
            actor,
            f"{silent.name}가 지금 제일 묵직하게 남아.",
            [],
            silent.id,
            {},
        )
        self.assertIn(f"무발언자 평가:{silent.name}", problems)
        allowed = ChatKUAgentProvider._ungrounded_attributions(
            self.game,
            actor,
            f"{silent.name}는 아직 말을 안 했으니 의견부터 들어보자.",
            [],
            silent.id,
            {},
        )
        self.assertNotIn(f"무발언자 평가:{silent.name}", allowed)

    def test_short_evidence_alias_resolves_to_real_event_id(self) -> None:
        actor, speaker = self.game.players[:2]
        self.add_speech(speaker.id, "난 아직 모르겠어.")
        event_id = self.game.events[-1].id
        evidence_ids, evidence_by_player = ChatKUAgentProvider._resolve_evidence_references(
            self.game,
            ["E1"],
            {speaker.id: ["E1"]},
        )
        self.assertEqual(evidence_ids, [event_id])
        self.assertEqual(evidence_by_player, {speaker.id: [event_id]})

    def test_safe_fallback_varies_by_agent_style(self) -> None:
        statements = {
            ChatKUAgentProvider._safe_fallback(self.game, player).public_statement
            for player in self.game.players[:6]
        }
        self.assertGreaterEqual(len(statements), 4)
        self.assertNotIn(
            "아직 확인된 말만으로는 단정하기 어렵네. 조금 더 들어볼게.",
            statements,
        )

    def test_agents_use_distinct_generation_temperatures(self) -> None:
        temperatures = {
            ChatKUAgentProvider._agent_temperature(player, "dialogue")
            for player in self.game.players
        }
        analysis_temperatures = {
            ChatKUAgentProvider._agent_temperature(player, "analysis")
            for player in self.game.players
        }
        self.assertGreaterEqual(len(temperatures), 3)
        self.assertGreaterEqual(len(analysis_temperatures), 3)

    def test_agents_share_public_events_but_prioritize_different_highlights(self) -> None:
        interrogator = next(
            player for player in self.game.players
            if player.strategy.key == "interrogator"
        )
        relationship = next(
            player for player in self.game.players
            if player.strategy.key == "relationship"
        )
        other = next(
            player for player in self.game.players
            if player.id not in {interrogator.id, relationship.id}
        )
        question_ids = []
        support_ids = []
        for index in range(12):
            speech_act = ("question", "support", "observe")[index % 3]
            self.engine._event(
                self.game,
                "speech",
                f"공개 발언 {index}",
                actor=other.id,
                metadata={"grounding_version": 1, "speech_act": speech_act},
            )
            if speech_act == "question":
                question_ids.append(self.game.events[-1].id)
            elif speech_act == "support":
                support_ids.append(self.game.events[-1].id)

        interrogator_view = {
            event.id for event in ChatKUAgentProvider._grounded_speeches(
                self.game, interrogator
            )
        }
        relationship_view = {
            event.id for event in ChatKUAgentProvider._grounded_speeches(
                self.game, relationship
            )
        }

        interrogator_highlights = {
            event.id for event in ChatKUAgentProvider._attention_highlights(
                self.game, interrogator
            )
        }
        relationship_highlights = {
            event.id for event in ChatKUAgentProvider._attention_highlights(
                self.game, relationship
            )
        }
        self.assertEqual(interrogator_view, relationship_view)
        self.assertNotEqual(interrogator_highlights, relationship_highlights)
        self.assertTrue(interrogator_highlights.intersection(question_ids))
        self.assertTrue(relationship_highlights.intersection(support_ids))

    def test_attention_filter_does_not_mislabel_an_older_speaker_as_silent(self) -> None:
        actor, older_speaker = self.game.players[:2]
        self.engine._event(
            self.game,
            "speech",
            "오래전에 실제로 한 발언",
            actor=older_speaker.id,
            metadata={"grounding_version": 1, "speech_act": "observe"},
        )
        for index in range(14):
            speaker = self.game.players[2 + index % 5]
            self.engine._event(
                self.game,
                "speech",
                f"최근 발언 {index}",
                actor=speaker.id,
                metadata={"grounding_version": 1, "speech_act": "observe"},
            )

        provider = object.__new__(ChatKUAgentProvider)
        context = provider._public_context(self.game, actor)
        silence_line = next(
            line for line in context.splitlines()
            if line.startswith("최근 기록에 발언이 전혀 없는 사람")
        )
        self.assertNotIn(older_speaker.name, silence_line)

    def test_attribution_requires_an_existing_event_from_same_speaker(self) -> None:
        actor, speaker, other = self.game.players[:3]
        self.add_speech(speaker.id, f"난 아직 {other.name} 쪽은 모르겠어.", other.id)
        evidence_id = self.game.events[-1].id
        statement = f"{speaker.name}이 아직 모르겠다고 말한 건 맞아."
        self.assertEqual(
            ChatKUAgentProvider._ungrounded_attributions(
                self.game,
                actor,
                statement,
                [],
                speaker.id,
                {speaker.id: [evidence_id]},
            ),
            [],
        )
        mismatch = ChatKUAgentProvider._ungrounded_attributions(
            self.game,
            actor,
            statement,
            [],
            speaker.id,
            {other.id: [evidence_id]},
        )
        self.assertTrue(any("불일치" in problem for problem in mismatch))

    def test_plain_name_mention_does_not_force_a_reply_hook(self) -> None:
        actor, target = self.game.players[:2]
        self.add_speech(actor.id, f"난 아직 {target.name} 쪽을 보고 있어.", target.id)
        self.assertFalse(any(
            not hook.resolved and hook.kind == "direct_address" and hook.target == target.id
            for hook in self.game.conversation_hooks
        ))

    def test_grounded_direct_accusation_gives_only_the_target_a_response(self) -> None:
        actor, target, observer = self.game.players[:3]
        self.add_speech(target.id, "난 아직 판단을 보류할게.")
        self.engine._event(
            self.game,
            "speech",
            f"{actor.name}: 난 {target.name} 쪽이 수상해.",
            actor=actor.id,
            target=target.id,
            metadata={"grounding_version": 1, "speech_act": "accuse"},
        )
        dialogue_director.record_event(self.game, self.game.events[-1])

        hooks = [
            hook for hook in self.game.conversation_hooks
            if not hook.resolved and hook.kind == "direct_address"
        ]
        self.assertEqual([hook.target for hook in hooks], [target.id])
        self.assertNotEqual(
            dialogue_director.plan_for(self.game, observer, "speech")["intent"],
            "respond",
        )

    def test_prompt_context_excludes_legacy_ai_hallucinations(self) -> None:
        actor, legacy_ai, grounded_ai, human = self.game.players[:4]
        human.is_human = True
        self.engine._event(
            self.game, "speech", f"{legacy_ai.name}: 지어낸 과거 발언", actor=legacy_ai.id
        )
        self.engine._event(
            self.game,
            "speech",
            f"{grounded_ai.name}: 검증된 새 발언",
            actor=grounded_ai.id,
            metadata={"grounding_version": 1},
        )
        self.engine._event(
            self.game, "speech", f"{human.name}: 사용자의 실제 발언", actor=human.id
        )
        provider = object.__new__(ChatKUAgentProvider)
        context = provider._public_context(self.game, actor)
        self.assertNotIn("지어낸 과거 발언", context)
        self.assertIn("검증된 새 발언", context)
        self.assertIn("사용자의 실제 발언", context)

    def test_private_model_note_is_not_reused_as_a_fact(self) -> None:
        actor = self.game.players[0]
        actor.private_notes.append("실제로 없던 말을 봤다고 착각함")
        provider = object.__new__(ChatKUAgentProvider)
        self.assertNotIn("실제로 없던 말을 봤다고 착각함", provider._private_context(self.game, actor))

    def test_structured_assessment_downgrades_unsupported_accusation(self) -> None:
        actor, silent = self.game.players[:2]
        assessment = AgentAssessment(
            speech_act="accuse",
            target=silent.id,
            stance=f"{silent.name}이 수상하다",
            confidence=0.9,
            belief_updates=[BeliefUpdate(
                player_id=silent.id,
                mafia_probability=0.85,
                confidence=0.9,
                reason="그냥 느낌",
            )],
        )
        provider = object.__new__(ChatKUAgentProvider)
        checked = provider._validate_assessment(self.game, actor, assessment)
        self.assertEqual(checked.speech_act, "observe")
        self.assertIsNone(checked.target)
        self.assertEqual(checked.belief_updates, [])

    def test_director_cannot_force_an_accusation_past_silence_safety(self) -> None:
        actor, silent = self.game.players[:2]
        actor.last_dialogue_intent = "accuse"
        actor.dialogue_target = silent.id
        assessment = AgentAssessment(
            speech_act="accuse",
            target=silent.id,
            stance=f"{silent.name}이 말이 없어서 수상하다",
            confidence=0.8,
        )
        provider = object.__new__(ChatKUAgentProvider)
        checked = provider._validate_assessment(self.game, actor, assessment)
        self.assertEqual(checked.speech_act, "observe")
        self.assertIsNone(checked.target)

    def test_moderator_style_is_rejected(self) -> None:
        self.assertTrue(ChatKUAgentProvider._sounds_like_moderator(
            "한 사람 얘기만 하지 말고 다른 사람도 말해보자."
        ))
        self.assertFalse(ChatKUAgentProvider._sounds_like_moderator(
            "난 지금 민수 말이 제일 걸려."
        ))

    def test_silence_cannot_become_an_accusation(self) -> None:
        actor, silent = self.game.players[:2]
        assessment = AgentAssessment(
            speech_act="accuse",
            target=silent.id,
            stance=f"{silent.name}이 아직 발언하지 않은 점은 조금 걸린다",
            confidence=0.8,
        )
        provider = object.__new__(ChatKUAgentProvider)
        checked = provider._validate_assessment(self.game, actor, assessment)
        self.assertEqual(checked.speech_act, "observe")
        self.assertIsNone(checked.target)
        self.assertLessEqual(checked.confidence, 0.2)

    def test_public_role_claim_consistency_is_checked_without_declaring_truth(self) -> None:
        actor = self.game.players[0]
        self.add_speech(actor.id, f"{actor.name}: 난 경찰이야.")
        self.add_speech(actor.id, f"{actor.name}: 사실 난 의사야.")
        check = self.game.conversation_state["role_claim_checks"][actor.id]
        self.assertEqual(check["status"], "contradictory")

    def test_mafia_cover_story_persists_across_rounds(self) -> None:
        dialogue_director.update_mafia_plan(self.game)
        mafia = next(player for player in self.game.players if player.role == Role.MAFIA)
        first_cover = dict(self.game.mafia_team_plan["cover_stories"][mafia.id])
        self.game.round += 1
        dialogue_director.update_mafia_plan(self.game)
        second_cover = self.game.mafia_team_plan["cover_stories"][mafia.id]
        self.assertEqual(second_cover["cover_role"], first_cover["cover_role"])
        self.assertEqual(second_cover["public_anchor"], first_cover["public_anchor"])
        self.assertTrue(self.game.mafia_team_plan["history"])

    def test_high_priority_hook_is_handled_before_newer_low_priority_hook(self) -> None:
        actor, other = self.game.players[:2]
        self.game.conversation_hooks.extend([
            ConversationHook(
                round=1,
                kind="role_conflict",
                target=actor.id,
                subject=other.id,
                text="역할 충돌",
                priority=4.0,
            ),
            ConversationHook(
                round=1,
                kind="question",
                target=actor.id,
                asker=other.id,
                text="가벼운 질문",
                priority=2.0,
            ),
        ])
        plan = dialogue_director.plan_for(self.game, actor, "speech")
        self.assertEqual(plan["intent"], "challenge_claim")

    def test_vote_reason_is_one_short_sentence(self) -> None:
        reason = sanitize_vote_reason(
            self.game,
            "공개 기록 기준으로 초점이 계속 흔들렸고 흐름을 좁혀 보면 가장 의심스럽습니다. 추가 설명도 필요합니다.",
        )
        self.assertLessEqual(len(reason), 73)
        self.assertNotIn("추가 설명", reason)

    def test_vote_intention_changes_are_remembered(self) -> None:
        actor, first, second = self.game.players[:3]
        self.add_speech(actor.id, f"난 {first.name} 찍을게.", first.id)
        self.add_speech(actor.id, f"설명 듣고 {second.name}에게 투표할게.", second.id)
        self.assertEqual(self.game.declared_vote_intentions[actor.id], second.id)
        self.assertTrue(any(
            hook.kind == "changed_position" and hook.target == actor.id
            for hook in self.game.conversation_hooks
        ))

    def test_actual_vote_cannot_switch_without_cited_new_evidence(self) -> None:
        actor, declared, alternative = self.game.players[:3]
        self.add_speech(declared.id, "내 의견은 여기까지야.")
        self.add_speech(alternative.id, "나도 말은 다 했어.")
        self.add_speech(actor.id, f"난 {declared.name}에게 투표할게.", declared.id)
        provider = object.__new__(ChatKUAgentProvider)

        async def fake_json_call(*args, **kwargs):
            return {
                "target": alternative.id,
                "public_reason": f"갑자기 {alternative.name}에게 투표할게.",
                "evidence_by_player": {},
                "suspicion_updates": {},
                "private_note": "근거 없는 변경",
            }

        provider._json_call = fake_json_call
        vote = asyncio.run(provider.vote(self.game, actor))

        self.assertEqual(vote.target, declared.id)
        self.assertTrue(vote.safe_fallback_used)
        self.assertIn("말했던 대로", vote.public_reason)

    def test_private_vote_does_not_create_public_vote_mismatch_hook(self) -> None:
        actor, declared, actual = self.game.players[:3]
        self.game.declared_vote_intentions[actor.id] = declared.id
        dialogue_director.record_votes(self.game, {actor.id: actual.id})
        self.assertFalse(any(
            hook.kind == "vote_mismatch" for hook in self.game.conversation_hooks
        ))

    def test_directly_addressed_agent_gets_highest_priority(self) -> None:
        asker, target = self.game.players[:2]
        self.add_speech(asker.id, f"{target.name}, 근거가 뭐야?", target.id)
        ordered = dialogue_director.prioritize(self.game, self.game.players[1:], "speech")
        self.assertEqual(ordered[0].id, target.id)

    def test_name_target_uses_first_mention_in_sentence(self) -> None:
        actor, first, second = self.game.players[:3]
        text = f"{second.name} 말보다 {first.name} 말이 더 자연스러워"
        inferred = dialogue_director.infer_target(self.game, text, actor_id=actor.id)
        self.assertEqual(inferred, second.id)

    def test_police_disclosure_queues_independent_reactions(self) -> None:
        police = next(player for player in self.game.players if player.role.value == "police")
        target = next(player for player in self.game.players if player.id != police.id)
        police.last_dialogue_intent = "share_investigation"
        police.dialogue_target = target.id
        police.investigation_results[target.id] = "mafia"
        self.engine._event(
            self.game,
            "speech",
            f"{police.name}: 나 경찰이야. {target.name} 조사 결과는 마피아였어.",
            actor=police.id,
            target=target.id,
            metadata={"grounding_version": 1},
        )
        dialogue_director.record_event(
            self.game, self.game.events[-1], supplied_role_claim="police"
        )
        assignments = self.game.conversation_state[
            "role_claim_reaction_assignments"
        ][self.game.role_claim_records[-1].source_event_id]
        self.assertLessEqual(len(assignments), 2)
        self.assertTrue(all(player_id not in {police.id, target.id} for player_id in assignments))
        defense = next(
            hook for hook in self.game.conversation_hooks
            if hook.kind == "investigation_defense"
        )
        self.assertEqual(defense.target, target.id)

    def test_new_day_context_does_not_mix_previous_day_speeches(self) -> None:
        actor, target = self.game.players[:2]
        self.add_speech(actor.id, f"어제는 {target.name} 쪽이 걸렸어.", target.id)
        previous_event_id = self.game.events[-1].id
        self.game.round += 1
        dialogue_director.begin_day(self.game)
        self.add_speech(target.id, "오늘은 새로 보자.")

        grounded_ids = {
            event.id for event in ChatKUAgentProvider._grounded_speeches(self.game, actor)
        }
        self.assertNotIn(previous_event_id, grounded_ids)
        self.assertIn(self.game.events[-1].id, grounded_ids)
        self.assertEqual(actor.current_plan, "")
        self.assertEqual(actor.recent_speech_acts, [])

    def test_police_claim_misread_validator(self) -> None:
        police = next(player for player in self.game.players if player.role == Role.POLICE)
        target = next(player for player in self.game.players if player.id != police.id)
        self.add_speech(
            police.id,
            f"나 경찰이야. {target.name} 조사 결과 마피아였어.",
            target.id,
        )
        self.assertTrue(ChatKUAgentProvider._misreads_police_claim(
            self.game,
            f"{police.name}가 갑자기 바로 단정한 게 걸려.",
        ))
        self.assertFalse(ChatKUAgentProvider._misreads_police_claim(
            self.game,
            f"{police.name}가 진짜 경찰인지 의심스러워.",
        ))

    def test_unsupported_role_inference_is_marked_for_clarification(self) -> None:
        actor, subject = self.game.players[:2]
        self.add_speech(
            actor.id,
            f"나는 {subject.name}가 경찰인 것 같아.",
            subject.id,
        )
        self.assertEqual(
            self.game.events[-1].metadata["unsupported_role_inference"],
            {"subject": subject.id, "role": "police"},
        )

    def test_previous_day_ledger_carries_positions_without_raw_thread(self) -> None:
        actor, target = self.game.players[:2]
        raw_statement = f"{target.name}가 어제는 정말 수상하다고 길게 말했어"
        self.engine._event(
            self.game,
            "speech",
            raw_statement,
            actor=actor.id,
            target=target.id,
            metadata={
                "grounding_version": 1,
                "speech_act": "accuse",
                "stance": f"{target.name}를 현재 첫 후보로 봄",
            },
        )
        self.game.nomination_votes = {actor.id: target.id}
        dialogue_director.capture_day_ledger(self.game)
        self.game.round = 2
        dialogue_director.begin_day(self.game)
        provider = object.__new__(ChatKUAgentProvider)

        context = provider._public_context(self.game, actor)
        actor.private_memories.append(
            f"1일차 discussion [event_id=old]: {actor.name} - {raw_statement}"
        )
        actor.round_summaries.append(f"1일차 요약: {raw_statement}")
        private_context = provider._private_context(self.game, actor)

        self.assertIn("전날 결산표", context)
        self.assertIn(actor.name, context)
        self.assertIn(target.name, context)
        self.assertIn("이유 요약", context)
        self.assertIn("[D1]", context)
        self.assertNotIn(raw_statement, private_context)

    def test_day_ledger_preserves_vote_mismatch_and_resolves_d_alias(self) -> None:
        actor, declared_target, actual_target = self.game.players[:3]
        self.add_speech(
            actor.id,
            f"난 오늘 {declared_target.name}에게 투표할게.",
            declared_target.id,
        )
        self.game.nomination_votes = {actor.id: actual_target.id}
        dialogue_director.capture_day_ledger(self.game)
        source_event_id = self.game.events[-1].id
        self.game.round = 2
        dialogue_director.begin_day(self.game)

        ledger = ChatKUAgentProvider._previous_day_ledger(self.game, actor)
        aliases = ChatKUAgentProvider._evidence_aliases(self.game, actor)

        self.assertIn("말과 표가 다름", ledger)
        self.assertIn(declared_target.name, ledger)
        self.assertIn(actual_target.name, ledger)
        self.assertIn(source_event_id, aliases.values())

    def test_day_three_keeps_only_previous_day_and_live_unresolved_role_claim(self) -> None:
        claimant, target = self.game.players[:2]
        self.add_speech(claimant.id, f"난 경찰이야. {target.name}는 시민이었어.", target.id)
        self.game.events[-1].metadata["public_role_claim"] = "police"
        dialogue_director.record_event(
            self.game,
            self.game.events[-1],
            supplied_role_claim="police",
        )
        old_event_id = self.game.events[-1].id
        dialogue_director.capture_day_ledger(self.game)
        self.game.round = 2
        dialogue_director.begin_day(self.game)
        other = self.game.players[2]
        self.add_speech(other.id, "오늘은 새로 나온 말부터 보자.")
        dialogue_director.capture_day_ledger(self.game)
        self.game.round = 3
        dialogue_director.begin_day(self.game)

        ledger = ChatKUAgentProvider._previous_day_ledger(self.game, claimant)
        aliases = ChatKUAgentProvider._evidence_aliases(self.game, claimant)

        self.assertIn(other.name, ledger)
        self.assertIn("더 이전 날짜", ledger)
        self.assertIn("경찰 주장", ledger)
        self.assertIn(old_event_id, aliases.values())

    def test_second_day_plan_bridges_previous_position(self) -> None:
        actor, target = self.game.players[:2]
        actor.narrative.primary_suspect = target.id
        self.game.round = 2
        dialogue_director.begin_day(self.game)

        plan = dialogue_director.plan_for(self.game, actor, "speech")

        self.assertEqual(plan["intent"], "day_bridge")
        self.assertEqual(plan["target"], target.id)
        self.assertIn("D번호 전날 결산", plan["instruction"])

    def test_second_day_vacuous_deferral_is_rejected_but_decision_is_allowed(self) -> None:
        actor, target = self.game.players[:2]
        self.game.round = 2
        self.assertTrue(ChatKUAgentProvider._is_vacuous_deferral(
            self.game,
            "아직 결론을 못 내리겠어. 조금 더 들어볼게.",
        ))
        self.assertFalse(ChatKUAgentProvider._is_vacuous_deferral(
            self.game,
            f"확신은 없지만 지금은 {target.name} 쪽이 제일 의심스러워.",
            target.id,
        ))

    def test_primary_suspect_does_not_flip_without_new_relevant_event(self) -> None:
        actor, original, replacement = self.game.players[:3]
        self.add_speech(original.id, "내 의견은 이 정도야.")
        self.add_speech(replacement.id, "나도 아직 확신은 없어.")
        actor.narrative.primary_suspect = original.id
        actor.narrative.primary_set_event_index = len(self.game.events)
        actor.narrative.last_updated_round = self.game.round
        assessment = AgentAssessment(
            speech_act="accuse",
            target=replacement.id,
            stance=f"갑자기 {replacement.name}가 더 의심스럽다.",
            confidence=0.8,
        )
        provider = object.__new__(ChatKUAgentProvider)

        validated = provider._validate_assessment(self.game, actor, assessment)

        self.assertEqual(validated.target, original.id)
        self.assertIn(original.name, validated.stance)

    def test_report_language_and_semantic_repetition_are_detected(self) -> None:
        actor, police = self.game.players[:2]
        self.assertTrue(ChatKUAgentProvider._sounds_over_analytical(
            "그쪽부터 본 이유가 핵심이고 아직 검증해야 해."
        ))
        self.engine._event(
            self.game,
            "speech",
            f"{actor.name}: {police.name}가 진짜 경찰인지는 못 믿겠어.",
            actor=actor.id,
            target=police.id,
            metadata={"grounding_version": 1},
        )
        self.assertFalse(ChatKUAgentProvider._too_semantically_repetitive(
            self.game,
            f"{police.name}가 사칭했을 수도 있잖아.",
        ))
        self.assertTrue(ChatKUAgentProvider._too_semantically_repetitive(
            self.game,
            f"{police.name}가 진짜 경찰인지는 아직 못 믿겠어.",
        ))

    def test_unrelated_speech_does_not_resolve_question_and_old_question_expires(self) -> None:
        asker, target, other = self.game.players[:3]
        self.add_speech(asker.id, f"{target.name}, 왜 판단을 바꿨어?", target.id)
        hook = self.game.conversation_hooks[-1]
        target.last_dialogue_intent = "state_position"
        self.add_speech(target.id, f"난 아직 {other.name} 쪽을 보고 있어.", other.id)
        self.assertFalse(hook.resolved)

        self.game.round += 1
        dialogue_director.plan_for(self.game, target, "speech")
        self.assertTrue(hook.resolved)

    def test_conflicting_role_and_investigation_claims_are_structured(self) -> None:
        first, second, investigated = self.game.players[:3]
        self.add_speech(
            first.id,
            f"난 경찰이야. {investigated.name} 조사했는데 마피아로 나왔어.",
            investigated.id,
        )
        self.add_speech(second.id, "내가 경찰이야. 저 말은 거짓말이야.", first.id)
        self.assertEqual(self.game.role_claim_records[0].role, "police")
        self.assertEqual(
            self.game.role_claim_records[0].claimed_results[investigated.id],
            "mafia",
        )
        self.assertTrue(any(hook.kind == "role_conflict" for hook in self.game.conversation_hooks))
        self.add_speech(
            first.id,
            f"난 경찰이야. 다시 말하면 {investigated.name}은 마피아 아님.",
            investigated.id,
        )
        self.assertTrue(any(
            hook.kind == "claim_contradiction" and hook.target == first.id
            for hook in self.game.conversation_hooks
        ))

    def test_bandwagon_assigns_an_independent_reviewer(self) -> None:
        target = self.game.players[0]
        voters = self.game.players[1:5]
        dialogue_director.record_votes(
            self.game,
            {voter.id: target.id for voter in voters},
        )
        hook = next(hook for hook in self.game.conversation_hooks if hook.kind == "bandwagon")
        reviewer = next(player for player in self.game.players if player.id == hook.target)
        self.assertNotEqual(reviewer.id, target.id)
        self.assertFalse(reviewer.is_human)

    def test_silence_is_limited_and_unanswered_questions_cannot_be_evaded_forever(self) -> None:
        citizen = next(player for player in self.game.players if player.role == Role.CITIZEN)
        citizen.personality.talkativeness = 0
        citizen.last_spoke_event_index = len(self.game.events) - 1
        first_plan = dialogue_director.plan_for(self.game, citizen, "speech")
        if first_plan["silence"]:
            citizen.silence_count = 1
            second_plan = dialogue_director.plan_for(self.game, citizen, "speech")
            self.assertFalse(second_plan["silence"])

        citizen.silence_count = 0
        self.game.conversation_hooks.append(ConversationHook(
            round=self.game.round,
            kind="question",
            target=citizen.id,
            asker=self.game.players[0].id,
            text="왜 말을 바꿨어?",
            evasions=2,
        ))
        answer_plan = dialogue_director.plan_for(self.game, citizen, "speech")
        self.assertEqual(answer_plan["intent"], "answer")

    def test_mafia_can_redirect_or_bluff_without_exposing_team_plan(self) -> None:
        dialogue_director.update_mafia_plan(self.game)
        owner_id = self.game.mafia_team_plan["fake_claim_owner"]
        owner = next(player for player in self.game.players if player.id == owner_id)
        voters = [player for player in self.game.players if player.id != owner.id][:2]
        self.game.declared_vote_intentions = {player.id: owner.id for player in voters}
        plan = dialogue_director.plan_for(self.game, owner, "speech")
        self.assertEqual(plan["intent"], "bluff")
        self.assertIn(
            self.game.mafia_team_plan["claim_story"]["role"],
            {"police", "doctor"},
        )

        public = self.engine.public_view(self.game, omniscient=False)
        self.assertEqual(public["mafia_team_plan"], {})

    def test_mafia_public_postures_use_different_day_targets(self) -> None:
        dialogue_director.update_mafia_plan(self.game)
        mafias = [player for player in self.game.players if player.role == Role.MAFIA]
        self.assertNotEqual(
            self.game.mafia_team_plan["preferred_day_target"],
            self.game.mafia_team_plan["secondary_day_target"],
        )
        self.assertEqual(
            set(self.game.mafia_team_plan["public_postures"]),
            {player.id for player in mafias},
        )


if __name__ == "__main__":
    unittest.main()
