import asyncio
import tempfile
import unittest
from collections import Counter

from src.agents import MockAgentProvider, ResilientAgentProvider, sanitize_public_text
from src.game import GameEngine
from src.models import BeliefUpdate, Phase, Role


class SlowMockAgentProvider(MockAgentProvider):
    async def choose_night_target(self, state, actor):
        await asyncio.sleep(0.01)
        return await super().choose_night_target(state, actor)


class SavingDoctorProvider(MockAgentProvider):
    async def choose_night_target(self, state, actor):
        return next(player.id for player in state.players if player.alive and player.role == Role.CITIZEN)

    async def choose_protection_target(self, state, actor):
        return next(player.id for player in state.players if player.alive and player.role == Role.CITIZEN)


class GameEngineTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.engine = GameEngine(
            data_dir=self.temp_dir.name,
            provider_factory=MockAgentProvider,
        )

    def test_default_role_assignment(self) -> None:
        game = self.engine.create_game(seed=7)
        roles = Counter(player.role for player in game.players)
        self.assertEqual(roles[Role.MAFIA], 2)
        self.assertEqual(roles[Role.CITIZEN], 4)
        self.assertEqual(roles[Role.POLICE], 1)
        self.assertEqual(roles[Role.DOCTOR], 1)
        self.assertEqual(len(game.players), 8)

    def test_human_seat_role_and_personality_change_with_seed(self) -> None:
        outcomes = set()
        for seed in range(1, 12):
            game = self.engine.create_game(seed=seed, human_name="사용자")
            human = next(player for player in game.players if player.is_human)
            outcomes.add((human.id, human.role, human.personality.analytical))
        self.assertGreater(len(outcomes), 3)

    def test_public_text_replaces_internal_ids_and_limits_sentences(self) -> None:
        game = self.engine.create_game(seed=7)
        p1 = next(player for player in game.players if player.id == "p1")
        p2 = next(player for player in game.players if player.id == "p2")
        cleaned = sanitize_public_text(
            game,
            "p1이다. 난 p2 일 것 같아. 세 번째로 너무 긴 설명입니다.",
        )
        self.assertIn(p1.name, cleaned)
        self.assertIn(p2.name, cleaned)
        self.assertNotRegex(cleaned.lower(), r"p\d+")
        self.assertNotIn("세 번째", cleaned)

    def test_public_text_removes_evidence_alias_without_truncating_chat(self) -> None:
        game = self.engine.create_game(seed=8)
        long_sentence = "E11에서 나온 말은 다시 확인해야 해 " + "아직 설명이 필요해 " * 10
        cleaned = sanitize_public_text(game, long_sentence, max_sentences=2)
        self.assertNotRegex(cleaned, r"E\d+")
        self.assertIn("그 발언", cleaned)
        self.assertNotIn("…", cleaned)

    async def test_game_finishes(self) -> None:
        game = self.engine.create_game(seed=7)
        await self.engine.run_until_finished(game.id)
        self.assertEqual(game.phase, Phase.FINISHED)
        self.assertIn(game.winner, {"mafia", "citizen"})
        self.assertGreater(len(game.events), 5)

    async def test_rule_agent_does_not_vote_for_silence_when_a_spoken_candidate_exists(self) -> None:
        game = self.engine.create_game(seed=17)
        actor = next(player for player in game.players if player.role == Role.CITIZEN)
        candidates = [player for player in game.players if player.id != actor.id]
        spoken, silent = candidates[:2]
        actor.suspicion[spoken.id] = 0.1
        actor.suspicion[silent.id] = 1.0
        self.engine._event(
            game,
            "speech",
            f"{spoken.name}: 내 생각을 말했어.",
            actor=spoken.id,
            metadata={"grounding_version": 1},
        )

        vote = await MockAgentProvider().vote(game, actor)

        self.assertEqual(vote.target, spoken.id)

    async def test_nomination_support_can_carry_into_execution_vote(self) -> None:
        game = self.engine.create_game(seed=23)
        actor = next(player for player in game.players if player.role == Role.CITIZEN)
        candidate = next(player for player in game.players if player.id != actor.id)
        other = next(player for player in game.players if player.id not in {actor.id, candidate.id})
        actor.suspicion[candidate.id] = 0.53
        game.nomination_tally = {candidate.id: 4, actor.id: 2, other.id: 1}

        decision = await MockAgentProvider().decide_execution(game, actor, candidate.id)

        self.assertTrue(decision.approve)

    def test_morning_queues_police_disclosure_in_simulation_path(self) -> None:
        game = self.engine.create_game(seed=29)
        police = next(player for player in game.players if player.role == Role.POLICE)
        mafia = next(player for player in game.players if player.role == Role.MAFIA)
        police.investigation_results[mafia.id] = "mafia"
        game.phase = Phase.MORNING

        self.engine._morning(game)

        self.assertTrue(any(
            hook.kind == "police_disclosure" and hook.target == police.id
            for hook in game.conversation_hooks
        ))

    async def test_explicit_phase_transitions(self) -> None:
        game = self.engine.create_game(seed=19)
        expected = [
            Phase.MORNING,
            Phase.DISCUSSION,
            Phase.REBUTTAL,
            Phase.NOMINATION_VOTE,
            Phase.CANDIDATE_DEFENSE,
            Phase.EXECUTION_VOTE,
            Phase.EXECUTION,
            Phase.WIN_CHECK,
        ]
        for phase in expected:
            await self.engine.step(game.id)
            self.assertEqual(game.phase, phase)

    async def test_spectator_view_removes_private_state(self) -> None:
        game = self.engine.create_game(seed=23)
        await self.engine.step(game.id)
        view = self.engine.public_view(game, omniscient=False)
        self.assertIsNone(view["night_target"])
        self.assertIsNone(view["pending_investigation"])
        self.assertIsNone(view["night_protected"])
        self.assertIsNone(view["pending_protection"])
        self.assertIsNone(view["pending_elimination"])
        self.assertEqual(view["conversation_hooks"], [])
        self.assertEqual(view["declared_vote_intentions"], {})
        self.assertEqual(view["role_claim_records"], [])
        self.assertEqual(view["day_ledgers"], [])
        self.assertEqual(view["mafia_team_plan"], {})
        for player in view["players"]:
            self.assertEqual(player["role"], "hidden")
            self.assertEqual(player["strategy"], "")
            self.assertEqual(player["private_notes"], [])
            self.assertEqual(player["suspicion"], {})
            self.assertEqual(player["trust"], {})
            self.assertEqual(player["investigation_results"], {})
            self.assertEqual(player["decision_history"], [])
            self.assertEqual(player["memory_event_cursor"], 0)
            self.assertEqual(player["last_dialogue_intent"], "")
            self.assertIsNone(player["dialogue_target"])

    def test_mafia_player_only_sees_team_roles(self) -> None:
        game = self.engine.create_game(seed=29)
        mafia = next(player for player in game.players if player.role == Role.MAFIA)
        view = self.engine.player_view(game, mafia.id)
        visible_mafia = {
            player["id"] for player in view["players"] if player["role"] == "mafia"
        }
        expected_mafia = {player.id for player in game.players if player.role == Role.MAFIA}
        self.assertEqual(visible_mafia, expected_mafia)
        for player in view["players"]:
            if player["id"] not in expected_mafia:
                self.assertEqual(player["role"], "hidden")

    def test_each_ai_has_an_independent_runtime_with_isolated_perspective(self) -> None:
        game = self.engine.create_game(seed=30)
        ai_players = [player for player in game.players if not player.is_human]
        runtimes = [self.engine.agent(game.id, player.id) for player in ai_players]
        self.assertEqual(len({id(runtime) for runtime in runtimes}), len(ai_players))
        self.assertEqual(len({id(runtime.provider) for runtime in runtimes}), 1)

        citizen = next(player for player in game.players if player.role == Role.CITIZEN)
        citizen_view, citizen_actor = self.engine.agent(game.id, citizen.id).perspective(game)
        self.assertEqual(citizen_actor.role, Role.CITIZEN)
        self.assertTrue(all(
            player.role == Role.CITIZEN
            for player in citizen_view.players
            if player.id != citizen.id
        ))
        self.assertTrue(all(
            not player.private_notes and not player.suspicion
            for player in citizen_view.players
            if player.id != citizen.id
        ))

        mafia = next(player for player in game.players if player.role == Role.MAFIA)
        mafia_view, _ = self.engine.agent(game.id, mafia.id).perspective(game)
        visible_mafia = {player.id for player in mafia_view.players if player.role == Role.MAFIA}
        self.assertEqual(
            visible_mafia,
            {player.id for player in game.players if player.role == Role.MAFIA},
        )

    def test_agent_memory_is_private_and_persists_with_game_state(self) -> None:
        game = self.engine.create_game(seed=32)
        first, second = game.players[:2]
        self.engine.agent(game.id, first.id).observe(game)
        self.assertTrue(first.private_memories)
        self.assertFalse(second.private_memories)

        restored_state = type(game).model_validate_json(game.model_dump_json())
        restored_engine = GameEngine(self.temp_dir.name, provider_factory=MockAgentProvider)
        restored = restored_engine.restore(restored_state)
        restored_first = next(player for player in restored.players if player.id == first.id)
        self.assertEqual(restored_first.private_memories, first.private_memories)
        self.assertEqual(restored_first.memory_event_cursor, first.memory_event_cursor)

    def test_relationship_events_are_private_and_public_view_hides_biases(self) -> None:
        game = self.engine.create_game(seed=36)
        actor, challenger = game.players[:2]
        self.engine._event(
            game,
            "speech",
            f"{challenger.name}: {actor.name}, 네 생각부터 말해.",
            actor=challenger.id,
            target=actor.id,
            metadata={"grounding_version": 1},
        )
        self.engine.agent(game.id, actor.id).observe(game)
        self.assertEqual(actor.relationship_events[-1].counterpart_id, challenger.id)
        public = self.engine.public_view(game)
        public_actor = next(player for player in public["players"] if player["id"] == actor.id)
        self.assertEqual(public_actor["relationship_events"], [])
        self.assertEqual(public_actor["cognitive_bias"], {})
        self.assertEqual(public_actor["narrative"], {})

    async def test_agent_runtime_records_only_its_own_decision_history(self) -> None:
        game = self.engine.create_game(seed=34)
        actor, other = game.players[:2]
        await self.engine.agent(game.id, actor.id).speak(game)
        self.assertTrue(actor.decision_history)
        self.assertTrue(actor.current_plan.startswith("발언:"))
        self.assertFalse(other.decision_history)

    def test_belief_updates_require_evidence_for_high_confidence(self) -> None:
        game = self.engine.create_game(seed=35)
        actor, target = game.players[:2]
        self.engine._apply_belief_updates(
            actor,
            [BeliefUpdate(
                player_id=target.id,
                mafia_probability=0.9,
                confidence=0.9,
                reason="근거 없는 확신",
            )],
            set(),
            game.round,
        )
        self.assertEqual(actor.belief_state[target.id].mafia_probability, 0.5)

        event_id = game.events[-1].id
        self.engine._apply_belief_updates(
            actor,
            [BeliefUpdate(
                player_id=target.id,
                mafia_probability=0.72,
                confidence=0.65,
                evidence_event_ids=[event_id],
                reason="실제 공개 사건",
            )],
            {event_id},
            game.round,
        )
        self.assertEqual(actor.belief_state[target.id].mafia_probability, 0.72)
        self.assertEqual(actor.suspicion[target.id], 0.72)

        self.engine._apply_belief_updates(
            actor,
            [BeliefUpdate(
                player_id=target.id,
                mafia_probability=0.95,
                confidence=0.9,
                evidence_event_ids=[event_id],
                reason="같은 근거를 다시 해석",
            )],
            {event_id},
            game.round,
        )
        self.assertEqual(actor.belief_state[target.id].mafia_probability, 0.72)

    async def test_unavailable_chatku_uses_fallback_and_records_it(self) -> None:
        provider = ResilientAgentProvider(
            primary=None,
            fallback=MockAgentProvider(),
            unavailable_error="missing test configuration",
        )
        engine = GameEngine(self.temp_dir.name, provider_factory=lambda: provider)
        game = engine.create_game(seed=31)
        await engine.step(game.id)
        self.assertTrue(game.llm_calls)
        self.assertTrue(all(call["fallback_used"] for call in game.llm_calls))
        public = engine.public_view(game, omniscient=False)
        self.assertEqual(public["llm_calls"], [])

    async def test_concurrent_steps_are_serialized(self) -> None:
        engine = GameEngine(self.temp_dir.name, provider_factory=SlowMockAgentProvider)
        game = engine.create_game(seed=37)
        await asyncio.gather(engine.step(game.id), engine.step(game.id))
        self.assertEqual(game.phase, Phase.DISCUSSION)
        self.assertEqual(
            sum(event.kind == "night_complete" for event in game.events),
            1,
        )
        night_complete = next(event for event in game.events if event.kind == "night_complete")
        self.assertIn("밤이 끝났습니다", night_complete.text)

    async def test_candidate_defense_appeals_against_execution(self) -> None:
        game = self.engine.create_game(seed=41)
        candidate = game.players[0]
        game.phase = Phase.CANDIDATE_DEFENSE
        game.pending_elimination = candidate.id
        game.nomination_tally = {candidate.id: 4}
        candidate.last_dialogue_intent = "defend"

        speech = await MockAgentProvider().speak(game, candidate, rebuttal=True)

        self.assertIsNone(speech.target)
        self.assertTrue(
            any(word in speech.public_statement for word in {"마피아", "처형", "죽이"})
        )
        self.assertNotEqual(speech.public_statement, "아직 감이 안 와. 더 보자.")

    async def test_doctor_prevents_night_kill_without_revealing_target(self) -> None:
        engine = GameEngine(self.temp_dir.name, provider_factory=SavingDoctorProvider)
        game = engine.create_game(seed=43)
        await engine.step(game.id)
        protected = game.night_protected
        self.assertIsNotNone(protected)
        public_at_night = engine.public_view(game, omniscient=False)
        self.assertIsNone(public_at_night["night_protected"])
        self.assertIsNone(public_at_night["pending_protection"])

        await engine.step(game.id)
        self.assertEqual(sum(player.alive for player in game.players), 8)
        save_event = next(event for event in game.events if event.kind == "doctor_save")
        self.assertIsNone(save_event.target)


if __name__ == "__main__":
    unittest.main()
