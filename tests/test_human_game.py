import asyncio
import tempfile
import unittest

from src.agents import MockAgentProvider
from src.config import settings
from src.game import GameEngine
from src.human_game import HumanGameService
from src.infrastructure.redis_store import redis_games
from src.models import GameState, Phase


class SlowSpeechProvider(MockAgentProvider):
    async def speak(self, state, actor, rebuttal=False):
        await asyncio.sleep(0.2)
        return await super().speak(state, actor, rebuttal=rebuttal)


class HumanGameTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.original_fast_game = settings.fast_game
        object.__setattr__(settings, "fast_game", True)
        self.temp_dir = tempfile.TemporaryDirectory()
        self.engine = GameEngine(self.temp_dir.name, provider_factory=MockAgentProvider)
        self.service = HumanGameService(self.engine)

    async def asyncTearDown(self) -> None:
        object.__setattr__(settings, "fast_game", self.original_fast_game)
        tasks = [*self.service.timeout_tasks.values(), *self.service.background_tasks.values()]
        for task in tasks:
            task.cancel()
        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=2,
            )
        except asyncio.TimeoutError:
            pass
        self.temp_dir.cleanup()

    async def wait_until(self, predicate, timeout: float = 1.0) -> None:
        deadline = asyncio.get_running_loop().time() + timeout
        while not predicate():
            if asyncio.get_running_loop().time() >= deadline:
                self.fail("백그라운드 게임 진행이 제한 시간 안에 완료되지 않았습니다.")
            await asyncio.sleep(0.005)

    async def advance_to_discussion(self, game: GameState, token: str) -> None:
        if game.waiting_for_action == "role_ack":
            await self.service.submit(game, token, "role_ack")
        for _ in range(200):
            if game.phase == Phase.DISCUSSION:
                return
            kind = game.waiting_for_action
            if kind in {"night_kill", "investigate", "protect"}:
                target = self.engine.human_view(game)["action"]["targets"][0]["id"]
                await self.service.submit(game, token, kind, target=target)
            await asyncio.sleep(0.005)
        self.fail("첫 번째 밤 이후 낮 토론으로 전환되지 않았습니다.")

    async def test_human_view_only_exposes_own_role(self) -> None:
        game, _ = await self.service.create("성훈", seed=7)
        view = self.engine.human_view(game)
        self.assertEqual(view["me"]["role"], "police")
        self.assertIsNone(view["human_token_hash"])
        for player in view["players"]:
            if player["id"] == view["me"]["id"]:
                self.assertEqual(player["role"], "police")
            else:
                self.assertEqual(player["role"], "hidden")
                self.assertEqual(player["personality"], {})
                self.assertEqual(player["private_notes"], [])
                self.assertEqual(player["strategy"], "")

    async def test_invalid_session_token_is_rejected(self) -> None:
        game, _ = await self.service.create("성훈", seed=7)
        with self.assertRaises(PermissionError):
            await self.service.submit(game, "invalid-token", "role_ack")

    async def test_role_ack_starts_with_first_night(self) -> None:
        game, token = await self.service.create("첫밤검증", seed=2)
        await self.service.submit(game, token, "role_ack")
        self.assertEqual(game.phase, Phase.NIGHT)
        self.assertTrue(game.automation_task)
        self.assertTrue(any(event.kind == "night_start" for event in game.events))

    async def test_user_can_speak_while_ai_conversation_continues(self) -> None:
        game, token = await self.service.create("성훈", seed=7)
        await self.advance_to_discussion(game, token)
        await self.service.submit(game, token, "speech", text="첫날이라 투표 기록을 지켜보겠습니다.")
        await self.wait_until(lambda: any(
            event.actor != game.human_player_id and event.kind in {"speech", "reaction"}
            for event in game.events
        ))
        human_events = [event for event in game.events if event.actor == game.human_player_id]
        self.assertEqual(len(human_events), 1)

    async def test_ai_participation_varies_and_human_is_not_in_required_order(self) -> None:
        counts = set()
        for seed in range(1, 9):
            game, _ = await self.service.create(f"순서테스트{seed}", seed=seed)
            self.service._cancel_timeout(game.id)
            game.phase = Phase.DISCUSSION
            self.service._queue_text_round(game, "speech")
            counts.add(len(game.speaker_order))
            self.assertNotIn(game.human_player_id, game.speaker_order)
        self.assertGreater(len(counts), 1)

    async def test_invalid_action_preserves_turn_and_deadline(self) -> None:
        game, token = await self.service.create("검증사용자", seed=33)
        await self.service.submit(game, token, "role_ack")
        deadline = game.action_deadline
        with self.assertRaises(ValueError):
            await self.service.submit(game, token, "speech", text="   ")
        self.assertEqual(game.action_deadline, deadline)

    async def test_action_returns_before_slow_ai_finishes(self) -> None:
        engine = GameEngine(self.temp_dir.name, provider_factory=SlowSpeechProvider)
        service = HumanGameService(engine)
        game, token = await service.create("비동기검증", seed=2)
        started = asyncio.get_running_loop().time()
        await service.submit(game, token, "role_ack")
        elapsed = asyncio.get_running_loop().time() - started
        self.assertLess(elapsed, 0.1)
        self.assertTrue(game.automation_task)
        for task in [*service.timeout_tasks.values(), *service.background_tasks.values()]:
            task.cancel()
        await asyncio.gather(
            *service.timeout_tasks.values(),
            *service.background_tasks.values(),
            return_exceptions=True,
        )

    async def test_human_speech_is_accepted_during_slow_ai_generation(self) -> None:
        engine = GameEngine(self.temp_dir.name, provider_factory=SlowSpeechProvider)
        service = HumanGameService(engine)
        game, token = await service.create("동시입력검증", seed=2)
        await service.submit(game, token, "role_ack")
        await self.wait_until(lambda: game.phase == Phase.DISCUSSION)
        await self.wait_until(lambda: game.speaker_cursor >= 1)
        started = asyncio.get_running_loop().time()
        await service.submit(game, token, "speech", text="AI가 입력 중이어도 보낼 수 있어야 해.")
        elapsed = asyncio.get_running_loop().time() - started
        self.assertLess(elapsed, 0.1)
        self.assertTrue(any(event.actor == game.human_player_id for event in game.events))
        for task in [*service.timeout_tasks.values(), *service.background_tasks.values()]:
            task.cancel()
        await asyncio.gather(
            *service.timeout_tasks.values(),
            *service.background_tasks.values(),
            return_exceptions=True,
        )

    async def test_persisted_speaker_cursor_resumes_after_restore(self) -> None:
        original = self.engine.create_game(seed=55, human_name="복구검증", human_token_hash="hash")
        human = next(player for player in original.players if player.is_human)
        ai = next(player for player in original.players if not player.is_human)
        original.phase = Phase.FINAL_STATEMENT
        original.waiting_for_action = None
        original.speaker_order = [ai.id]
        original.speaker_cursor = 0
        original.automation_task = "advance_text:rebuttal"
        restored_state = GameState.model_validate_json(original.model_dump_json())

        restored_engine = GameEngine(self.temp_dir.name, provider_factory=MockAgentProvider)
        restored = restored_engine.restore(restored_state)
        restored_service = HumanGameService(restored_engine)
        restored_service.resume(restored)
        await self.wait_until(lambda: restored.phase == Phase.NOMINATION_VOTE)
        self.assertEqual(len([
            event for event in restored.events
            if event.kind in {"speech", "reaction", "rebuttal", "final_statement"}
        ]), 1)
        for task in [*restored_service.timeout_tasks.values(), *restored_service.background_tasks.values()]:
            task.cancel()
        await asyncio.gather(
            *restored_service.timeout_tasks.values(),
            *restored_service.background_tasks.values(),
            return_exceptions=True,
        )

    async def test_repeated_early_death_builds_capped_weak_safety_bonus(self) -> None:
        name = "연속사망보정테스트"
        await redis_games.record_game_survival(name, early_death=False)
        await redis_games.record_game_survival(name, early_death=True)
        await redis_games.record_game_survival(name, early_death=True)
        game, _ = await self.service.create(name, seed=101)
        self.assertEqual(game.human_safety_bonus, 0.2)

    async def test_self_vote_and_wrong_role_action_are_rejected(self) -> None:
        game, token = await self.service.create("성훈", seed=7)
        game.phase = Phase.VOTE
        game.waiting_for_action = "vote"
        with self.assertRaises(ValueError):
            await self.service.submit(game, token, "vote", target=game.human_player_id)

        game.phase = Phase.NIGHT
        game.waiting_for_action = "protect"
        target = next(player.id for player in game.players if player.id != game.human_player_id)
        with self.assertRaises(ValueError):
            await self.service.submit(game, token, "protect", target=target)

    async def test_complete_human_game_reaches_role_reveal(self) -> None:
        game, token = await self.service.create("성훈", seed=7)
        for _ in range(120):
            if game.phase == Phase.FINISHED:
                break
            kind = game.waiting_for_action
            if kind == "role_ack":
                await self.service.submit(game, token, kind)
            elif kind in {
                "vote", "nomination_vote", "execution_vote",
                "night_kill", "investigate", "protect",
            }:
                targets = self.engine.human_view(game)["action"]["targets"]
                await self.service.submit(game, token, kind, target=targets[0]["id"])
            elif kind == "candidate_defense":
                await self.service.submit(
                    game, token, kind, text="나는 마피아가 아니야. 다시 생각해줘."
                )
            else:
                await asyncio.sleep(0.01)

        self.assertEqual(game.phase, Phase.FINISHED)
        view = self.engine.human_view(game)
        self.assertTrue(all(player["role"] != "hidden" for player in view["players"]))
        self.assertIsNone(game.waiting_for_action)

    async def test_each_special_role_receives_only_legal_night_targets(self) -> None:
        cases = {1: "investigate", 3: "night_kill", 13: "protect"}
        for seed, action in cases.items():
            game, token = await self.service.create(f"사용자{seed}", seed=seed)
            human = next(player for player in game.players if player.is_human)
            game.phase = Phase.NIGHT
            game.waiting_for_action = action
            view = self.engine.human_view(game)
            target_ids = {target["id"] for target in view["action"]["targets"]}
            if action in {"investigate", "night_kill"}:
                self.assertNotIn(human.id, target_ids)
            if action == "night_kill":
                mafia_ids = {player.id for player in game.players if player.role.value == "mafia"}
                self.assertTrue(target_ids.isdisjoint(mafia_ids))
            if action == "protect":
                self.assertIn(human.id, target_ids)
            await self.service.submit(game, token, action, target=next(iter(target_ids)))

    async def test_reply_relation_is_saved_and_ai_response_is_queued(self) -> None:
        game, token = await self.service.create("답장검증", seed=71)
        await self.advance_to_discussion(game, token)
        await self.service.submit(game, token, "speech", text="방금 말은 근거가 뭐야?")
        human_event = next(event for event in reversed(game.events) if event.actor == game.human_player_id)
        self.assertIn(human_event.id, game.reply_queue.values())
        await self.service.submit(
            game, token, "speech", text="이 말에 답할게.", reply_to=human_event.id
        )
        latest = next(event for event in reversed(game.events) if event.actor == game.human_player_id)
        self.assertEqual(latest.metadata["reply_to"], human_event.id)

    async def test_character_target_without_prior_message_is_preserved_and_moved_next(self) -> None:
        game, _ = await self.service.create("직접지목검증", seed=72)
        self.service._cancel_timeout(game.id)
        game.phase = Phase.DISCUSSION
        game.waiting_for_action = None
        ai_players = [player for player in game.players if not player.is_human]
        target = ai_players[-1]
        game.speaker_order = [player.id for player in ai_players]
        game.speaker_cursor = 0
        game.automation_task = "advance_text:speech"
        human = next(player for player in game.players if player.is_human)
        self.engine._event(
            game,
            "speech",
            "방금 판단을 설명해줘.",
            actor=human.id,
            target=target.id,
        )
        event = game.events[-1]
        self.service._queue_ai_response(game, event.id, from_human=True)
        self.assertEqual(event.target, target.id)
        self.assertEqual(game.speaker_order[game.speaker_cursor], target.id)

    async def test_nomination_vote_exposes_only_aggregate_tally(self) -> None:
        game, _ = await self.service.create("투표공개검증", seed=89)
        self.service._cancel_timeout(game.id)
        game.phase = Phase.NOMINATION_VOTE
        game.nomination_candidates = [
            p.id for p in game.players if p.alive and p.id != game.human_player_id
        ]
        target = next(player.id for player in game.players if player.id != game.human_player_id)
        await self.service._resolve_nomination_vote(game, target)
        self.assertEqual(game.last_votes, {})
        self.assertTrue(game.nomination_tally)
        self.assertEqual(self.engine.human_view(game)["pending_vote_reveal"], [])
        self.assertEqual(self.engine.human_view(game)["nomination_votes"], {})
        self.assertFalse(any(event.kind == "vote" for event in game.events))

    async def test_nomination_vote_has_no_public_reason_or_voter_identity(self) -> None:
        game, _ = await self.service.create("투표의견검증", seed=93)
        self.service._cancel_timeout(game.id)
        game.phase = Phase.NOMINATION_VOTE
        game.nomination_candidates = [
            p.id for p in game.players if p.alive and p.id != game.human_player_id
        ]
        target = next(player.id for player in game.players if player.id != game.human_player_id)
        await self.service._resolve_nomination_vote(game, target)
        public_text = " ".join(event.text for event in game.events)
        self.assertNotIn("별도 의견 없음", public_text)
        self.assertFalse(any(event.kind == "vote" for event in game.events))

    async def test_execution_vote_uses_majority_and_keeps_role_hidden(self) -> None:
        game, _ = await self.service.create("처형찬반검증", seed=95)
        self.service._cancel_timeout(game.id)
        candidate = next(p for p in game.players if not p.is_human)
        game.phase = Phase.EXECUTION_VOTE
        game.pending_elimination = candidate.id
        for actor in game.players:
            if actor.alive and actor.id != candidate.id:
                actor.suspicion[candidate.id] = 1.0
        await self.service._resolve_execution_vote(game, "approve")
        self.assertFalse(candidate.alive)
        event = next(event for event in reversed(game.events) if event.kind == "elimination")
        self.assertNotIn("역할", event.text)
        self.assertNotIn("revealed_role", event.metadata)
        self.assertEqual(self.engine.human_view(game)["execution_votes"], {})

    async def test_vote_has_grace_period_before_action_is_requested(self) -> None:
        game, _ = await self.service.create("투표유예검증", seed=111)
        self.service._cancel_timeout(game.id)
        game.phase = Phase.FINAL_STATEMENT
        game.waiting_for_action = None
        await self.service._begin_vote_grace(game)
        self.assertEqual(game.automation_task, "pre_vote_grace")
        self.assertIsNotNone(game.vote_grace_deadline)
        self.assertEqual(self.engine.human_view(game)["action"]["kind"], "speech")
        await self.service._wait_before_vote(game)
        self.assertEqual(game.phase, Phase.NOMINATION_VOTE)
        self.assertEqual(game.waiting_for_action, "nomination_vote")

    async def test_dead_human_keeps_human_game_automation_path(self) -> None:
        game, _ = await self.service.create("사망관전검증", seed=113)
        self.service._cancel_timeout(game.id)
        human = next(player for player in game.players if player.is_human)
        human.alive = False
        game.phase = Phase.DISCUSSION
        game.waiting_for_action = None
        game.automation_task = None
        self.service._start_dead_user_autoplay(game)
        self.assertEqual(game.automation_task, "advance_text:speech")

    async def test_police_investigation_records_exact_role(self) -> None:
        game, _ = await self.service.create("경찰결과검증", seed=1)
        self.service._cancel_timeout(game.id)
        human = next(player for player in game.players if player.is_human)
        self.assertEqual(human.role.value, "police")
        target = next(player for player in game.players if player.id != human.id)
        game.phase = Phase.NIGHT
        await self.service._resolve_night(game, "investigate", target.id)
        self.assertEqual(human.investigation_results[target.id], target.role.value)

    async def test_night_progress_announces_every_hidden_role_in_order(self) -> None:
        game, _ = await self.service.create("밤진행검증", seed=97)
        self.service._cancel_timeout(game.id)
        game.phase = Phase.NIGHT
        game.waiting_for_action = None
        await self.service._resolve_night(game, None, None)

        steps = [
            event.metadata.get("role_step")
            for event in game.events
            if event.kind == "night_progress"
        ]
        self.assertEqual(steps[-3:], ["mafia", "police", "doctor"])

    def test_rebuttal_extends_until_minimum_dialogue_amount(self) -> None:
        game = self.engine.create_game(seed=131, human_name="대화연장")
        game.phase = Phase.REBUTTAL
        game.conversation_state["rebuttal_cycle"] = 1
        speakers = [player for player in game.players if not player.is_human]
        for index in range(settings.day_min_dialogue_messages - 1):
            speaker = speakers[index % len(speakers)]
            self.engine._event(
                game,
                "rebuttal",
                f"{speaker.name}: 반론 {index}",
                actor=speaker.id,
                metadata={"grounding_version": 1},
            )
        self.assertTrue(self.service._should_extend_rebuttal(game))

        game.conversation_state["rebuttal_cycle"] = settings.max_rebuttal_cycles
        self.assertFalse(self.service._should_extend_rebuttal(game))
        game.conversation_state["rebuttal_cycle"] = 1

        self.engine._event(
            game,
            "rebuttal",
            "대화 최소량 도달",
            actor=speakers[0].id,
            metadata={"grounding_version": 1},
        )
        self.assertFalse(self.service._should_extend_rebuttal(game))


if __name__ == "__main__":
    unittest.main()
