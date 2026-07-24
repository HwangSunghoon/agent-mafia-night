import tempfile
import unittest

from src.agents import MockAgentProvider
from src.game import GameEngine
from src.quality_eval import evaluate_game


class QualityEvaluationTests(unittest.IsolatedAsyncioTestCase):
    async def test_completed_game_produces_quality_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as data_dir:
            engine = GameEngine(data_dir=data_dir, provider_factory=MockAgentProvider)
            game = engine.create_game(seed=301)
            await engine.run_until_finished(game.id)
        result = evaluate_game(game)
        self.assertGreater(result.speech_count, 0)
        self.assertEqual(result.invalid_evidence_count, 0)
        self.assertEqual(result.dead_target_count, 0)
        self.assertGreaterEqual(result.duplicate_rate, 0)
        self.assertGreaterEqual(result.speech_act_diversity, 1)
        self.assertGreaterEqual(result.speech_act_repeat_rate, 0)
        self.assertGreaterEqual(result.question_answer_rate, 0)
        self.assertGreaterEqual(result.max_target_concentration, 0)
        self.assertGreaterEqual(result.average_distinct_targets_per_round, 0)
        self.assertGreaterEqual(result.reused_evidence_count, 0)
        self.assertGreaterEqual(result.question_chain_count, 0)
        self.assertGreaterEqual(result.silent_accusation_count, 0)
        self.assertGreaterEqual(result.moderator_style_count, 0)
