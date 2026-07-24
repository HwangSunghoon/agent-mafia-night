from __future__ import annotations

import argparse
import asyncio
import json
import re
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher

from src.agents import ChatKUAgentProvider, MockAgentProvider, build_provider
from src.game import GameEngine
from src.models import GameState


SPEECH_KINDS = {"speech", "reaction", "rebuttal", "final_statement"}


@dataclass
class GameQuality:
    game_id: str
    seed: int
    winner: str | None
    rounds: int
    speech_count: int
    duplicate_pairs: int
    duplicate_rate: float
    invalid_evidence_count: int
    dead_target_count: int
    fallback_rate: float
    safe_fallback_rate: float
    speech_act_repeat_rate: float
    speech_act_diversity: int
    question_answer_rate: float
    position_change_explanation_rate: float
    max_target_concentration: float
    average_distinct_targets_per_round: float
    reused_evidence_count: int
    question_chain_count: int
    silent_accusation_count: int
    moderator_style_count: int


def _statement(text: str) -> str:
    return re.sub(r"^[^:]{1,20}:\s*", "", text).strip()


def evaluate_game(game: GameState) -> GameQuality:
    speeches = [event for event in game.events if event.kind in SPEECH_KINDS]
    duplicate_pairs = 0
    for index, event in enumerate(speeches):
        current = _statement(event.text)
        recent = speeches[max(0, index - 4):index]
        if any(
            SequenceMatcher(None, current, _statement(previous.text)).ratio() >= 0.72
            for previous in recent
        ):
            duplicate_pairs += 1

    prior_events: dict[str, str | None] = {}
    invalid_evidence_count = 0
    alive_ids = {player.id for player in game.players}
    dead_target_count = 0
    for event in game.events:
        if event.kind in SPEECH_KINDS:
            for player_id, event_ids in event.metadata.get("evidence_by_player", {}).items():
                invalid_evidence_count += sum(
                    prior_events.get(event_id) != player_id for event_id in event_ids
                )
            if event.target and event.target not in alive_ids:
                dead_target_count += 1
        if event.kind in {"elimination", "night_kill"} and event.target:
            alive_ids.discard(event.target)
        prior_events[event.id] = event.actor

    calls = game.llm_calls
    fallback_count = sum(bool(call.get("fallback_used")) for call in calls)
    safe_fallback_count = sum(bool(call.get("safe_fallback_used")) for call in calls)
    acts_by_actor: dict[str, list[str]] = {}
    all_acts: set[str] = set()
    repeated_acts = 0
    act_transitions = 0
    for event in speeches:
        speech_act = event.metadata.get("speech_act")
        if not event.actor or not speech_act:
            continue
        history = acts_by_actor.setdefault(event.actor, [])
        if history:
            act_transitions += 1
            if history[-1] == speech_act:
                repeated_acts += 1
        history.append(speech_act)
        all_acts.add(speech_act)
    question_hooks = [hook for hook in game.conversation_hooks if hook.kind == "question"]
    change_hooks = [hook for hook in game.conversation_hooks if hook.kind == "changed_position"]
    target_concentrations: list[float] = []
    targets_by_round: dict[int, set[str]] = {}
    for round_number in {event.round for event in speeches}:
        round_targets = [
            event.metadata.get("suspicion_target") or event.target
            for event in speeches
            if event.round == round_number
            and (event.metadata.get("suspicion_target") or event.target)
        ]
        targets_by_round[round_number] = set(round_targets)
        for index in range(len(round_targets)):
            window = round_targets[max(0, index - 5):index + 1]
            if len(window) >= 3:
                target_concentrations.append(
                    max(Counter(window).values()) / len(window)
                )
    cited_by_actor: dict[str, set[str]] = {}
    reused_evidence_count = 0
    for event in speeches:
        if not event.actor:
            continue
        cited = {
            event_id
            for event_ids in event.metadata.get("evidence_by_player", {}).values()
            for event_id in event_ids
        }
        prior = cited_by_actor.setdefault(event.actor, set())
        reused_evidence_count += len(cited & prior)
        prior.update(cited)
    question_chain_count = sum(
        bool(event.metadata.get("requires_response"))
        and int(event.metadata.get("thread_depth", 0)) >= 2
        for event in speeches
    )
    spoken_so_far: set[str] = set()
    silent_accusation_count = 0
    moderator_style_count = 0
    for event in speeches:
        speech_act = event.metadata.get("speech_act")
        target = event.metadata.get("suspicion_target") or event.target
        if (
            target
            and target not in spoken_so_far
            and speech_act in {"accuse", "challenge", "provoke", "commit_vote"}
        ):
            silent_accusation_count += 1
        if ChatKUAgentProvider._sounds_like_moderator(_statement(event.text)):
            moderator_style_count += 1
        if event.actor:
            spoken_so_far.add(event.actor)
    return GameQuality(
        game_id=game.id,
        seed=game.seed,
        winner=game.winner,
        rounds=game.round,
        speech_count=len(speeches),
        duplicate_pairs=duplicate_pairs,
        duplicate_rate=round(duplicate_pairs / max(1, len(speeches)), 4),
        invalid_evidence_count=invalid_evidence_count,
        dead_target_count=dead_target_count,
        fallback_rate=round(fallback_count / max(1, len(calls)), 4),
        safe_fallback_rate=round(safe_fallback_count / max(1, len(calls)), 4),
        speech_act_repeat_rate=round(repeated_acts / max(1, act_transitions), 4),
        speech_act_diversity=len(all_acts),
        question_answer_rate=round(
            sum(hook.resolution == "answered" for hook in question_hooks)
            / len(question_hooks) if question_hooks else 1.0,
            4,
        ),
        position_change_explanation_rate=round(
            sum(hook.resolution == "answered" for hook in change_hooks)
            / len(change_hooks) if change_hooks else 1.0,
            4,
        ),
        max_target_concentration=round(max(target_concentrations, default=0.0), 4),
        average_distinct_targets_per_round=round(
            sum(len(targets) for targets in targets_by_round.values())
            / max(1, len(targets_by_round)),
            4,
        ),
        reused_evidence_count=reused_evidence_count,
        question_chain_count=question_chain_count,
        silent_accusation_count=silent_accusation_count,
        moderator_style_count=moderator_style_count,
    )


async def run_evaluation(game_count: int, provider_name: str) -> dict:
    provider_factory = build_provider if provider_name == "chatku" else MockAgentProvider
    results: list[GameQuality] = []
    with tempfile.TemporaryDirectory() as data_dir:
        for seed in range(1, game_count + 1):
            engine = GameEngine(data_dir=data_dir, provider_factory=provider_factory)
            game = engine.create_game(seed=seed)
            await engine.run_until_finished(game.id)
            results.append(evaluate_game(game))

    winners = Counter(result.winner for result in results)
    return {
        "games": game_count,
        "provider": provider_name,
        "win_rates": {
            str(winner): round(count / max(1, game_count), 4)
            for winner, count in winners.items()
        },
        "average_rounds": round(sum(item.rounds for item in results) / max(1, game_count), 2),
        "average_duplicate_rate": round(
            sum(item.duplicate_rate for item in results) / max(1, game_count), 4
        ),
        "invalid_evidence_total": sum(item.invalid_evidence_count for item in results),
        "dead_target_total": sum(item.dead_target_count for item in results),
        "average_fallback_rate": round(
            sum(item.fallback_rate for item in results) / max(1, game_count), 4
        ),
        "average_safe_fallback_rate": round(
            sum(item.safe_fallback_rate for item in results) / max(1, game_count), 4
        ),
        "average_speech_act_repeat_rate": round(
            sum(item.speech_act_repeat_rate for item in results) / max(1, game_count), 4
        ),
        "average_speech_act_diversity": round(
            sum(item.speech_act_diversity for item in results) / max(1, game_count), 2
        ),
        "average_question_answer_rate": round(
            sum(item.question_answer_rate for item in results) / max(1, game_count), 4
        ),
        "average_position_change_explanation_rate": round(
            sum(item.position_change_explanation_rate for item in results) / max(1, game_count), 4
        ),
        "average_max_target_concentration": round(
            sum(item.max_target_concentration for item in results) / max(1, game_count), 4
        ),
        "average_distinct_targets_per_round": round(
            sum(item.average_distinct_targets_per_round for item in results) / max(1, game_count), 4
        ),
        "reused_evidence_total": sum(item.reused_evidence_count for item in results),
        "question_chain_total": sum(item.question_chain_count for item in results),
        "silent_accusation_total": sum(item.silent_accusation_count for item in results),
        "moderator_style_total": sum(item.moderator_style_count for item in results),
        "results": [asdict(item) for item in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Agent Mafia multi-game quality evaluation")
    parser.add_argument("--games", type=int, default=50)
    parser.add_argument("--provider", choices=("rule", "chatku"), default="rule")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    report = asyncio.run(run_evaluation(max(1, args.games), args.provider))
    if args.summary_only:
        report.pop("results", None)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
