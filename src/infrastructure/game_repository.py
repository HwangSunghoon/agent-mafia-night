from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import func, select

from src.infrastructure.database import (
    GameEventRow,
    GamePlayerRow,
    GameRow,
    LlmCallRow,
    VoteRow,
    session_factory,
)
from src.models import GameState, Phase


class PostgresGameRepository:
    @property
    def enabled(self) -> bool:
        return session_factory is not None

    async def save(self, game: GameState) -> None:
        if session_factory is None:
            return
        now = datetime.now(timezone.utc)
        async with session_factory() as session:
            row = await session.get(GameRow, game.id)
            if row is None:
                row = GameRow(
                    id=game.id,
                    mode=game.mode,
                    status="finished" if game.phase == Phase.FINISHED else "running",
                    current_round=game.round,
                    current_phase=game.phase.value,
                    settings_json={"seed": game.seed},
                    state_json=game.model_dump(mode="json"),
                    winner=game.winner,
                    started_at=now,
                    finished_at=now if game.phase == Phase.FINISHED else None,
                )
                session.add(row)
            else:
                row.status = "finished" if game.phase == Phase.FINISHED else "running"
                row.current_round = game.round
                row.current_phase = game.phase.value
                row.state_json = game.model_dump(mode="json")
                row.winner = game.winner
                if game.phase == Phase.FINISHED and row.finished_at is None:
                    row.finished_at = now

            existing_players = {
                player_row.seat_number: player_row
                for player_row in (
                    await session.scalars(select(GamePlayerRow).where(GamePlayerRow.game_id == game.id))
                ).all()
            }
            for seat, player in enumerate(game.players, start=1):
                player_row = existing_players.get(seat)
                public_state = {
                    "alive": player.alive,
                    "role_claim": player.role_claim,
                    "public_claims": player.public_claims,
                }
                private_state = player.model_dump(mode="json")
                if player_row is None:
                    session.add(GamePlayerRow(
                        id=str(uuid4()),
                        game_id=game.id,
                        name=player.name,
                        role=player.role.value,
                        alive=player.alive,
                        seat_number=seat,
                        public_state=public_state,
                        private_state=private_state,
                    ))
                else:
                    player_row.alive = player.alive
                    player_row.public_state = public_state
                    player_row.private_state = private_state

            event_count = await session.scalar(
                select(func.count(GameEventRow.id)).where(GameEventRow.game_id == game.id)
            ) or 0
            for sequence, event in enumerate(game.events[event_count:], start=event_count + 1):
                session.add(GameEventRow(
                    game_id=game.id,
                    round=event.round,
                    phase=event.phase.value,
                    event_type=event.kind,
                    actor_id=event.actor,
                    target_id=event.target,
                    public_payload={"text": event.text, "metadata": event.metadata},
                    private_payload={},
                    sequence_number=sequence,
                ))

            call_count = await session.scalar(
                select(func.count(LlmCallRow.id)).where(LlmCallRow.game_id == game.id)
            ) or 0
            for call in game.llm_calls[call_count:]:
                session.add(LlmCallRow(
                    game_id=game.id,
                    player_id=call.get("player_id"),
                    request_type=call.get("request_type", "unknown"),
                    provider=call.get("provider", "unknown"),
                    model=call.get("model", ""),
                    latency_ms=round(call.get("latency_ms", 0)),
                    success=bool(call.get("success")),
                    retry_count=int(call.get("retry_count", 0)),
                    fallback_used=bool(call.get("fallback_used")),
                    token_usage=call.get("token_usage", {}),
                    error_code=call.get("error_code"),
                    prompt_version=call.get("prompt_version", game.prompt_version),
                    validation_retry_count=int(call.get("validation_retry_count", 0)),
                    safe_fallback_used=bool(call.get("safe_fallback_used")),
                ))

            for voter_id, target_id in game.last_votes.items():
                existing_vote = await session.scalar(select(VoteRow.id).where(
                    VoteRow.game_id == game.id,
                    VoteRow.round == game.round,
                    VoteRow.voter_id == voter_id,
                ))
                if existing_vote is None:
                    session.add(VoteRow(
                        game_id=game.id,
                        round=game.round,
                        voter_id=voter_id,
                        target_id=target_id,
                        reason="",
                    ))
            await session.commit()

    async def load(self, game_id: str) -> GameState | None:
        if session_factory is None:
            return None
        async with session_factory() as session:
            result = await session.execute(select(GameRow.state_json).where(GameRow.id == game_id))
            state = result.scalar_one_or_none()
            return GameState.model_validate(state) if state else None


postgres_games = PostgresGameRepository()
