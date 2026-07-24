from __future__ import annotations

import asyncio
import json
import hashlib
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from src.config import settings
from src.models import GameState


logger = logging.getLogger(__name__)


class RedisGameStore:
    def __init__(self) -> None:
        self._client = None
        self._early_death_streaks: dict[str, int] = {}
        self._local_locks: dict[str, asyncio.Lock] = {}

    def _warn(self, operation: str, exc: Exception) -> None:
        logger.warning("Redis %s 실패, 로컬 동작으로 계속합니다: %s", operation, exc)

    @staticmethod
    def _player_history_key(name: str) -> str:
        normalized = " ".join(name.casefold().split())
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        return f"player-history:{digest}:early-deaths"

    async def early_death_streak(self, name: str) -> int:
        key = self._player_history_key(name)
        client = await self.client()
        if client is None:
            return self._early_death_streaks.get(key, 0)
        try:
            value = await client.get(key)
            return int(value or 0)
        except Exception as exc:
            self._warn("플레이어 기록 조회", exc)
            return self._early_death_streaks.get(key, 0)

    async def record_game_survival(self, name: str, early_death: bool) -> None:
        """동일 이름의 최근 초반 사망만 짧게 누적한다."""
        key = self._player_history_key(name)
        client = await self.client()
        if client is None:
            self._early_death_streaks[key] = (
                min(self._early_death_streaks.get(key, 0) + 1, 3) if early_death else 0
            )
            return
        try:
            if early_death:
                value = min(int(await client.get(key) or 0) + 1, 3)
                await client.set(key, value, ex=60 * 60 * 24 * 7)
            else:
                await client.delete(key)
        except Exception as exc:
            self._warn("플레이어 기록 저장", exc)
            self._early_death_streaks[key] = (
                min(self._early_death_streaks.get(key, 0) + 1, 3) if early_death else 0
            )

    @property
    def enabled(self) -> bool:
        return bool(settings.redis_url)

    async def client(self):
        if self._client is None:
            if not self.enabled:
                return None
            from redis.asyncio import Redis

            self._client = Redis.from_url(settings.redis_url, decode_responses=True)
        return self._client

    async def save(self, game: GameState) -> None:
        client = await self.client()
        if client is None:
            return
        try:
            await client.set(
                f"game:{game.id}",
                game.model_dump_json(),
                ex=settings.redis_game_ttl_seconds,
            )
        except Exception as exc:
            self._warn("게임 저장", exc)

    async def load(self, game_id: str) -> GameState | None:
        client = await self.client()
        if client is None:
            return None
        try:
            value = await client.get(f"game:{game_id}")
            return GameState.model_validate_json(value) if value else None
        except Exception as exc:
            self._warn("게임 조회", exc)
            return None

    @asynccontextmanager
    async def lock(self, game_id: str) -> AsyncIterator[None]:
        client = await self.client()
        if client is None:
            yield
            return
        lock = client.lock(
            f"game-lock:{game_id}",
            timeout=settings.redis_lock_timeout_seconds,
            blocking_timeout=10,
        )
        try:
            acquired = await lock.acquire()
        except Exception as exc:
            self._warn("분산 락 획득", exc)
            local_lock = self._local_locks.setdefault(game_id, asyncio.Lock())
            async with local_lock:
                yield
            return
        if not acquired:
            raise TimeoutError("게임 실행 락을 획득하지 못했습니다.")
        try:
            yield
        finally:
            try:
                await lock.release()
            except Exception as exc:
                self._warn("분산 락 해제", exc)

    async def publish(self, game_id: str, event: dict) -> None:
        client = await self.client()
        if client is not None:
            try:
                await client.publish(f"game-events:{game_id}", json.dumps(event, ensure_ascii=False))
            except Exception as exc:
                self._warn("이벤트 발행", exc)

    async def allow_request(
        self,
        scope: str,
        identifier: str,
        limit: int,
        window_seconds: int = 60,
    ) -> bool:
        digest = hashlib.sha256(identifier.encode("utf-8")).hexdigest()
        key = f"rate-limit:{scope}:{digest}"
        client = await self.client()
        if client is None:
            return True
        try:
            count = await client.incr(key)
            if count == 1:
                await client.expire(key, window_seconds)
            return count <= limit
        except Exception as exc:
            self._warn("요청 제한", exc)
            return True

    async def ready(self) -> tuple[bool, str]:
        if not self.enabled:
            return False, "REDIS_URL이 설정되지 않았습니다."
        try:
            client = await self.client()
            await client.ping()
            return True, "connected"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {str(exc)[:160]}"


redis_games = RedisGameStore()
