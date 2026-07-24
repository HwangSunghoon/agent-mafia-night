from __future__ import annotations

from abc import ABC, abstractmethod

from src.models import AgentExecutionVote, AgentSpeech, AgentVote, GameState, Player


class AgentProvider(ABC):
    """Game Engine이 의존하는 Agent 포트.

    구현체는 ChatKU, 규칙 기반 fallback 등 어떤 외부 시스템이든 가능하며,
    엔진은 이 인터페이스 밖의 LLM 세부사항을 알지 못한다.
    """

    @abstractmethod
    async def speak(
        self,
        state: GameState,
        actor: Player,
        rebuttal: bool = False,
    ) -> AgentSpeech:
        raise NotImplementedError

    @abstractmethod
    async def vote(self, state: GameState, actor: Player) -> AgentVote:
        raise NotImplementedError

    @abstractmethod
    async def decide_execution(
        self, state: GameState, actor: Player, candidate_id: str
    ) -> AgentExecutionVote:
        raise NotImplementedError

    @abstractmethod
    async def choose_night_target(self, state: GameState, actor: Player) -> str:
        raise NotImplementedError

    @abstractmethod
    async def choose_investigation_target(self, state: GameState, actor: Player) -> str:
        raise NotImplementedError

    @abstractmethod
    async def choose_protection_target(self, state: GameState, actor: Player) -> str:
        raise NotImplementedError

    def drain_call_records(self) -> list[dict]:
        """운영 로그로 옮길 호출 메타데이터를 반환하고 내부 버퍼를 비운다."""
        return []
