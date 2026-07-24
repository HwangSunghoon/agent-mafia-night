from __future__ import annotations

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    service_mode: bool = env_bool("SERVICE_MODE", False)
    llm_provider: str = os.getenv("LLM_PROVIDER", os.getenv("AGENT_PROVIDER", "rule_based"))
    chatku_base_url: str = os.getenv("CHATKU_BASE_URL", os.getenv("LLM_BASE_URL", ""))
    chatku_api_key: str = os.getenv("CHATKU_API_KEY", os.getenv("LLM_API_KEY", ""))
    chatku_model: str = os.getenv("CHATKU_MODEL", os.getenv("LLM_MODEL", ""))
    chatku_analysis_model: str = os.getenv(
        "CHATKU_ANALYSIS_MODEL", os.getenv("CHATKU_MODEL", os.getenv("LLM_MODEL", ""))
    )
    chatku_dialogue_model: str = os.getenv(
        "CHATKU_DIALOGUE_MODEL", os.getenv("CHATKU_MODEL", os.getenv("LLM_MODEL", ""))
    )
    chatku_decision_model: str = os.getenv(
        "CHATKU_DECISION_MODEL", os.getenv("CHATKU_MODEL", os.getenv("LLM_MODEL", ""))
    )
    chatku_timeout_seconds: float = float(os.getenv("CHATKU_TIMEOUT_SECONDS", "90"))
    chatku_max_retries: int = int(os.getenv("CHATKU_MAX_RETRIES", "3"))
    chatku_pipeline_retries: int = int(os.getenv("CHATKU_PIPELINE_RETRIES", "1"))
    chatku_temperature: float = float(os.getenv("CHATKU_TEMPERATURE", "0.8"))
    chatku_analysis_temperature: float = float(os.getenv("CHATKU_ANALYSIS_TEMPERATURE", "0.25"))
    chatku_dialogue_temperature: float = float(os.getenv("CHATKU_DIALOGUE_TEMPERATURE", "0.82"))
    chatku_decision_temperature: float = float(os.getenv("CHATKU_DECISION_TEMPERATURE", "0.3"))
    chatku_max_concurrency: int = int(os.getenv("CHATKU_MAX_CONCURRENCY", "5"))
    ai_turn_timeout_seconds: float = float(os.getenv("AI_TURN_TIMEOUT_SECONDS", "60"))
    database_url: str = os.getenv("DATABASE_URL", "")
    redis_url: str = os.getenv("REDIS_URL", "")
    redis_game_ttl_seconds: int = int(os.getenv("REDIS_GAME_TTL_SECONDS", "86400"))
    redis_lock_timeout_seconds: int = int(os.getenv("REDIS_LOCK_TIMEOUT_SECONDS", "900"))
    secret_key: str = os.getenv("SECRET_KEY", "change-me-in-production")
    admin_api_key: str = os.getenv("ADMIN_API_KEY", "")
    play_rate_limit_per_minute: int = int(os.getenv("PLAY_RATE_LIMIT_PER_MINUTE", "10"))
    fast_game: bool = env_bool("FAST_GAME", False)
    ai_message_delay_min: float = float(os.getenv("AI_MESSAGE_DELAY_MIN", "3.8"))
    ai_message_delay_max: float = float(os.getenv("AI_MESSAGE_DELAY_MAX", "5.8"))
    day_min_dialogue_messages: int = int(os.getenv("DAY_MIN_DIALOGUE_MESSAGES", "12"))
    # 최초 반론 뒤 추가 반론은 한 번까지만 허용한다.
    max_rebuttal_cycles: int = int(os.getenv("MAX_REBUTTAL_CYCLES", "2"))
    vote_reveal_delay_seconds: float = float(os.getenv("VOTE_REVEAL_DELAY_SECONDS", "2.2"))
    night_role_step_delay_seconds: float = float(
        os.getenv("NIGHT_ROLE_STEP_DELAY_SECONDS", "2.8")
    )
    night_result_delay_seconds: float = float(os.getenv("NIGHT_RESULT_DELAY_SECONDS", "4.8"))
    morning_reveal_delay_seconds: float = float(os.getenv("MORNING_REVEAL_DELAY_SECONDS", "2.2"))
    vote_grace_seconds: int = int(os.getenv("VOTE_GRACE_SECONDS", "10"))
    vote_grace_max_extension_seconds: int = int(os.getenv("VOTE_GRACE_MAX_EXTENSION_SECONDS", "20"))
    speech_timeout_seconds: int = int(os.getenv("SPEECH_TIMEOUT_SECONDS", "60"))
    rebuttal_timeout_seconds: int = int(os.getenv("REBUTTAL_TIMEOUT_SECONDS", "30"))
    vote_timeout_seconds: int = int(os.getenv("VOTE_TIMEOUT_SECONDS", "30"))
    night_action_timeout_seconds: int = int(os.getenv("NIGHT_ACTION_TIMEOUT_SECONDS", "30"))
    game_seed: int = int(os.getenv("GAME_SEED", "42"))
    prompt_version: str = os.getenv("PROMPT_VERSION", "v8-role-claim-stability")

    @property
    def agent_provider(self) -> str:
        """기존 health API와의 하위 호환성."""
        return self.llm_provider


settings = Settings()
