from __future__ import annotations

import json
import hmac
import logging
import secrets
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.agents import build_provider, chatku_ready
from src.config import settings
from src.game import GameEngine
from src.human_game import HumanGameService
from src.infrastructure.game_repository import postgres_games
from src.infrastructure.database import database_ready
from src.infrastructure.redis_store import redis_games
from src.models import GameState
from src.realtime import connections


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
STATIC_DIR = PROJECT_ROOT / "static"
engine = GameEngine(data_dir=str(PROJECT_ROOT / "data"), provider_factory=build_provider)
human_games = HumanGameService(engine)
logger = logging.getLogger(__name__)


async def get_or_restore_game(game_id: str) -> GameState:
    try:
        return engine.get(game_id)
    except KeyError:
        restored = await redis_games.load(game_id)
        if restored is None:
            try:
                restored = await postgres_games.load(game_id)
            except Exception as exc:
                logger.warning("PostgreSQL 게임 복구 실패: %s", exc)
                restored = None
        if restored is None:
            raise
        return engine.restore(restored)


async def publish_game(game: GameState, event_type: str = "game.updated") -> None:
    try:
        await postgres_games.save(game)
    except Exception as exc:
        logger.warning("PostgreSQL 게임 저장 실패, 실시간 진행을 계속합니다: %s", exc)
    await redis_games.save(game)
    payload = {
        "type": event_type,
        "game_id": game.id,
        "state": engine.public_view(game, omniscient=False),
    }
    await redis_games.publish(game.id, payload)
    await connections.broadcast(game.id, payload)

app = FastAPI(title="Mafia Night", version="2.0.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class CreateGameRequest(BaseModel):
    seed: int = Field(default=settings.game_seed, ge=0, le=2_147_483_647)


class JoinGameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=20)
    seed: int | None = Field(default=None, ge=0, le=2_147_483_647)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("이름을 입력해 주세요.")
        if any(char in value for char in "<>\x00"):
            raise ValueError("이름에 사용할 수 없는 문자가 있습니다.")
        return value


class HumanActionRequest(BaseModel):
    kind: str
    text: str | None = Field(default=None, max_length=500)
    target: str | None = None
    reply_to: str | None = Field(default=None, max_length=64)


def require_game_token(token: str | None) -> str:
    if not token:
        raise HTTPException(status_code=401, detail="게임 세션 토큰이 필요합니다.")
    return token


def require_admin_api_key(x_admin_key: str | None = Header(default=None)) -> None:
    if not settings.admin_api_key:
        raise HTTPException(status_code=503, detail="관리 API가 비활성화되어 있습니다.")
    if not x_admin_key or not hmac.compare_digest(x_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=403, detail="관리 API 키가 올바르지 않습니다.")


async def enforce_rate_limit(request: Request, scope: str, limit: int) -> None:
    identifier = request.client.host if request.client else "unknown"
    if not await redis_games.allow_request(scope, identifier, limit):
        raise HTTPException(status_code=429, detail="요청이 너무 많습니다. 잠시 후 다시 시도해 주세요.")


def reject_human_game(game: GameState) -> None:
    if game.mode == "human":
        raise HTTPException(status_code=403, detail="인간 참여 게임은 전용 API를 사용해야 합니다.")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict:
    return {
        "ok": True,
        "service_mode": settings.service_mode,
        "provider": settings.agent_provider,
        "players": 8,
        "roles": {"mafia": 2, "police": 1, "doctor": 1, "citizen": 4},
    }


@app.get("/api/health/ready")
async def readiness() -> JSONResponse:
    database_ok, database_detail = await database_ready()
    redis_ok, redis_detail = await redis_games.ready()
    chatku_ok, chatku_detail = await chatku_ready()
    chatku_ok = settings.llm_provider == "chatku" and chatku_ok
    checks = {
        "chatku": {"ok": chatku_ok, "detail": chatku_detail},
        "postgresql": {"ok": database_ok, "detail": database_detail},
        "redis": {"ok": redis_ok, "detail": redis_detail},
    }
    ready = all(check["ok"] for check in checks.values()) if settings.service_mode else True
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"ready": ready, "service_mode": settings.service_mode, "checks": checks},
    )


@app.post("/api/games")
async def create_game(
    body: CreateGameRequest,
    _: None = Depends(require_admin_api_key),
) -> dict:
    game = engine.create_game(seed=body.seed)
    await publish_game(game, "game.created")
    return engine.public_view(game, omniscient=False)


@app.post("/api/play")
async def join_human_game(body: JoinGameRequest, request: Request) -> dict:
    await enforce_rate_limit(request, "create-play", settings.play_rate_limit_per_minute)
    # 클라이언트가 시드를 지정하지 않으면 역할·좌석·성향을 매번 새로 섞는다.
    seed = body.seed if body.seed is not None else secrets.randbelow(2_147_483_648)
    game, token = await human_games.create(body.name, seed)
    return {"game_id": game.id, "token": token, "state": engine.human_view(game)}


@app.get("/api/play/{game_id}")
async def get_human_game(
    game_id: str,
    x_game_token: str | None = Header(default=None),
) -> dict:
    token = require_game_token(x_game_token)
    try:
        game = await get_or_restore_game(game_id)
        human_games.authenticate(game, token)
        human_games.resume(game)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="게임을 찾을 수 없습니다.") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return engine.human_view(game)


@app.post("/api/play/{game_id}/actions")
async def submit_human_action(
    game_id: str,
    body: HumanActionRequest,
    request: Request,
    x_game_token: str | None = Header(default=None),
) -> dict:
    await enforce_rate_limit(request, "human-action", 120)
    token = require_game_token(x_game_token)
    try:
        game = await get_or_restore_game(game_id)
        async with redis_games.lock(game_id):
            await human_games.submit(
                game,
                token,
                body.kind,
                text=body.text,
                target=body.target,
                reply_to=body.reply_to,
            )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="게임을 찾을 수 없습니다.") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return engine.human_view(game)


@app.get("/api/games/{game_id}")
async def get_game(
    game_id: str,
    omniscient: bool = Query(default=False),
    _: None = Depends(require_admin_api_key),
) -> dict:
    try:
        game = await get_or_restore_game(game_id)
        reject_human_game(game)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return engine.public_view(game, omniscient=omniscient)


@app.post("/api/games/{game_id}/step")
async def step_game(
    game_id: str,
    omniscient: bool = Query(default=False),
    _: None = Depends(require_admin_api_key),
) -> dict:
    try:
        await get_or_restore_game(game_id)
        reject_human_game(engine.get(game_id))
        async with redis_games.lock(game_id):
            game = await engine.step(game_id)
            await publish_game(game, "phase.changed")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"게임 진행 오류: {exc}") from exc
    return engine.public_view(game, omniscient=omniscient)


@app.post("/api/games/{game_id}/run")
async def run_game(
    game_id: str,
    omniscient: bool = Query(default=False),
    _: None = Depends(require_admin_api_key),
) -> dict:
    try:
        await get_or_restore_game(game_id)
        reject_human_game(engine.get(game_id))
        async with redis_games.lock(game_id):
            game = await engine.run_until_finished(game_id)
            await publish_game(game, "game.finished" if game.winner else "game.updated")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"게임 진행 오류: {exc}") from exc
    return engine.public_view(game, omniscient=omniscient)


@app.get("/api/games/{game_id}/logs")
async def get_logs(
    game_id: str,
    _: None = Depends(require_admin_api_key),
) -> list[dict]:
    try:
        game = await get_or_restore_game(game_id)
        reject_human_game(game)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return [event.model_dump(mode="json") for event in game.events]


@app.get("/api/games/{game_id}/export")
async def export_game(
    game_id: str,
    omniscient: bool = Query(default=False),
    _: None = Depends(require_admin_api_key),
) -> Response:
    try:
        game = await get_or_restore_game(game_id)
        reject_human_game(game)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    payload = engine.public_view(game, omniscient=omniscient)
    return Response(
        content=json.dumps(payload, ensure_ascii=False, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="agent-mafia-{game_id}.json"'},
    )


@app.websocket("/ws/games/{game_id}")
async def game_websocket(websocket: WebSocket, game_id: str) -> None:
    try:
        game = await get_or_restore_game(game_id)
        if game.mode == "human":
            await websocket.close(code=4403, reason="인간 참여 게임은 전용 연결이 필요합니다.")
            return
    except KeyError:
        await websocket.close(code=4404, reason="게임을 찾을 수 없습니다.")
        return

    await connections.connect(game_id, websocket)
    await websocket.send_json({
        "type": "game.snapshot",
        "game_id": game_id,
        "state": engine.public_view(game, omniscient=False),
    })
    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
    except WebSocketDisconnect:
        connections.disconnect(game_id, websocket)


@app.websocket("/ws/play/{game_id}")
async def human_game_websocket(websocket: WebSocket, game_id: str) -> None:
    protocols = [
        value.strip()
        for value in websocket.headers.get("sec-websocket-protocol", "").split(",")
        if value.strip()
    ]
    token = protocols[1] if len(protocols) >= 2 and protocols[0] == "game-token" else ""
    try:
        game = await get_or_restore_game(game_id)
        human_games.authenticate(game, token)
        human_games.resume(game)
    except (KeyError, PermissionError):
        await websocket.close(code=4403, reason="게임 세션이 올바르지 않습니다.")
        return
    await connections.connect(game_id, websocket, subprotocol="game-token")
    await websocket.send_json({
        "type": "game.snapshot",
        "game_id": game_id,
        "state": engine.human_view(game),
    })
    try:
        while True:
            message = await websocket.receive_json()
            if message.get("type") == "ping":
                await websocket.send_json({"type": "pong"})
            elif message.get("type") == "draft.status":
                await human_games.set_drafting(game, token, bool(message.get("active")))
    except WebSocketDisconnect:
        connections.disconnect(game_id, websocket)
        try:
            await human_games.set_drafting(game, token, False)
        except (KeyError, PermissionError):
            pass
