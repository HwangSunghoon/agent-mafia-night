from __future__ import annotations

from collections import defaultdict

from fastapi import WebSocket


class GameConnectionManager:
    def __init__(self) -> None:
        self.connections: dict[str, set[WebSocket]] = defaultdict(set)

    async def connect(
        self,
        game_id: str,
        websocket: WebSocket,
        subprotocol: str | None = None,
    ) -> None:
        await websocket.accept(subprotocol=subprotocol)
        self.connections[game_id].add(websocket)

    def disconnect(self, game_id: str, websocket: WebSocket) -> None:
        self.connections[game_id].discard(websocket)
        if not self.connections[game_id]:
            self.connections.pop(game_id, None)

    async def broadcast(self, game_id: str, payload: dict) -> None:
        dead: list[WebSocket] = []
        for websocket in tuple(self.connections.get(game_id, ())):
            try:
                await websocket.send_json(payload)
            except Exception:
                dead.append(websocket)
        for websocket in dead:
            self.disconnect(game_id, websocket)


connections = GameConnectionManager()
