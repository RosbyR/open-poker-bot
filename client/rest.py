"""The few REST calls the bot needs. The API key goes only in the Authorization header."""

from __future__ import annotations

import httpx


class RestClient:
    def __init__(self, base_url: str, api_key: str, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    async def _get(self, path: str) -> dict:
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            r = await c.get(self.base + path, headers=self._headers)
            r.raise_for_status()
            return r.json()

    async def active_game(self) -> dict:
        return await self._get("/api/me/active-game")

    async def leaderboard(self) -> dict:
        return await self._get("/api/season/leaderboard")

    async def current_season(self) -> dict:
        return await self._get("/api/season/current")

    def __repr__(self) -> str:  # never print the key
        return f"RestClient({self.base!r})"
