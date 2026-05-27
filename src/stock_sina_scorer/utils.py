from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass


USER_AGENTS = [
    # 少量轮换即可；可自行扩展
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36",
]


def pick_ua() -> str:
    return random.choice(USER_AGENTS)


@dataclass
class RateLimiter:
    """
    简单全局速率限制：保证平均不超过 max_rps（requests per second）。

    说明：
    - 这是“节流”而不是严格令牌桶；对本场景（防限流）足够。
    """

    max_rps: float
    _lock: asyncio.Lock | None = None
    _last_ts: float = 0.0

    async def wait(self) -> None:
        if self.max_rps <= 0:
            return
        if self._lock is None:
            self._lock = asyncio.Lock()

        min_interval = 1.0 / self.max_rps
        async with self._lock:
            now = time.monotonic()
            delta = now - self._last_ts
            if delta < min_interval:
                await asyncio.sleep(min_interval - delta)
            self._last_ts = time.monotonic()


async def sleep_jitter(base: float, jitter: float = 0.25) -> None:
    await asyncio.sleep(base * (1 + random.uniform(-jitter, jitter)))
