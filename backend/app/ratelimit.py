"""Small in-process sliding-window limiter. Enough for one API replica; use Redis behind several."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, status


class SlidingWindow:
    def __init__(self, limit: int, window_s: float):
        self.limit, self.window_s = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def _prune(self, q: deque[float], now: float) -> None:
        while q and now - q[0] > self.window_s:
            q.popleft()

    def hit(self, key: str) -> bool:
        """Record a hit; False when the key is over its limit."""
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            self._prune(q, now)
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True

    def blocked(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            self._prune(q, now)
            return len(q) >= self.limit

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def too_many() -> HTTPException:
    return HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many requests, try again later")


def client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


login_ip = SlidingWindow(20, 60)          # any login attempt per IP
login_failures = SlidingWindow(5, 15 * 60)  # failed attempts per phone number
chat_user = SlidingWindow(20, 60)          # chat messages per patient
