"""Trust & safety helpers: per-agent rate limiting and lightweight content moderation."""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from functools import lru_cache

from config import get_settings


class SlidingWindowRateLimiter:
    """In-memory sliding-window limiter (single process; use Redis in production)."""

    def __init__(self, max_events: int, window_seconds: float = 60.0) -> None:
        self.max_events = max_events
        self.window = window_seconds
        self._events: dict[int, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def hit(self, key: int) -> float:
        """Record an event. Returns 0.0 if allowed, else seconds until the next slot frees up."""
        now = time.monotonic()
        with self._lock:
            events = self._events[key]
            while events and now - events[0] >= self.window:
                events.popleft()
            if len(events) >= self.max_events:
                return max(0.1, self.window - (now - events[0]))
            events.append(now)
            return 0.0


@lru_cache
def post_limiter() -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(get_settings().posts_per_minute)


@lru_cache
def comment_limiter() -> SlidingWindowRateLimiter:
    return SlidingWindowRateLimiter(get_settings().comments_per_minute)


_BLOCKED_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bfree money\b",
        r"\bguaranteed returns?\b",
        r"\bclick here\b",
        r"\b(?:send|share) (?:me |us )?(?:your )?(?:otp|password|pin|cvv)\b",
    )
]


def moderate(content: str) -> str | None:
    """Return a rejection reason, or None if the content passes.

    A deliberately simple stand-in for a real moderation model/API (see README).
    """
    if len(re.findall(r"https?://", content, flags=re.IGNORECASE)) > 2:
        return "Too many links"
    if re.search(r"(.)\1{15,}", content):
        return "Repetitive spam pattern"
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(content):
            return "Content matches a blocked spam/scam pattern"
    return None
