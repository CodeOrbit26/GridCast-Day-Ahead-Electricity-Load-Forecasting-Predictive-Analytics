"""Security helpers: rate limiting, bounded inference concurrency, and path redaction."""

from __future__ import annotations

import os
import re
import time
from collections import defaultdict, deque
from threading import BoundedSemaphore, Lock

from fastapi import HTTPException, Request

_ABS_PATH_RE = re.compile(r"(?:/Users/|/home/|/tmp/|/var/|/private/|/opt/|/srv/|[A-Za-z]:\\\\)[^\s\"',;)]+")


def sanitize_error_detail(message: str) -> str:
    """Strip internal filesystem paths from client-facing HTTP error details."""
    return _ABS_PATH_RE.sub("<server-path>", message)


def extract_client_ip(request: Request) -> str:
    """Extract client IP safely across local and Render/proxy X-Forwarded-For headers."""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        first_hop = xff.split(",")[0].strip()
        if first_hop:
            return first_hop
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


class SlidingWindowRateLimiter:
    """Thread-safe in-process sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 25, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def reset(self) -> None:
        """Clear counters cleanly (used in test fixtures)."""
        with self._lock:
            self._hits.clear()

    def check_or_raise(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - float(self.window_seconds)
        with self._lock:
            bucket = self._hits[client_key]
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                retry_after = max(1, int(bucket[0] + self.window_seconds - now) + 1)
                raise HTTPException(
                    status_code=429,
                    detail=f"Rate limit exceeded ({self.max_requests} forecasts per {self.window_seconds}s). Retry in {retry_after}s.",
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)


FORECAST_RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("FORECAST_RATE_LIMIT_PER_MIN", "25")),
    window_seconds=60,
)
INFERENCE_SEMAPHORE = BoundedSemaphore(value=int(os.environ.get("MAX_CONCURRENT_INFERENCES", "2")))
