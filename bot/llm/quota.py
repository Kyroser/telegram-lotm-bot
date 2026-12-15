"""Per-provider daily quota counter with a persisted budget."""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

from bot.state import StateStore
from bot.utils import utcnow

log = logging.getLogger(__name__)


class QuotaManager:
    def __init__(self, state: StateStore, limits: dict[str, int], day: str | None = None) -> None:
        self.state = state
        self.limits = {k: max(0, int(v)) for k, v in limits.items()}
        self.day = day or utcnow().date().isoformat()
        self.exhausted: set[str] = set()

    def used(self, provider: str) -> int:
        return self.state.quota_used(provider, self.day)

    def remaining(self, provider: str) -> int:
        limit = self.limits.get(provider, 0)
        return max(0, limit - self.used(provider))

    def can_use(self, provider: str) -> bool:
        return provider not in self.exhausted and self.remaining(provider) > 0

    def consume(self, provider: str) -> int:
        used = self.state.quota_consume(provider, self.day)
        limit = self.limits.get(provider, 0)
        if used >= limit:
            self.exhausted.add(provider)
            log.warning("[llm] daily quota reached for %s (%d/%d)", provider, used, limit)
        return used

    def mark_exhausted(self, provider: str) -> None:
        self.exhausted.add(provider)
        self.state.quota_set(provider, self.day, self.limits.get(provider, 0))

    def snapshot(self) -> dict[str, Any]:
        return {
            "day": self.day,
            "used": {p: self.used(p) for p in self.limits},
            "limits": dict(self.limits),
            "exhausted": sorted(self.exhausted),
        }
