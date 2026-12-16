"""Per-provider daily quota counter with priorities and persisted usage."""

from __future__ import annotations

import logging
from typing import Any

from bot.state import StateStore
from bot.utils import utcnow

log = logging.getLogger(__name__)

# Lower-priority calls are skipped when a provider is running low on quota.
# Editor is deliberately cheap to reserve (0) so the one daily editorial pass
# is prioritised over QC/planning/report when the free tier is tight.
DEFAULT_RESERVES = {
    "writing": 0,
    "editor": 0,
    "qc": 2,
    "planning": 1,
    "report": 2,
}
PRIORITY_ORDER = ("writing", "editor", "qc", "planning", "report")


class QuotaManager:
    def __init__(
        self,
        state: StateStore,
        limits: dict[str, int],
        day: str | None = None,
        reserves: dict[str, int] | None = None,
    ) -> None:
        self.state = state
        self.limits = {k: max(0, int(v)) for k, v in limits.items()}
        self.day = day or utcnow().date().isoformat()
        self.exhausted: set[str] = set()
        self.reserves = {**DEFAULT_RESERVES, **(reserves or {})}
        self.task_usage: dict[str, dict[str, int]] = {}

    def used(self, provider: str) -> int:
        return self.state.quota_used(provider, self.day)

    def remaining(self, provider: str) -> int:
        limit = self.limits.get(provider, 0)
        return max(0, limit - self.used(provider))

    def reserve_for(self, priority: str) -> int:
        return max(0, int(self.reserves.get(priority, 0)))

    def can_use(self, provider: str, priority: str = "writing") -> bool:
        if provider in self.exhausted:
            return False
        remaining = self.remaining(provider)
        if remaining <= 0:
            return False
        reserve = self.reserve_for(priority)
        # Writing is the most valuable call: use it while any budget remains.
        if priority == "writing":
            return True
        return remaining > reserve

    def consume(self, provider: str, priority: str = "writing") -> int:
        used = self.state.quota_consume(provider, self.day)
        # Persist per-priority usage in state for the daily report (best effort).
        try:
            bucket = self.state.data.setdefault("llm_priority", {}).setdefault(self.day, {})
            task_bucket = bucket.setdefault(priority, {})
            task_bucket[provider] = int(task_bucket.get(provider, 0)) + 1
        except Exception:
            pass
        local = self.task_usage.setdefault(priority, {})
        local[provider] = local.get(provider, 0) + 1
        limit = self.limits.get(provider, 0)
        if used >= limit:
            self.exhausted.add(provider)
            log.warning("[llm] daily quota reached for %s (%d/%d)", provider, used, limit)
        return used

    def mark_exhausted(self, provider: str) -> None:
        self.exhausted.add(provider)
        self.state.quota_set(provider, self.day, self.limits.get(provider, 0))

    def snapshot(self) -> dict[str, Any]:
        try:
            priority_usage = self.state.data.get("llm_priority", {}).get(self.day, {})
        except Exception:
            priority_usage = {}
        return {
            "day": self.day,
            "used": {p: self.used(p) for p in self.limits},
            "limits": dict(self.limits),
            "remaining": {p: self.remaining(p) for p in self.limits},
            "exhausted": sorted(self.exhausted),
            "priorities": priority_usage,
        }
