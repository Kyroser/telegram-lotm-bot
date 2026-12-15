"""Base class for all content sources."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

from bot.config import Config
from bot.models import RawItem, SourceResult
from bot.state import StateStore
from bot.utils import clean_summary, is_http_url, parse_iso, utcnow

log = logging.getLogger(__name__)


class BaseSource(ABC):
    name = "base"

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg

    @property
    def enabled(self) -> bool:
        return self.cfg.get_bool(f"sources.{self.name}.enabled", False)

    @abstractmethod
    def fetch(self, state: StateStore) -> list[RawItem]:
        """Return raw candidates. May raise; safe_fetch converts to SourceResult."""

    def safe_fetch(self, state: StateStore) -> SourceResult:
        started = time.monotonic()
        try:
            raw = self.fetch(state)
            items = [self._validate(item) for item in raw]
            items = [item for item in items if item is not None]
            return SourceResult(self.name, items=items, elapsed_seconds=time.monotonic() - started)
        except Exception as exc:  # one broken source must never stop the pipeline
            log.warning("[%s] source failed: %s", self.name, exc, exc_info=log.isEnabledFor(logging.DEBUG))
            return SourceResult(self.name, error=str(exc), elapsed_seconds=time.monotonic() - started)

    def _validate(self, item: RawItem | None) -> RawItem | None:
        if item is None:
            return None
        if not item.title or not is_http_url(item.url):
            return None
        if not item.source_id:
            item.source_id = item.url
        if not item.published_at:
            item.published_at = utcnow()
        item.published_at = parse_iso(item.published_at) or utcnow()
        item.summary = clean_summary(item.summary, 1500)
        return item

    def _max_age_hours(self, default: float = 72.0) -> float:
        return self.cfg.get_float(f"sources.{self.name}.max_age_hours", default)
