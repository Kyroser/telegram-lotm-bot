"""Fandom / MediaWiki source (free, no key).

Two modes:
  * recent changes -> fresh lore updates
  * random pages   -> backfill "did you know" style wiki posts
The working wiki base URL is cached in state because several Fandom domains
exist for the same franchise.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from bot.errors import SourceError
from bot.models import RawItem
from bot.sources.base import BaseSource
from bot.state import StateStore
from bot.utils import http_get, parse_iso, to_iso, truncate, utcnow

log = logging.getLogger(__name__)

SKIP_TITLES = {
    "main page", "recent changes", "wiki", "lord of the mysteries wiki",
    "special:recentchanges", "special:random",
}
SKIP_PREFIXES = (
    "chapter ", "volume ", "category:", "file:", "template:", "user:",
    "talk:", "blog:", "special:", "mediawiki:", "help:",
)


class FandomSource(BaseSource):
    name = "fandom"

    def fetch(self, state: StateStore) -> list[RawItem]:
        base = self._ensure_base(state)
        limit = max(1, self.cfg.get_int("sources.fandom.limit", 5))
        items: list[RawItem] = []

        if self.cfg.get_bool("sources.fandom.recent_changes", True):
            try:
                items.extend(self._recent(base, limit))
            except Exception as exc:
                log.warning("[fandom] recent changes failed: %s", exc)

        if self.cfg.get_bool("sources.fandom.random_pages", True) and len(items) < limit:
            try:
                items.extend(self._random(base, limit - len(items)))
            except Exception as exc:
                log.warning("[fandom] random pages failed: %s", exc)

        return self._dedupe(items)

    # ------------------------------------------------------------------
    def _ensure_base(self, state: StateStore) -> str:
        candidates: list[str] = []
        for value in [state.get_fandom_base(), self.cfg.get("sources.fandom.base_url")] + self.cfg.get_list(
            "sources.fandom.fallback_base_urls"
        ):
            text = str(value or "").strip().rstrip("/")
            if text and text not in candidates:
                candidates.append(text)

        for base in candidates:
            try:
                payload = self._api(base, {"action": "query", "meta": "siteinfo"}, timeout=12)
                if payload.get("query"):
                    state.set_fandom_base(base)
                    return base
            except Exception as exc:
                log.debug("[fandom] base %s unavailable: %s", base, exc)
        raise SourceError("No reachable Lord of the Mysteries Fandom wiki")

    def _api(self, base: str, params: dict[str, Any], timeout: float = 20) -> dict[str, Any]:
        query = dict(params)
        query.update({"format": "json", "formatversion": 2})
        response = http_get(
            f"{base}/api.php",
            params=query,
            timeout=timeout,
            headers={"Accept": "application/json"},
        )
        payload = response.json()
        if not isinstance(payload, dict):
            raise SourceError("Unexpected MediaWiki response")
        if payload.get("error"):
            raise SourceError(str(payload["error"].get("info") or payload["error"]))
        return payload

    # ------------------------------------------------------------------
    def _recent(self, base: str, limit: int) -> list[RawItem]:
        payload = self._api(
            base,
            {
                "action": "query",
                "list": "recentchanges",
                "rcprop": "title|timestamp|ids|sizes|comment",
                "rclimit": 50,
                "rcnamespace": 0,
                "rctype": "edit|new",
                "rcdir": "older",
            },
        )
        changes = payload.get("query", {}).get("recentchanges", []) or []
        titles: list[str] = []
        meta: dict[str, dict[str, Any]] = {}
        for change in changes:
            title = str(change.get("title") or "")
            if not self._acceptable(title):
                continue
            try:
                diff = abs(int(change.get("newlen", 0)) - int(change.get("oldlen", 0)))
            except (TypeError, ValueError):
                diff = 0
            if diff < 60:
                continue
            if title in meta:
                continue
            meta[title] = change
            titles.append(title)
            if len(titles) >= limit * 2:
                break

        if not titles:
            return []

        pages = self._extracts(base, titles[: max(limit * 2, 4)])
        items: list[RawItem] = []
        for title, page in pages.items():
            extract = str(page.get("extract") or "").strip()
            if len(extract) < 200:
                continue
            change = meta.get(title, {})
            diff = abs(int(change.get("newlen", 0) or 0) - int(change.get("oldlen", 0) or 0))
            published = parse_iso(change.get("timestamp")) or utcnow()
            items.append(
                RawItem(
                    source=self.name,
                    source_id=f"fandom:{title}",
                    title=title,
                    url=self._page_url(base, page, title),
                    published_at=published,
                    summary=truncate(extract, 1000),
                    author="Lord of the Mysteries Wiki",
                    score=float(min(120, diff)),
                    comments=0,
                    image_url=None,
                    kind_hint="wiki",
                    spoiler_hint="anime",
                    extra={"diff": diff, "change_comment": change.get("comment", "")},
                )
            )
            if len(items) >= limit:
                break
        return items

    def _random(self, base: str, limit: int) -> list[RawItem]:
        payload = self._api(
            base,
            {
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": max(2, limit * 3),
                "prop": "extracts|info",
                "exintro": 1,
                "explaintext": 1,
                "exchars": 1000,
                # MediaWiki returns extracts for only one page unless exlimit
                # is raised; without this the whole batch comes back empty.
                "exlimit": "max",
                "inprop": "url",
            },
        )
        pages = payload.get("query", {}).get("pages", []) or []
        if isinstance(pages, dict):
            pages = list(pages.values())
        items: list[RawItem] = []
        for page in pages:
            title = str(page.get("title") or "")
            extract = str(page.get("extract") or "").strip()
            if not self._acceptable(title) or len(extract) < 200:
                continue
            items.append(
                RawItem(
                    source=self.name,
                    source_id=f"fandom:{title}",
                    title=title,
                    url=self._page_url(base, page, title),
                    published_at=utcnow(),
                    summary=truncate(extract, 1000),
                    author="Lord of the Mysteries Wiki",
                    score=20.0,
                    comments=0,
                    kind_hint="wiki",
                    spoiler_hint="anime",
                    extra={"random": True},
                )
            )
            if len(items) >= limit:
                break
        return items

    # ------------------------------------------------------------------
    def _extracts(self, base: str, titles: list[str]) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for start in range(0, len(titles), 5):
            batch = titles[start : start + 5]
            payload = self._api(
                base,
                {
                    "action": "query",
                    "prop": "extracts|info",
                    "exintro": 1,
                    "explaintext": 1,
                    "exchars": 1000,
                    "exlimit": "max",
                    "inprop": "url",
                    "redirects": 1,
                    "titles": "|".join(batch),
                },
            )
            pages = payload.get("query", {}).get("pages", []) or []
            if isinstance(pages, dict):
                pages = list(pages.values())
            for page in pages:
                title = str(page.get("title") or "")
                if title:
                    result[title] = page
        return result

    @staticmethod
    def _page_url(base: str, page: dict[str, Any], title: str) -> str:
        url = page.get("fullurl")
        if url:
            return str(url)
        safe_chars = "()_-,.'"
        slug = quote(title.replace(" ", "_"), safe=safe_chars)
        return f"{base}/wiki/{slug}"

    @staticmethod
    def _acceptable(title: str) -> bool:
        lower = title.strip().lower()
        if not lower or lower in SKIP_TITLES:
            return False
        if any(lower.startswith(prefix) for prefix in SKIP_PREFIXES):
            return False
        if ":" in title:
            return False
        return True

    @staticmethod
    def _dedupe(items: list[RawItem]) -> list[RawItem]:
        seen: set[str] = set()
        result = []
        for item in items:
            if item.source_id in seen:
                continue
            seen.add(item.source_id)
            result.append(item)
        return result
