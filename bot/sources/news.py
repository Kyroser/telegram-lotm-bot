"""News source: Google News RSS + Bing News RSS. No API keys required."""

from __future__ import annotations

import html
import logging
import re
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote_plus

from bot.models import RawItem
from bot.sources.base import BaseSource
from bot.state import StateStore
from bot.utils import (
    canonical_url,
    clean_summary,
    fetch_feed,
    feed_time,
    short_hash,
    strip_html,
    truncate,
)

log = logging.getLogger(__name__)

GOOGLE_NEWS = "https://news.google.com/rss/search"
BING_NEWS = "https://www.bing.com/news/search"


class NewsSource(BaseSource):
    name = "news"

    def fetch(self, state: StateStore) -> list[RawItem]:
        queries = [str(q) for q in self.cfg.get_list("sources.news.queries") if str(q).strip()]
        if not queries:
            return []
        timeout = self.cfg.get_float("sources.news.request_timeout", 25)
        items: list[RawItem] = []

        if self.cfg.get_bool("sources.news.google", True):
            failures = 0
            for query in queries:
                try:
                    items.extend(self._google(query, timeout))
                except Exception as exc:
                    failures += 1
                    log.warning("[news] Google query %r failed: %s", query, exc)
                    if failures >= 2:
                        log.warning("[news] Google News looks unavailable; skipping remaining queries")
                        break

        if self.cfg.get_bool("sources.news.bing", True):
            failures = 0
            for query in queries:
                try:
                    items.extend(self._bing(query, timeout))
                except Exception as exc:
                    failures += 1
                    log.warning("[news] Bing query %r failed: %s", query, exc)
                    if failures >= 2:
                        log.warning("[news] Bing News looks unavailable; skipping remaining queries")
                        break

        return self._filter(items)

    # ------------------------------------------------------------------
    def _google(self, query: str, timeout: float) -> list[RawItem]:
        url = (
            f"{GOOGLE_NEWS}?q={quote_plus(query)}"
            "&hl=en-US&gl=US&ceid=US:en"
        )
        feed = fetch_feed(url, timeout=timeout)
        return [self._from_entry(entry, query, "google") for entry in feed.entries if entry.get("title")]

    def _bing(self, query: str, timeout: float) -> list[RawItem]:
        url = f"{BING_NEWS}?q={quote_plus(query)}&format=RSS&count=30&setlang=en-US"
        feed = fetch_feed(url, timeout=timeout)
        return [self._from_entry(entry, query, "bing") for entry in feed.entries if entry.get("title")]

    def _from_entry(self, entry: Any, query: str, provider: str) -> RawItem | None:
        link = str(entry.get("link") or "")
        if not link:
            return None

        publisher = ""
        source_node = entry.get("source")
        if isinstance(source_node, dict):
            publisher = str(source_node.get("title") or "")
        elif source_node:
            publisher = str(source_node)

        title = strip_html(str(entry.get("title") or ""))
        if publisher and title.endswith(f" - {publisher}"):
            title = title[: -(len(publisher) + 3)].strip()
        elif " - " in title and provider == "google":
            title, _, publisher = title.rpartition(" - ")
            publisher = publisher.strip()

        published = feed_time(entry) or datetime.now(timezone.utc)
        summary = clean_summary(entry.get("summary") or entry.get("description") or "", 900)

        return RawItem(
            source=self.name,
            source_id=f"{provider}:{short_hash(canonical_url(link) or title)}",
            title=title,
            url=link,
            published_at=published,
            summary=summary,
            author=publisher,
            score=0.0,
            comments=0,
            image_url=self._entry_image(entry, ""),
            kind_hint="news",
            extra={"publisher": publisher or "خبر", "query": query, "provider": provider},
        )

    @staticmethod
    def _entry_image(entry: Any, summary_html: str) -> str | None:
        """RSS media fields are often absent for news; og:image is fetched later."""
        try:
            media = entry.get("media_content") or []
            if isinstance(media, list):
                for item in media:
                    if isinstance(item, dict) and item.get("url"):
                        return html.unescape(str(item["url"]))
            thumbs = entry.get("media_thumbnail") or []
            if isinstance(thumbs, list):
                for item in thumbs:
                    if isinstance(item, dict) and item.get("url"):
                        return html.unescape(str(item["url"]))
            for key in ("enclosure", "media_content"):
                pass
            links = entry.get("links") or []
            if isinstance(links, list):
                for link in links:
                    if isinstance(link, dict) and str(link.get("type") or "").startswith("image/"):
                        if link.get("href"):
                            return html.unescape(str(link["href"]))
        except Exception:
            pass
        return None

    def _filter(self, items: list[RawItem]) -> list[RawItem]:
        max_age = self._max_age_hours(72)
        now = datetime.now(timezone.utc)
        result: list[RawItem] = []
        seen: set[str] = set()
        for item in items:
            if item.age_hours(now) > max_age:
                continue
            key = canonical_url(item.url) or item.source_id
            if key in seen:
                continue
            seen.add(key)
            result.append(item)
        return result
