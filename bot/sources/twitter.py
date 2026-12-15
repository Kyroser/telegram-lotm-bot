"""Optional X/Twitter source via free RSS bridges.

The official X API is not free, so this module is disabled by default and only
reads user-provided RSS URLs (Nitter, RSSHub, or any other bridge you trust).
Every failure is swallowed: the pipeline must keep working without it.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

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


class TwitterSource(BaseSource):
    name = "twitter"

    def fetch(self, state: StateStore) -> list[RawItem]:
        urls = [str(u).strip() for u in self.cfg.get_list("sources.twitter.rss_urls") if str(u).strip()]

        template = str(self.cfg.get("sources.twitter.rss_template") or "").strip()
        users = [str(u).strip().lstrip("@") for u in self.cfg.get_list("sources.twitter.users") if str(u).strip()]
        if template and users:
            for user in users:
                try:
                    urls.append(template.format(user=user))
                except (KeyError, ValueError) as exc:
                    log.warning("[twitter] bad rss_template: %s", exc)
                    break

        if not urls:
            return []

        max_age = self._max_age_hours(48)
        now = datetime.now(timezone.utc)
        items: list[RawItem] = []
        for url in urls:
            try:
                feed = fetch_feed(url, timeout=20)
            except Exception as exc:
                log.warning("[twitter] feed failed (%s): %s", url, exc)
                continue
            for entry in feed.entries:
                item = self._from_entry(entry)
                if item and item.age_hours(now) <= max_age:
                    items.append(item)
        return items

    def _from_entry(self, entry: Any) -> RawItem | None:
        link = str(entry.get("link") or "")
        if not link:
            return None
        title = strip_html(str(entry.get("title") or ""))
        summary = clean_summary(entry.get("summary") or entry.get("description") or "", 700)
        author = str(entry.get("author") or "").strip()
        if author.startswith("@"):
            author = author[1:]
        return RawItem(
            source=self.name,
            source_id=f"tw:{short_hash(canonical_url(link) or title)}",
            title=title or truncate(summary, 120),
            url=link,
            published_at=feed_time(entry) or datetime.now(timezone.utc),
            summary=summary,
            author=author,
            score=0.0,
            comments=0,
            kind_hint="discussion",
            extra={"bridge": True},
        )
