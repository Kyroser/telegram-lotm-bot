"""YouTube source: channel RSS feeds, with free channel auto-discovery.

YouTube's per-channel RSS feed needs no API key. Handles and channel URLs are
resolved by reading the public channel page (best effort). Discovery is cached
in state for `refresh_days` to avoid extra requests on every run.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

from bot.models import RawItem
from bot.sources.base import BaseSource
from bot.state import StateStore
from bot.utils import (
    fetch_feed,
    feed_time,
    http_get,
    parse_iso,
    strip_html,
    to_iso,
    truncate,
    utcnow,
)

log = logging.getLogger(__name__)

CHANNEL_RE = re.compile(r'"channelId":"(UC[0-9A-Za-z_-]{22})"')
BROWSE_RE = re.compile(r'"browseId":"(UC[0-9A-Za-z_-]{22})"')
RSS_URL = "https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
CONSENT = {"CONSENT": "YES+1", "SOCIALCONSENT": "YES+1"}


class YouTubeSource(BaseSource):
    name = "youtube"

    def fetch(self, state: StateStore) -> list[RawItem]:
        channels = self._channels(state)
        if not channels:
            log.info("[youtube] no channels available")
            return []

        max_age = self._max_age_hours(72)
        now = datetime.now(timezone.utc)
        items: list[RawItem] = []
        for channel in channels:
            channel_id = channel.get("id", "")
            if not channel_id:
                continue
            try:
                items.extend(self._feed_items(channel_id, channel.get("name", ""), max_age, now))
            except Exception as exc:
                log.debug("[youtube] feed %s failed: %s", channel_id, exc)
        return self._dedupe(items)

    # ------------------------------------------------------------------
    # Channel discovery / resolution
    # ------------------------------------------------------------------
    def _channels(self, state: StateStore) -> list[dict[str, Any]]:
        configured = [str(c).strip() for c in self.cfg.get_list("sources.youtube.channels") if str(c).strip()]
        resolved: list[dict[str, Any]] = []
        for ref in configured:
            channel_id = self._resolve_ref(ref)
            if channel_id:
                resolved.append({"id": channel_id, "name": "", "added_at": to_iso(utcnow())})

        cached = state.youtube_channels()
        refresh_days = self.cfg.get_int("sources.youtube.refresh_days", 14)
        fresh = False
        if cached:
            newest = max((parse_iso(c.get("added_at")) for c in cached if parse_iso(c.get("added_at"))), default=None)
            fresh = bool(newest and (utcnow() - newest) < timedelta(days=refresh_days))

        if not fresh:
            try:
                discovered = self._discover()
                if discovered:
                    state.set_youtube_channels(discovered)
                    cached = discovered
                    log.info("[youtube] discovered %d channels", len(discovered))
            except Exception as exc:
                log.warning("[youtube] discovery failed: %s", exc)

        merged: dict[str, dict[str, Any]] = {}
        for channel in resolved + cached:
            if channel.get("id"):
                merged.setdefault(channel["id"], channel)
        return list(merged.values())

    def _resolve_ref(self, ref: str) -> str | None:
        if re.fullmatch(r"UC[0-9A-Za-z_-]{22}", ref):
            return ref
        if "channel/" in ref:
            match = re.search(r"channel/(UC[0-9A-Za-z_-]{22})", ref)
            if match:
                return match.group(1)
        handle = ref
        if "youtube.com/" in ref:
            handle = ref.split("youtube.com/", 1)[1]
        handle = handle.strip("/")
        if not handle:
            return None
        if not handle.startswith("@"):
            handle = "@" + handle
        try:
            page = http_get(
                f"https://www.youtube.com/{quote(handle, safe='@')}",
                timeout=20,
                cookies=CONSENT,
                headers={"Accept-Language": "en-US,en;q=0.9"},
            ).text
            match = CHANNEL_RE.search(page) or BROWSE_RE.search(page)
            if match:
                return match.group(1)
        except Exception as exc:
            log.debug("[youtube] could not resolve %s: %s", ref, exc)
        return None

    def _discover(self) -> list[dict[str, Any]]:
        if not self.cfg.get_bool("sources.youtube.enabled", True):
            return []
        queries = [str(q) for q in self.cfg.get_list("sources.youtube.discover_queries") if str(q).strip()]
        limit = max(1, self.cfg.get_int("sources.youtube.discover_limit", 8))
        candidates: list[str] = []

        for query in queries[:4]:
            try:
                page = http_get(
                    f"https://www.youtube.com/results?search_query={quote(query)}&sp=EgIQAg%3D%3D",
                    timeout=25,
                    cookies=CONSENT,
                    headers={"Accept-Language": "en-US,en;q=0.9"},
                ).text
                for match in CHANNEL_RE.finditer(page):
                    channel_id = match.group(1)
                    if channel_id not in candidates:
                        candidates.append(channel_id)
                    if len(candidates) >= limit * 2:
                        break
            except Exception as exc:
                log.debug("[youtube] search %r failed: %s", query, exc)
            if len(candidates) >= limit * 2:
                break

        if not candidates:
            return []

        keywords = [str(k).lower() for k in self.cfg.get_list("keywords.strong")] + [
            "lord of the mysteries", "lotm", "inevitability", "beyonder", "pathway"
        ]
        accepted: list[dict[str, Any]] = []
        for channel_id in candidates[: limit * 2]:
            try:
                feed = fetch_feed(RSS_URL.format(channel_id=channel_id), timeout=15)
                name = strip_html(str(feed.feed.get("title") or ""))
                haystack = name.lower()
                entries = list(feed.entries)[:8]
                haystack += " " + " ".join(strip_html(str(e.get("title") or "")).lower() for e in entries)
                if not any(word in haystack for word in keywords):
                    continue
                accepted.append({"id": channel_id, "name": name, "added_at": to_iso(utcnow())})
                if len(accepted) >= limit:
                    break
            except Exception:
                continue
        return accepted

    # ------------------------------------------------------------------
    def _feed_items(
        self,
        channel_id: str,
        channel_name: str,
        max_age_hours: float,
        now: datetime,
    ) -> list[RawItem]:
        feed = fetch_feed(RSS_URL.format(channel_id=channel_id), timeout=20)
        author = strip_html(str(feed.feed.get("title") or "")) or channel_name
        items: list[RawItem] = []
        for entry in feed.entries:
            video_id = str(entry.get("yt_videoid") or "")
            link = str(entry.get("link") or "")
            if not video_id and "v=" in link:
                video_id = link.split("v=", 1)[1].split("&", 1)[0]
            if not video_id:
                continue
            published = feed_time(entry) or utcnow()
            age = (now - published).total_seconds() / 3600
            if age > max_age_hours:
                continue

            views = 0
            stats = entry.get("media_statistics")
            if isinstance(stats, dict):
                try:
                    views = int(stats.get("views", 0) or 0)
                except (TypeError, ValueError):
                    views = 0

            description = entry.get("media_description") or entry.get("summary") or ""
            items.append(
                RawItem(
                    source=self.name,
                    source_id=f"yt:{video_id}",
                    title=strip_html(str(entry.get("title") or "")),
                    url=link or f"https://www.youtube.com/watch?v={video_id}",
                    published_at=published,
                    summary=truncate(strip_html(str(description)), 800),
                    author=author,
                    score=float(views),
                    comments=0,
                    image_url=f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg",
                    kind_hint="video",
                    extra={
                        "channel_id": channel_id,
                        "channel_name": author,
                        "video_id": video_id,
                        "views": views,
                    },
                )
            )
        return items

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
