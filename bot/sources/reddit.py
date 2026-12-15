"""Reddit source.

Preferred: official API via PRAW (free, read-only, OAuth).
Fallback: public .rss feeds + best-effort JSON enrichment.
All network calls are wrapped so a ban/block degrades gracefully.
"""

from __future__ import annotations

import html
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from bot.config import Config
from bot.models import RawItem
from bot.sources.base import BaseSource
from bot.state import StateStore
from bot.utils import (
    canonical_url,
    fetch_feed,
    feed_time,
    http_get,
    parse_iso,
    strip_html,
    truncate,
)

log = logging.getLogger(__name__)

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".gif")
ART_FLAIRS = ("art", "fanart", "fan art", "meme", "cosplay", "oc", "drawing", "edit")
RSS_HOSTS = ("https://www.reddit.com", "https://old.reddit.com")


def _clean_subreddit(name: str) -> str:
    return name.strip().removeprefix("r/").strip("/")


class RedditSource(BaseSource):
    name = "reddit"

    def fetch(self, state: StateStore) -> list[RawItem]:
        subreddits = [s for s in self.cfg.get_list("sources.reddit.subreddits") if str(s).strip()]
        cleaned: list[str] = []
        seen_lower: set[str] = set()
        for raw in subreddits:
            name = _clean_subreddit(str(raw))
            if name and name.lower() not in seen_lower:
                seen_lower.add(name.lower())
                cleaned.append(name)
        if not cleaned:
            return []

        creds = self.cfg.reddit_credentials()
        items: list[RawItem] = []
        if creds:
            try:
                items = self._fetch_praw(cleaned, creds)
                log.info("[reddit] PRAW returned %d items", len(items))
            except Exception as exc:
                log.warning("[reddit] PRAW failed (%s), falling back to RSS", exc)
                items = []

        if not items:
            items = self._fetch_rss(cleaned)
            log.info("[reddit] RSS returned %d items", len(items))

        return self._filter(items)

    # ------------------------------------------------------------------
    # Official API
    # ------------------------------------------------------------------
    def _fetch_praw(self, subreddits: list[str], creds: dict[str, str]) -> list[RawItem]:
        import praw  # optional import; requirements.txt includes it

        reddit = praw.Reddit(
            client_id=creds["client_id"],
            client_secret=creds["client_secret"],
            user_agent=creds["user_agent"],
            check_for_async=False,
        )
        reddit.read_only = True
        limit = self.cfg.get_int("sources.reddit.limit_per_listing", 35)
        listings = [str(x) for x in self.cfg.get_list("sources.reddit.listings", ["hot", "new"])]
        width = max(5, min(100, limit))
        items: list[RawItem] = []

        for sub_name in subreddits:
            subreddit = reddit.subreddit(sub_name)
            for listing in listings:
                try:
                    if listing in ("top_day", "top"):
                        stream = subreddit.top(time_filter="day", limit=width)
                    elif listing == "new":
                        stream = subreddit.new(limit=width)
                    elif listing == "rising":
                        stream = subreddit.rising(limit=width)
                    else:
                        stream = subreddit.hot(limit=width)
                    submissions = list(stream)
                except Exception as exc:
                    log.warning("[reddit] r/%s listing %s failed: %s", sub_name, listing, exc)
                    continue

                for submission in submissions:
                    item = self._from_submission(submission, sub_name)
                    if item:
                        items.append(item)
                time.sleep(0.3)
        return items

    def _from_submission(self, submission: Any, sub_name: str) -> RawItem | None:
        if getattr(submission, "stickied", False) or getattr(submission, "over_18", False):
            return None
        created = datetime.fromtimestamp(float(getattr(submission, "created_utc", 0)), tz=timezone.utc)
        permalink = f"https://www.reddit.com{getattr(submission, 'permalink', '')}"
        is_self = bool(getattr(submission, "is_self", False))
        flair = str(getattr(submission, "link_flair_text", "") or "")
        url = str(getattr(submission, "url", "") or permalink)
        image = self._praw_image(submission)
        kind = self._kind(is_self, flair, image, url)

        return RawItem(
            source=self.name,
            source_id=f"t3_{getattr(submission, 'id', '')}",
            title=str(getattr(submission, "title", "") or ""),
            url=permalink or url,
            published_at=created,
            summary=truncate(strip_html(getattr(submission, "selftext", "") or ""), 1200),
            author=str(getattr(getattr(submission, "author", None), "name", "") or ""),
            score=float(getattr(submission, "score", 0) or 0),
            comments=int(getattr(submission, "num_comments", 0) or 0),
            image_url=image,
            kind_hint=kind,
            spoiler_hint="novel" if getattr(submission, "spoiler", False) else "none",
            extra={
                "subreddit": sub_name,
                "flair": flair,
                "external_url": url if not is_self else "",
                "score_known": True,
            },
        )

    @staticmethod
    def _praw_image(submission: Any) -> str | None:
        # Galleries: use the first image according to gallery_data order.
        try:
            if getattr(submission, "is_gallery", False):
                metadata = getattr(submission, "media_metadata", {}) or {}
                gallery = getattr(submission, "gallery_data", {}) or {}
                for entry in gallery.get("items", []) or []:
                    media_id = str(entry.get("media_id") or "")
                    node = metadata.get(media_id) if isinstance(metadata, dict) else None
                    if not isinstance(node, dict):
                        continue
                    if node.get("status") == "failed":
                        continue
                    source = None
                    if isinstance(node.get("s"), dict):
                        source = node["s"].get("u") or node["s"].get("url")
                    if not source and isinstance(node.get("source"), dict):
                        source = node["source"].get("url")
                    if source:
                        return html.unescape(str(source))
        except Exception:
            pass
        try:
            preview = submission.preview
            images = preview.get("images") if isinstance(preview, dict) else None
            if images:
                url = images[0].get("source", {}).get("url")
                if url:
                    return html.unescape(str(url))
        except Exception:
            pass
        thumbnail = str(getattr(submission, "thumbnail", "") or "")
        if thumbnail.startswith("http"):
            return thumbnail
        return None

    # ------------------------------------------------------------------
    # RSS fallback
    # ------------------------------------------------------------------
    def _fetch_rss(self, subreddits: list[str]) -> list[RawItem]:
        limit = max(5, min(100, self.cfg.get_int("sources.reddit.limit_per_listing", 35)))
        listings = [str(x) for x in self.cfg.get_list("sources.reddit.listings", ["hot", "new"])]
        timeout = self.cfg.get_float("sources.reddit.request_timeout", 25)

        # Probe one cheap feed first. If both hosts are blocked, stop early
        # instead of burning minutes on 3 subreddits x 3 listings.
        host = ""
        probe_sub = subreddits[0]
        for candidate in RSS_HOSTS:
            try:
                fetch_feed(
                    f"{candidate}/r/{quote(probe_sub)}/hot/.rss?limit=5",
                    timeout=min(15, timeout),
                )
                host = candidate
                break
            except Exception as exc:
                log.debug("[reddit] RSS probe %s failed: %s", candidate, exc)
        if not host:
            log.warning("[reddit] RSS blocked on all hosts; skipping Reddit this run")
            return []

        items: list[RawItem] = []
        for sub_name in subreddits:
            for listing in listings:
                items.extend(self._rss_listing(host, sub_name, listing, limit, timeout))
                time.sleep(0.4)
        if not items:
            return []

        # Enrich the freshest entries with score/comments when Reddit allows it.
        unique: dict[str, RawItem] = {}
        for item in items:
            unique.setdefault(item.source_id, item)
        ordered = sorted(unique.values(), key=lambda i: i.published_at, reverse=True)
        if self.cfg.get_bool("sources.reddit.enrich_rss", True):
            enrich_limit = max(0, self.cfg.get_int("sources.reddit.enrich_limit", 12))
            for item in ordered[:enrich_limit]:
                self._enrich(item)
        return list(unique.values())

    def _rss_listing(self, host: str, sub_name: str, listing: str, limit: int, timeout: float) -> list[RawItem]:
        path = f"/r/{quote(sub_name)}"
        if listing in ("top_day", "top"):
            path += f"/top/.rss?limit={limit}&t=day&sort=top"
        elif listing == "new":
            path += f"/new/.rss?limit={limit}"
        elif listing == "rising":
            path += f"/rising/.rss?limit={limit}"
        else:
            path += f"/hot/.rss?limit={limit}"

        try:
            feed = fetch_feed(host + path, timeout=timeout)
            return [self._from_entry(entry, sub_name) for entry in feed.entries if entry.get("title")]
        except Exception as exc:
            log.debug("[reddit] RSS %s%s failed: %s", host, path, exc)
            return []

    def _from_entry(self, entry: Any, sub_name: str) -> RawItem | None:
        link = str(entry.get("link") or "")
        if not link:
            return None
        raw_id = str(entry.get("id") or "")
        match = re.search(r"t3_([a-z0-9]+)", raw_id + " " + link, re.IGNORECASE)
        source_id = f"t3_{match.group(1)}" if match else canonical_url(link)

        published = feed_time(entry) or parse_iso(entry.get("updated")) or datetime.now(timezone.utc)
        summary_html = str(entry.get("summary") or entry.get("description") or "")
        image = self._entry_image(entry, summary_html)
        title = strip_html(str(entry.get("title") or ""))
        author = str(entry.get("author") or "").removeprefix("/u/")

        return RawItem(
            source=self.name,
            source_id=source_id,
            title=title,
            url=f"https://www.reddit.com{link}" if link.startswith("/") else link,
            published_at=published,
            summary=truncate(strip_html(summary_html), 1200),
            author=author,
            score=0.0,
            comments=0,
            image_url=image,
            kind_hint="meme_art" if image else "discussion",
            extra={"subreddit": sub_name, "score_known": False},
        )

    @staticmethod
    def _entry_image(entry: Any, summary_html: str) -> str | None:
        thumbs = entry.get("media_thumbnail") or []
        if thumbs and isinstance(thumbs, list) and thumbs[0].get("url"):
            return html.unescape(str(thumbs[0]["url"]))
        match = re.search(r'<img[^>]+src="([^"]+)"', summary_html or "", re.IGNORECASE)
        if match:
            url = html.unescape(match.group(1))
            if url.startswith("http"):
                return url
        return None

    def _enrich(self, item: RawItem) -> None:
        match = re.search(r"t3_([a-z0-9]+)", item.source_id, re.IGNORECASE)
        if not match:
            return
        post_id = match.group(1)
        url = f"https://www.reddit.com/comments/{post_id}.json?limit=1&raw_json=1"
        try:
            response = http_get(
                url,
                timeout=15,
                headers={"Accept": "application/json"},
            )
            payload = response.json()
            data = payload[0]["data"]["children"][0]["data"]
            item.score = float(data.get("score", 0) or 0)
            item.comments = int(data.get("num_comments", 0) or 0)
            item.extra["score_known"] = True
            item.extra["flair"] = data.get("link_flair_text") or ""
            if data.get("over_18"):
                item.extra["nsfw"] = True
            if data.get("spoiler"):
                item.spoiler_hint = "novel"
            if not item.image_url:
                images = (data.get("preview") or {}).get("images") or []
                if images:
                    item.image_url = html.unescape(str(images[0].get("source", {}).get("url", ""))) or None
            if not item.summary and data.get("selftext"):
                item.summary = truncate(strip_html(data["selftext"]), 1200)
            if data.get("is_self") is False and not item.image_url:
                item.kind_hint = "news"
        except Exception as exc:
            log.debug("[reddit] enrichment failed for %s: %s", post_id, exc)
        time.sleep(0.35)

    # ------------------------------------------------------------------
    @staticmethod
    def _kind(is_self: bool, flair: str, image: str | None, url: str) -> str:
        flair_lower = (flair or "").lower()
        if image or url.lower().endswith(IMAGE_EXT):
            return "meme_art"
        if any(word in flair_lower for word in ART_FLAIRS):
            return "meme_art"
        if is_self:
            return "discussion"
        return "news"

    def _filter(self, items: list[RawItem]) -> list[RawItem]:
        min_score = self.cfg.get_float("sources.reddit.min_score", 3)
        max_age = self._max_age_hours(36)
        now = datetime.now(timezone.utc)
        result: list[RawItem] = []
        seen: set[str] = set()
        for item in items:
            if item.source_id in seen:
                continue
            if item.extra.get("nsfw"):
                continue
            if item.age_hours(now) > max_age:
                continue
            if item.extra.get("score_known") and item.score < min_score:
                continue
            seen.add(item.source_id)
            result.append(item)
        return result
