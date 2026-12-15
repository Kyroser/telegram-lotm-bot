"""Persistent state and the daily post queue.

Both files are committed back to the repository by GitHub Actions, so all
writes are atomic and every unknown/corrupt value falls back to a safe default.
"""

from __future__ import annotations

import copy
import logging
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from bot.models import QueuePost
from bot.utils import (
    atomic_write_json,
    canonical_url,
    ensure_aware,
    load_json,
    parse_iso,
    short_hash,
    to_iso,
    utcnow,
)

log = logging.getLogger(__name__)

DEFAULT_STATE: dict[str, Any] = {
    "version": 2,
    "seen": {},
    "used_topics": {},
    "quota": {},
    "llm_cache": {},
    "youtube_channels": [],
    "fandom_base": "",
    "trend": {"terms": [], "updated_at": None},
    "last_collect": None,
    "last_publish": None,
    "stats": {"published": 0, "llm_calls": 0, "skipped": 0, "collected": 0},
    "failures": [],
}


def _merge_defaults(data: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_STATE)
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    return merged


class StateStore:
    def __init__(self, path: Path, data: dict[str, Any] | None = None) -> None:
        self.path = path
        self.data = _merge_defaults(data or {})

    @classmethod
    def load(cls, path: Path) -> "StateStore":
        raw: dict[str, Any] | None = None
        if path.exists():
            try:
                loaded = load_json(path, None)
                if isinstance(loaded, dict):
                    raw = loaded
                else:
                    log.warning("State file %s is not a dict, starting fresh", path)
            except (ValueError, OSError) as exc:
                backup = path.with_suffix(path.suffix + ".corrupt")
                try:
                    path.replace(backup)
                    log.error("Corrupt state moved to %s: %s", backup, exc)
                except OSError:
                    log.error("Corrupt state file %s: %s", path, exc)
        return cls(path, raw)

    def save(self) -> None:
        atomic_write_json(self.path, self.data)

    # -- seen items -------------------------------------------------------
    @staticmethod
    def _seen_keys(source: str, source_id: str, url: str) -> list[str]:
        keys = [f"{source}:{source_id}"] if source_id else []
        canonical = canonical_url(url)
        if canonical:
            keys.append(f"url:{short_hash(canonical)}")
        return keys

    def is_seen(self, source: str, source_id: str, url: str) -> bool:
        return any(key in self.data["seen"] for key in self._seen_keys(source, source_id, url))

    def mark_seen(self, source: str, source_id: str, url: str, when: datetime | None = None) -> None:
        stamp = to_iso(when or utcnow())
        for key in self._seen_keys(source, source_id, url):
            self.data["seen"][key] = stamp

    # -- topics -----------------------------------------------------------
    def mark_topic_used(self, key: str, day: date) -> None:
        self.data["used_topics"][key] = day.isoformat()

    def topic_used_within(self, key: str, days: int, today: date) -> bool:
        raw = self.data["used_topics"].get(key)
        if not raw:
            return False
        try:
            used = date.fromisoformat(str(raw))
        except ValueError:
            return False
        return (today - used).days < days

    # -- quotas -----------------------------------------------------------
    def quota_used(self, provider: str, day: str) -> int:
        try:
            return int(self.data["quota"].get(day, {}).get(provider, 0))
        except (TypeError, ValueError):
            return 0

    def quota_consume(self, provider: str, day: str) -> int:
        bucket = self.data["quota"].setdefault(day, {})
        bucket[provider] = int(bucket.get(provider, 0)) + 1
        return bucket[provider]

    def quota_set(self, provider: str, day: str, value: int) -> None:
        self.data["quota"].setdefault(day, {})[provider] = int(value)

    # -- LLM cache --------------------------------------------------------
    def cache_get(self, key: str, ttl_days: int = 21) -> dict[str, Any] | None:
        entry = self.data["llm_cache"].get(key)
        if not isinstance(entry, dict):
            return None
        created = parse_iso(entry.get("created_at"))
        if not created or (utcnow() - created) > timedelta(days=ttl_days):
            return None
        result = entry.get("result")
        return result if isinstance(result, dict) else None

    def cache_set(self, key: str, result: dict[str, Any], provider: str, model: str) -> None:
        self.data["llm_cache"][key] = {
            "created_at": to_iso(utcnow()),
            "provider": provider,
            "model": model,
            "result": result,
        }

    # -- misc caches ------------------------------------------------------
    def youtube_channels(self) -> list[dict[str, Any]]:
        value = self.data.get("youtube_channels")
        return [c for c in value if isinstance(c, dict) and c.get("id")] if isinstance(value, list) else []

    def set_youtube_channels(self, channels: list[dict[str, Any]]) -> None:
        self.data["youtube_channels"] = channels

    def get_fandom_base(self) -> str:
        return str(self.data.get("fandom_base") or "")

    def set_fandom_base(self, base: str) -> None:
        self.data["fandom_base"] = base

    def set_trend(self, terms: list[str]) -> None:
        self.data["trend"] = {"terms": terms, "updated_at": to_iso(utcnow())}

    def trend_terms(self) -> list[str]:
        trend = self.data.get("trend") or {}
        terms = trend.get("terms") if isinstance(trend, dict) else None
        return [str(t) for t in terms] if isinstance(terms, list) else []

    # -- stats / failures -------------------------------------------------
    def bump(self, name: str, amount: int = 1) -> None:
        stats = self.data.setdefault("stats", {})
        stats[name] = int(stats.get(name, 0)) + amount

    def record_failure(self, context: str, message: str) -> None:
        failures = self.data.setdefault("failures", [])
        failures.append({"at": to_iso(utcnow()), "context": context, "message": message[:500]})
        self.data["failures"] = failures[-30:]

    # -- housekeeping -----------------------------------------------------
    def prune(self, seen_days: int = 45, cache_days: int = 30, quota_days: int = 3) -> None:
        now = utcnow()
        seen = self.data.get("seen", {})
        for key in list(seen):
            parsed = parse_iso(seen[key])
            if not parsed or (now - parsed) > timedelta(days=seen_days):
                seen.pop(key, None)

        cache = self.data.get("llm_cache", {})
        for key in list(cache):
            entry = cache[key]
            created = parse_iso(entry.get("created_at")) if isinstance(entry, dict) else None
            if not created or (now - created) > timedelta(days=cache_days):
                cache.pop(key, None)

        cutoff = (now.date() - timedelta(days=quota_days)).isoformat()
        quota = self.data.get("quota", {})
        for day in list(quota):
            if str(day) < cutoff:
                quota.pop(day, None)


class QueueStore:
    def __init__(self, path: Path, posts: list[QueuePost] | None = None) -> None:
        self.path = path
        self.posts: list[QueuePost] = posts or []

    @classmethod
    def load(cls, path: Path) -> "QueueStore":
        posts: list[QueuePost] = []
        if path.exists():
            try:
                raw = load_json(path, {}) or {}
                if not isinstance(raw, dict):
                    log.error("Queue file %s is not an object, starting fresh", path)
                    raw = {}
                for item in raw.get("posts", []):
                    if isinstance(item, dict):
                        try:
                            posts.append(QueuePost.from_dict(item))
                        except (TypeError, ValueError) as exc:
                            log.warning("Skipping malformed queue post: %s", exc)
            except (ValueError, OSError) as exc:
                log.error("Could not read queue %s: %s", path, exc)
        return cls(path, posts)

    def save(self) -> None:
        ordered = sorted(self.posts, key=lambda p: (p.status != "pending", p.scheduled_at or "", p.id))
        atomic_write_json(
            self.path,
            {"version": 1, "updated_at": to_iso(utcnow()), "posts": [p.to_dict() for p in ordered]},
        )

    # -- queries ----------------------------------------------------------
    def pending(self) -> list[QueuePost]:
        return [p for p in self.posts if p.status == "pending"]

    def due(self, now: datetime | None = None) -> list[QueuePost]:
        now = ensure_aware(now or utcnow())
        result = []
        for post in self.pending():
            scheduled = parse_iso(post.scheduled_at)
            if scheduled and scheduled <= now:
                result.append(post)
        return sorted(result, key=lambda p: p.scheduled_at)

    def find(self, post_id: str) -> QueuePost | None:
        return next((p for p in self.posts if p.id == post_id), None)

    # -- mutations --------------------------------------------------------
    def replace_pending(self, posts: list[QueuePost]) -> None:
        history = [p for p in self.posts if p.status != "pending"]
        self.posts = history + posts

    def mark_published(self, post_id: str, message_id: int | None) -> None:
        post = self.find(post_id)
        if not post:
            return
        post.status = "published"
        post.published_at = to_iso(utcnow())
        post.message_id = message_id
        post.last_error = None

    def mark_skipped(self, post_id: str, reason: str) -> None:
        post = self.find(post_id)
        if not post:
            return
        post.status = "skipped"
        post.last_error = reason[:400]

    def record_failure(self, post_id: str, error: str) -> int:
        post = self.find(post_id)
        if not post:
            return 0
        post.attempts += 1
        post.last_error = error[:400]
        return post.attempts

    def prune(self, days: int = 10) -> None:
        cutoff = utcnow() - timedelta(days=days)
        keep: list[QueuePost] = []
        for post in self.posts:
            if post.status == "pending":
                keep.append(post)
                continue
            stamp = parse_iso(post.published_at) or parse_iso(post.created_at)
            if stamp and stamp >= cutoff:
                keep.append(post)
        self.posts = keep
