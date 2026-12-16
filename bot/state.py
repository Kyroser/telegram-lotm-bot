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

SCHEMA_VERSION = 4

DEFAULT_STATE: dict[str, Any] = {
    # `version` is kept at 2 for backward compatibility with old scripts/tests;
    # `schema_version` tracks the upgrade migrations explicitly.
    "version": 2,
    "schema_version": SCHEMA_VERSION,
    "seen": {},
    "used_topics": {},
    "quota": {},
    "llm_cache": {},
    "youtube_channels": [],
    "fandom_base": "",
    "trend": {"terms": [], "updated_at": None},
    "last_collect": None,
    "last_publish": None,
    "stats": {"published": 0, "llm_calls": 0, "skipped": 0, "collected": 0, "qc_passed": 0, "qc_rejected": 0},
    "failures": [],
    "last_sources": [],
    "admin_offset": 0,
    "paused": False,
    "notes": [],
    # Last N raw openings/closings (for the prompt) and their signatures
    # (for the hard anti-repetition checks). Defaults to 15 in config.
    "recent_openings": [],
    "recent_closings": [],
    "recent_opening_sigs": [],
    "recent_closing_sigs": [],
    "recent_emoji_sets": [],
    "recent_templates": [],
    # Entity cooldowns: pathway / character / organization -> last day used.
    "entity_cooldowns": {},
    # Angle ids -> last day used (default 30-day cooldown).
    "angle_usage": {},
    "proposed_angles": [],
    # Last published posts (similarity corpus + variety metrics).
    "published_history": [],
    "editor_log": {},
    "variety_log": {},
    "content_plan": {},
    "feedback": {},
    "image_requests": {},
    "approvals": {},
    "channel_username": "",
    "last_report_date": None,
    "last_report_summary": "",
    "llm_events": [],
    "wiki_cache": {},
    "history": [],
}


def _merge_defaults(data: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(DEFAULT_STATE)
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key].update(value)
        else:
            merged[key] = value
    # Migrate old state files in place (non-destructive).
    try:
        merged["schema_version"] = max(int(merged.get("schema_version") or 0), SCHEMA_VERSION)
    except (TypeError, ValueError):
        merged["schema_version"] = SCHEMA_VERSION
    dict_keys = (
        "seen", "used_topics", "quota", "llm_cache", "trend", "stats",
        "feedback", "image_requests", "approvals", "content_plan", "wiki_cache",
        "entity_cooldowns", "angle_usage", "editor_log", "variety_log",
    )
    for dict_key in dict_keys:
        if not isinstance(merged.get(dict_key), dict):
            merged[dict_key] = copy.deepcopy(DEFAULT_STATE[dict_key])
    list_keys = (
        "failures", "last_sources", "notes", "recent_openings", "recent_closings",
        "recent_opening_sigs", "recent_closing_sigs", "recent_emoji_sets",
        "recent_templates", "proposed_angles", "published_history", "llm_events",
        "history",
    )
    for list_key in list_keys:
        if not isinstance(merged.get(list_key), list):
            merged[list_key] = copy.deepcopy(DEFAULT_STATE[list_key])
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

    # -- v3 admin / planning / feedback helpers ---------------------------
    def get_admin_offset(self) -> int:
        try:
            return max(0, int(self.data.get("admin_offset") or 0))
        except (TypeError, ValueError):
            return 0

    def set_admin_offset(self, offset: int) -> None:
        self.data["admin_offset"] = max(0, int(offset))

    @property
    def paused(self) -> bool:
        return bool(self.data.get("paused", False))

    def set_paused(self, value: bool) -> None:
        self.data["paused"] = bool(value)

    def add_note(self, text: str, limit: int = 10) -> None:
        notes = self.data.setdefault("notes", [])
        notes.append({"at": to_iso(utcnow()), "text": text.strip()[:500]})
        self.data["notes"] = notes[-max(1, limit):]

    def recent_notes(self, limit: int = 10) -> list[str]:
        notes = self.data.get("notes") or []
        return [str(n.get("text") if isinstance(n, dict) else n)[:500] for n in notes[-limit:]]

    def record_opening(self, title: str, sig: str | int = "", limit: int = 15) -> None:
        # Backward-compatible call style: record_opening(text, 10).
        if isinstance(sig, int):
            limit, sig = sig, ""
        title = (title or "").strip()[:240]
        if not title:
            return
        openings = list(self.data.get("recent_openings") or [])
        openings.append(title)
        self.data["recent_openings"] = openings[-max(1, limit):]
        if sig:
            sigs = list(self.data.get("recent_opening_sigs") or [])
            sigs.append(str(sig)[:240])
            self.data["recent_opening_sigs"] = sigs[-max(1, limit):]

    def recent_openings(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_openings") or [])[-limit:]]

    def recent_opening_sigs(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_opening_sigs") or [])[-limit:]]

    def record_closing(self, text: str, sig: str = "", limit: int = 15) -> None:
        text = (text or "").strip()[:240]
        if not text:
            return
        closings = list(self.data.get("recent_closings") or [])
        closings.append(text)
        self.data["recent_closings"] = closings[-max(1, limit):]
        if sig:
            sigs = list(self.data.get("recent_closing_sigs") or [])
            sigs.append(str(sig)[:240])
            self.data["recent_closing_sigs"] = sigs[-max(1, limit):]

    def recent_closings(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_closings") or [])[-limit:]]

    def recent_closing_sigs(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_closing_sigs") or [])[-limit:]]

    def record_emoji_set(self, value: str, limit: int = 15) -> None:
        value = str(value or "")[:80]
        if not value:
            return
        sets = list(self.data.get("recent_emoji_sets") or [])
        sets.append(value)
        self.data["recent_emoji_sets"] = sets[-max(1, limit):]

    def recent_emoji_sets(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_emoji_sets") or [])[-limit:]]

    def record_template(self, template_id: str, limit: int = 15) -> None:
        template_id = str(template_id or "").strip()[:80]
        if not template_id:
            return
        templates = list(self.data.get("recent_templates") or [])
        templates.append(template_id)
        self.data["recent_templates"] = templates[-max(1, limit):]

    def recent_templates(self, limit: int = 15) -> list[str]:
        return [str(x) for x in (self.data.get("recent_templates") or [])[-limit:]]

    def record_style(self, post: Any, limit: int = 15) -> None:
        """Record opening/closing/emoji/template fingerprints for a post."""
        body = str(getattr(post, "body", "") or "")
        title = str(getattr(post, "hook_title", "") or "")
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        opening_raw = lines[0] if lines else title
        closing_raw = lines[-1] if lines else ""
        opening_sig = str(getattr(post, "opening_sig", "") or "")
        closing_sig = str(getattr(post, "closing_sig", "") or "")
        emoji = str(getattr(post, "emoji_set", "") or "")
        template_id = str(getattr(post, "template", "") or "")
        self.record_opening(opening_raw or title, opening_sig, limit)
        if closing_raw:
            self.record_closing(closing_raw, closing_sig, limit)
        if emoji:
            self.record_emoji_set(emoji, limit)
        if template_id:
            self.record_template(template_id, limit)

    # -- angle / entity cooldowns ----------------------------------------
    @staticmethod
    def _norm_key(value: str) -> str:
        text = str(value or "").strip().lower()
        return " ".join(text.split())[:160]

    def mark_angle_used(self, angle_id: str, day: date) -> None:
        key = self._norm_key(angle_id)
        if not key:
            return
        self.data.setdefault("angle_usage", {})[key] = day.isoformat()

    def angle_used_within(self, angle_id: str, days: int, today: date) -> bool:
        key = self._norm_key(angle_id)
        raw = (self.data.get("angle_usage") or {}).get(key)
        if not raw:
            return False
        try:
            used = date.fromisoformat(str(raw))
        except (TypeError, ValueError):
            return False
        return (today - used).days < max(1, int(days))

    def mark_entity_used(self, entity: str, day: date) -> None:
        key = self._norm_key(entity)
        if not key or key in ("—", "-", "این موضوع", "این شخصیت", "این مسیر"):
            return
        self.data.setdefault("entity_cooldowns", {})[key] = day.isoformat()

    def entity_used_within(self, entity: str, days: int, today: date) -> bool:
        key = self._norm_key(entity)
        if not key:
            return False
        raw = (self.data.get("entity_cooldowns") or {}).get(key)
        if not raw:
            return False
        try:
            used = date.fromisoformat(str(raw))
        except (TypeError, ValueError):
            return False
        return (today - used).days < max(1, int(days))

    def last_entity_day(self, entity: str) -> str:
        key = self._norm_key(entity)
        return str((self.data.get("entity_cooldowns") or {}).get(key) or "")

    # -- published history / editor log ----------------------------------
    def record_published_history(self, post: Any, day: date | None = None, *,
                                 limit: int = 60) -> dict[str, Any]:
        text = f"{getattr(post, 'hook_title', '')}\n{getattr(post, 'body', '')}".strip()
        entry = {
            "id": str(getattr(post, "id", "") or ""),
            "day": (day.isoformat() if day else str(getattr(post, "day", "") or "")),
            "kind": str(getattr(post, "kind", "") or ""),
            "source": str(getattr(post, "source", "") or ""),
            "entity": str(getattr(post, "entity", "") or ""),
            "angle_id": str(getattr(post, "angle_id", "") or ""),
            "template": str(getattr(post, "template", "") or ""),
            "length_class": str(getattr(post, "length_class", "") or ""),
            "opening_sig": str(getattr(post, "opening_sig", "") or ""),
            "closing_sig": str(getattr(post, "closing_sig", "") or ""),
            "emoji_set": str(getattr(post, "emoji_set", "") or ""),
            "title": str(getattr(post, "hook_title", "") or "")[:300],
            "text": text[:4000],
            "published_at": str(getattr(post, "published_at", "") or to_iso(utcnow())),
        }
        history = [item for item in (self.data.get("published_history") or [])
                   if isinstance(item, dict) and item.get("id") != entry["id"]]
        history.append(entry)
        self.data["published_history"] = history[-max(1, limit):]
        return entry

    def recent_published(self, limit: int = 30) -> list[dict[str, Any]]:
        history = [item for item in (self.data.get("published_history") or [])
                   if isinstance(item, dict)]
        return history[-max(1, limit):]

    def record_editor_log(self, day: str, payload: dict[str, Any]) -> None:
        logs = self.data.setdefault("editor_log", {})
        logs[str(day)] = payload
        # Keep the two most recent weeks (cheap file size guard).
        for old in sorted(logs)[:-14]:
            logs.pop(old, None)

    def editor_log_for(self, day: str) -> dict[str, Any]:
        logs = self.data.get("editor_log") or {}
        value = logs.get(str(day)) if isinstance(logs, dict) else None
        return value if isinstance(value, dict) else {}

    def set_sources(self, results: list[dict[str, Any]]) -> None:
        self.data["last_sources"] = results[-20:]

    def last_sources(self) -> list[dict[str, Any]]:
        value = self.data.get("last_sources") or []
        return [r for r in value if isinstance(r, dict)] if isinstance(value, list) else []

    def record_llm_event(self, kind: str, message: str, provider: str = "") -> None:
        events = self.data.setdefault("llm_events", [])
        events.append({
            "at": to_iso(utcnow()),
            "kind": kind,
            "provider": provider,
            "message": str(message)[:300],
        })
        self.data["llm_events"] = events[-50:]

    def record_feedback(self, post_id: str, kind: str, topic: str, metric: str, value: float) -> None:
        feedback = self.data.setdefault("feedback", {})
        entry = feedback.get(post_id) if isinstance(feedback.get(post_id), dict) else {}
        entry.setdefault("kind", kind)
        entry.setdefault("topic", topic)
        entry.setdefault("metrics", {})
        entry["metrics"][metric] = value
        entry["updated_at"] = to_iso(utcnow())
        feedback[post_id] = entry

    def feedback_weights(self) -> dict[str, dict[str, float]]:
        """Aggregate average reactions/poll participation per kind (simple, robust)."""
        totals: dict[str, dict[str, float]] = {}
        for entry in (self.data.get("feedback") or {}).values():
            if not isinstance(entry, dict):
                continue
            kind = str(entry.get("kind") or "")
            if not kind:
                continue
            bucket = totals.setdefault(kind, {"sum": 0.0, "n": 0.0})
            metrics = entry.get("metrics") or {}
            value = 0.0
            for key in ("reactions", "poll_votes"):
                try:
                    value += max(0.0, float(metrics.get(key, 0) or 0))
                except (TypeError, ValueError):
                    pass
            if "reactions" in metrics or "poll_votes" in metrics:
                bucket["sum"] += value
                bucket["n"] += 1.0
        return {kind: {"avg": (v["sum"] / v["n"]) if v["n"] else 0.0, "n": v["n"]} for kind, v in totals.items()}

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

        wiki = self.data.get("wiki_cache", {})
        if isinstance(wiki, dict):
            for key in list(wiki):
                entry = wiki[key]
                created = parse_iso(entry.get("fetched_at")) if isinstance(entry, dict) else None
                if not created or (now - created) > timedelta(days=cache_days):
                    wiki.pop(key, None)

        # Keep cooldown maps bounded in file size.
        today = now.date()
        for key_name, keep_days in (("entity_cooldowns", 45), ("angle_usage", 75)):
            bucket = self.data.get(key_name)
            if not isinstance(bucket, dict):
                continue
            for key in list(bucket):
                try:
                    used = date.fromisoformat(str(bucket[key]))
                except (TypeError, ValueError):
                    bucket.pop(key, None)
                    continue
                if (today - used).days > keep_days:
                    bucket.pop(key, None)
        logs = self.data.get("editor_log")
        if isinstance(logs, dict):
            cutoff_day = (today - timedelta(days=14)).isoformat()
            for key in list(logs):
                if str(key) < cutoff_day:
                    logs.pop(key, None)
        variety_log = self.data.get("variety_log")
        if isinstance(variety_log, dict):
            cutoff_day = (today - timedelta(days=30)).isoformat()
            for key in list(variety_log):
                if str(key) < cutoff_day:
                    variety_log.pop(key, None)


QUEUE_SCHEMA_VERSION = 2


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
        ordered = sorted(
            self.posts,
            key=lambda p: (p.status not in ("pending", "needs_image"), p.scheduled_at or "", p.id),
        )
        atomic_write_json(
            self.path,
            {
                "version": 1,
                "schema_version": QUEUE_SCHEMA_VERSION,
                "updated_at": to_iso(utcnow()),
                "posts": [p.to_dict() for p in ordered],
            },
        )

    # -- queries ----------------------------------------------------------
    def pending(self) -> list[QueuePost]:
        return [p for p in self.posts if p.status == "pending"]

    def active(self) -> list[QueuePost]:
        """Posts still eligible to publish: pending or waiting for an admin image."""
        return [p for p in self.posts if p.status in ("pending", "needs_image")]

    def needs_image(self) -> list[QueuePost]:
        return [p for p in self.posts if p.status == "needs_image"]

    def due(self, now: datetime | None = None) -> list[QueuePost]:
        now = ensure_aware(now or utcnow())
        result = []
        for post in self.active():
            scheduled = parse_iso(post.scheduled_at)
            if scheduled and scheduled <= now:
                result.append(post)
        # Breaking posts jump the queue; otherwise oldest scheduled first.
        return sorted(result, key=lambda p: (not p.breaking, p.scheduled_at))

    def find(self, post_id: str) -> QueuePost | None:
        return next((p for p in self.posts if p.id == post_id), None)

    # -- mutations --------------------------------------------------------
    def replace_pending(self, posts: list[QueuePost]) -> None:
        new_ids = {p.id for p in posts}
        history = [
            p for p in self.posts
            if p.status not in ("pending", "needs_image") and p.id not in new_ids
        ]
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

    def mark_needs_image(self, post_id: str, when: datetime | None = None) -> QueuePost | None:
        post = self.find(post_id)
        if not post:
            return None
        post.status = "needs_image"
        post.needs_image_since = to_iso(when or utcnow())
        return post

    def attach_admin_photo(self, post_id: str, file_id: str) -> QueuePost | None:
        post = self.find(post_id)
        if not post:
            return None
        post.image_file_id = file_id
        post.image_url = None
        post.image_path = None
        post.image_source = "admin"
        post.image_note = ""
        post.needs_image_since = None
        if post.status == "needs_image":
            post.status = "pending"
        post.last_error = None
        return post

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
            if post.status in ("pending", "needs_image"):
                keep.append(post)
                continue
            stamp = parse_iso(post.published_at) or parse_iso(post.created_at)
            if stamp and stamp >= cutoff:
                keep.append(post)
        self.posts = keep
