"""Data structures shared by sources, LLM, planner and publisher."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from bot.utils import ensure_aware, utcnow

SPOILER_LEVELS = ("none", "anime", "novel")
SPOILER_RANK = {"none": 0, "anime": 1, "novel": 2}

KIND_LABELS_FA = {
    "news": "خبر",
    "discussion": "بحث و نظریه",
    "mini_discussion": "بحث کوچک",
    "meme_art": "میم و فن‌آرت",
    "fan_art_spotlight": "فن‌آرت ویژه",
    "video": "ویدیو",
    "wiki": "دانش‌نامه",
    "lore_pathway": "مسیر روز",
    "lore_character": "شخصیت روز",
    "trivia": "دانستنی",
    "quiz": "کوییز",
    "if_liked": "اگر این را دوست داشتی",
    "top5": "پنج‌تای برتر",
    "this_day": "این روز در داستان",
    "mini_theory": "نظریه‌ی کوچک روز",
    "versus": "روبه‌رو",
    "sequence_ladder": "نردبان سکانس",
    "poll": "نظرسنجی هفته",
    "trend": "ترند",
}


@dataclass(slots=True)
class RawItem:
    """One candidate collected from a source, before LLM processing."""

    source: str
    source_id: str
    title: str
    url: str
    published_at: datetime
    summary: str = ""
    author: str = ""
    score: float = 0.0
    comments: int = 0
    image_url: str | None = None
    kind_hint: str = "news"
    spoiler_hint: str = "none"
    extra: dict[str, Any] = field(default_factory=dict)
    relevance: float = 0.0
    final_score: float = 0.0

    def age_hours(self, now: datetime | None = None) -> float:
        now = now or utcnow()
        return max(0.0, (ensure_aware(now) - ensure_aware(self.published_at)).total_seconds() / 3600)

    @property
    def kind(self) -> str:
        return self.kind_hint or "news"

    def display_source(self) -> str:
        if self.source == "reddit":
            return f"r/{self.extra.get('subreddit', 'reddit')}"
        if self.source == "youtube":
            return self.extra.get("channel_name") or "YouTube"
        if self.source == "news":
            return self.extra.get("publisher") or "خبر"
        if self.source == "fandom":
            return "ویکی لرد آو د میستریز"
        if self.source == "twitter":
            return "X / Twitter"
        if self.source == "trends":
            return "Google Trends"
        return self.source


@dataclass(slots=True)
class QueuePost:
    """A fully prepared post waiting for its scheduled slot."""

    id: str
    day: str
    kind: str
    source: str
    source_id: str
    source_url: str
    source_title: str
    credit: str
    hook_title: str
    body: str
    spoiler_level: str
    hashtags: list[str]
    scheduled_at: str
    created_at: str
    image_url: str | None = None
    poll: dict[str, Any] | None = None
    status: str = "pending"
    attempts: int = 0
    published_at: str | None = None
    message_id: int | None = None
    llm_provider: str = ""
    source_score: float = 0.0
    last_error: str | None = None
    # Image pipeline / admin workflow / approval fields (schema v3 additions;
    # all defaults keep old queue.json files compatible).
    image_path: str | None = None
    image_file_id: str | None = None
    image_source: str = ""
    image_note: str = ""
    needs_image_since: str | None = None
    image_request_message_id: int | None = None
    approval_state: str = ""
    approval_sent_at: str | None = None
    breaking: bool = False
    format_label: str = ""
    poll_id: str | None = None
    # Variety / content-quality metadata (schema v4, all optional for old queues).
    angle_id: str = ""
    angle_text: str = ""
    entity: str = ""
    template: str = ""
    length_class: str = ""
    quality_score: float = 0.0
    opening_sig: str = ""
    closing_sig: str = ""
    emoji_set: str = ""
    editor_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "day": self.day,
            "kind": self.kind,
            "source": self.source,
            "source_id": self.source_id,
            "source_url": self.source_url,
            "source_title": self.source_title,
            "credit": self.credit,
            "hook_title": self.hook_title,
            "body": self.body,
            "spoiler_level": self.spoiler_level,
            "hashtags": list(self.hashtags),
            "scheduled_at": self.scheduled_at,
            "created_at": self.created_at,
            "image_url": self.image_url,
            "poll": self.poll,
            "status": self.status,
            "attempts": self.attempts,
            "published_at": self.published_at,
            "message_id": self.message_id,
            "llm_provider": self.llm_provider,
            "source_score": self.source_score,
            "last_error": self.last_error,
            "image_path": self.image_path,
            "image_file_id": self.image_file_id,
            "image_source": self.image_source,
            "image_note": self.image_note,
            "needs_image_since": self.needs_image_since,
            "image_request_message_id": self.image_request_message_id,
            "approval_state": self.approval_state,
            "approval_sent_at": self.approval_sent_at,
            "breaking": bool(self.breaking),
            "format_label": self.format_label,
            "poll_id": self.poll_id,
            "angle_id": self.angle_id,
            "angle_text": self.angle_text,
            "entity": self.entity,
            "template": self.template,
            "length_class": self.length_class,
            "quality_score": self.quality_score,
            "opening_sig": self.opening_sig,
            "closing_sig": self.closing_sig,
            "emoji_set": self.emoji_set,
            "editor_flags": list(self.editor_flags),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QueuePost":
        allowed = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        clean = {k: v for k, v in data.items() if k in allowed}
        clean.setdefault("id", "")
        clean.setdefault("day", "")
        clean.setdefault("kind", "news")
        clean.setdefault("source", "")
        clean.setdefault("source_id", "")
        clean.setdefault("source_url", "")
        clean.setdefault("source_title", "")
        clean.setdefault("credit", "")
        clean.setdefault("hook_title", "")
        clean.setdefault("body", "")
        clean.setdefault("spoiler_level", "none")
        clean.setdefault("hashtags", [])
        clean.setdefault("scheduled_at", "")
        clean.setdefault("created_at", "")
        if clean["spoiler_level"] not in SPOILER_LEVELS:
            clean["spoiler_level"] = "novel"
        if not isinstance(clean.get("hashtags"), list):
            clean["hashtags"] = []
        if not isinstance(clean.get("poll"), (dict, type(None))):
            clean["poll"] = None
        if clean.get("approval_state") not in ("", None, "pending", "approved", "skipped"):
            clean["approval_state"] = ""
        if not isinstance(clean.get("editor_flags"), list):
            clean["editor_flags"] = []
        for key in ("angle_id", "angle_text", "entity", "template", "length_class",
                    "opening_sig", "closing_sig", "emoji_set"):
            if clean.get(key) is None:
                clean[key] = ""
        try:
            clean["quality_score"] = float(clean.get("quality_score") or 0.0)
        except (TypeError, ValueError):
            clean["quality_score"] = 0.0
        return cls(**clean)

    @property
    def has_image(self) -> bool:
        return bool(self.image_file_id or self.image_url or self.image_path)

    @property
    def topic_key(self) -> str:
        """Stable topic key used for cooldowns and feedback stats."""
        return f"{self.kind}:{self.source_id or self.source_title or self.id}"


@dataclass(slots=True)
class SourceResult:
    source: str
    items: list[RawItem] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None
