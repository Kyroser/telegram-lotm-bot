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
    "meme_art": "میم و فن‌آرت",
    "video": "ویدیو",
    "wiki": "دانش‌نامه",
    "lore_pathway": "مسیر روز",
    "lore_character": "شخصیت روز",
    "trivia": "دانستنی",
    "quiz": "کوییز",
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
        return cls(**clean)


@dataclass(slots=True)
class SourceResult:
    source: str
    items: list[RawItem] = field(default_factory=list)
    error: str | None = None
    elapsed_seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None
