"""LLM provider interface + strict output validation.

Providers return raw model text. Everything that turns text into something we
are willing to publish lives here, so a hallucinated or malformed answer can
never reach the channel.
"""

from __future__ import annotations

import json
import logging
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from bot.errors import LLMError
from bot.models import SPOILER_LEVELS, SPOILER_RANK
from bot.utils import truncate

log = logging.getLogger(__name__)

MAX_TITLE = 90
MIN_BODY = 200
# Minimum body sizes per length class. Short posts are intentionally 1-3
# punchy lines; medium/long keep the old substance guard.
MIN_BODY_BY_LENGTH = {
    "short": 8,
    "medium": 80,
    "long": 250,
}
DEFAULT_MIN_BODY = MIN_BODY_BY_LENGTH["medium"]


@dataclass(slots=True)
class GeneratedPost:
    hook_title: str
    body: str
    spoiler_level: str
    hashtags: list[str]
    spoiler_reason: str = ""
    provider: str = ""
    model: str = ""
    extra: dict = field(default_factory=dict)


class LLMProvider(ABC):
    name = "base"

    def __init__(self, cfg, api_key: str) -> None:
        self.cfg = cfg
        self.api_key = api_key

    @abstractmethod
    def generate(self, system: str, user: str) -> tuple[str, str]:
        """Return (raw_text, model_used). Raises LLMQuotaExceeded / LLMError."""


def extract_json_object(text: str) -> dict:
    """Pull the first JSON object out of a model answer."""
    if not text or not text.strip():
        raise LLMError("Empty model response")
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start < 0 or end <= start:
        raise LLMError("Model response contains no JSON object")
    candidate = cleaned[start : end + 1]
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise LLMError(f"Invalid JSON from model: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("Model JSON is not an object")
    return data


def normalize_spoiler(value: object) -> str:
    text = str(value or "").strip().lower()
    if text in SPOILER_LEVELS:
        return text
    if any(word in text for word in ("novel", "book", "رمان", "کتاب")):
        return "novel"
    if any(word in text for word in ("anime", "donghua", "انیمه", "دانگهوا")):
        return "anime"
    if any(word in text for word in ("none", "no-spoiler", "no spoiler", "بدون", "هیچ")):
        return "none"
    return "novel"  # conservative default


def _clean_inline(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = text.replace("**", "").replace("__", "").replace("`", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    return text


def sanitize_title(value: object) -> str:
    text = _clean_inline(str(value or "")).strip().strip("\"'«»“”")
    text = re.sub(r"\s+", " ", text)
    return truncate(text, MAX_TITLE)


def sanitize_body(value: object, max_chars: int = 900) -> str:
    text = str(value or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _clean_inline(text)
    # Drop a source line if the model tried to add one; the renderer adds it.
    lines = []
    for line in text.split("\n"):
        if re.match(r"^\s*(منبع|source|link)\s*[:：]", line, re.IGNORECASE):
            continue
        lines.append(line.rstrip())
    text = "\n".join(lines)
    # Hashtags are rendered separately; drop a trailing line of only hashtags.
    kept = [line for line in text.split("\n") if not re.fullmatch(r"\s*(?:#\S+\s*)+", line)]
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return truncate(text, max_chars)


def sanitize_hashtags(
    values: object,
    defaults: list[str] | None = None,
    minimum: int = 0,
    maximum: int = 3,
) -> list[str]:
    raw: list[str] = []
    if isinstance(values, str):
        raw = re.split(r"[\s,،]+", values)
    elif isinstance(values, (list, tuple)):
        for value in values:
            raw.extend(re.split(r"[\s,،]+", str(value)))

    cleaned: list[str] = []
    seen: set[str] = set()
    for value in raw:
        tag = re.sub(r"[^\w\u0600-\u06FF\u200c]+", "", str(value).strip().lstrip("#"))
        if not tag or len(tag) > 30:
            continue
        if not re.search(r"[A-Za-z\u0600-\u06FF]", tag):
            continue
        tag = "#" + tag
        key = tag.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(tag)
        if len(cleaned) >= maximum:
            break

    for fallback in defaults or []:
        if len(cleaned) >= minimum:
            break
        tag = str(fallback).strip()
        if not tag:
            continue
        if not tag.startswith("#"):
            tag = "#" + tag.lstrip("#")
        if tag.lower() not in seen:
            seen.add(tag.lower())
            cleaned.append(tag)
    return cleaned[:maximum]


def build_generated(
    data: dict,
    *,
    defaults: list[str],
    max_chars: int,
    provider: str,
    model: str,
    spoiler_hint: str = "none",
    length_class: str = "",
    hashtag_minimum: int = 0,
    hashtag_maximum: int = 3,
) -> GeneratedPost:
    title = sanitize_title(data.get("hook_title") or data.get("title"))
    body = sanitize_body(data.get("body") or data.get("text"), max_chars=max_chars)
    if not title:
        raise LLMError("Model returned an empty title")
    min_body = MIN_BODY_BY_LENGTH.get(str(length_class or ""), DEFAULT_MIN_BODY)
    if len(body) < min_body:
        raise LLMError(
            f"Model body too short ({len(body)} chars < {min_body} for "
            f"{length_class or 'medium'})"
        )

    level = normalize_spoiler(data.get("spoiler_level"))
    hint = normalize_spoiler(spoiler_hint) if spoiler_hint else "none"
    if SPOILER_RANK[hint] > SPOILER_RANK[level]:
        log.info("Upgrading spoiler level %s -> %s because the source is flagged", level, hint)
        level = hint

    return GeneratedPost(
        hook_title=title,
        body=body,
        spoiler_level=level,
        hashtags=sanitize_hashtags(
            data.get("hashtags"),
            defaults,
            minimum=max(0, int(hashtag_minimum)),
            maximum=max(0, int(hashtag_maximum)),
        ),
        spoiler_reason=str(data.get("spoiler_reason") or "")[:200],
        provider=provider,
        model=model,
    )
