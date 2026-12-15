"""Telegram HTML rendering and a tag-safe 4096-character splitter."""

from __future__ import annotations

import logging
import re

from bot.config import Config
from bot.models import QueuePost
from bot.utils import escape_attr, escape_html, strip_html

log = logging.getLogger(__name__)

VOID_TAGS = {"br"}
TAG_TOKEN_RE = re.compile(r"(<[^>]*>)")
TAG_NAME_RE = re.compile(r"</?\s*([A-Za-z][A-Za-z0-9-]*)")
DEFAULT_LIMIT = 3800  # Telegram hard limit is 4096; keep UTF-16/emoji headroom


def spoiler_badge(level: str) -> str:
    if level == "novel":
        return "⚠️ اسپویلر رمان"
    if level == "anime":
        return "⚠️ اسپویلر سطح انیمه/دانگهوا"
    return ""


def should_wrap_spoiler(level: str, cfg: Config) -> bool:
    if level == "novel":
        return True
    if level == "anime":
        return cfg.get_bool("content.wrap_anime_spoilers", True)
    return False


def render_post(post: QueuePost, cfg: Config) -> str:
    parts: list[str] = []

    title = escape_html(post.hook_title).strip()
    if title:
        parts.append(f"<b>{title}</b>")

    badge = spoiler_badge(post.spoiler_level)
    if badge:
        parts.append(badge)

    body = escape_html(post.body).strip()
    if body:
        if should_wrap_spoiler(post.spoiler_level, cfg):
            body = f"<tg-spoiler>{body}</tg-spoiler>"
        parts.append(body)

    image_note = str(getattr(post, "image_note", "") or "").strip()
    if image_note and getattr(post, "image_source", "") == "ai":
        parts.append(escape_html(image_note))

    if post.source_url:
        label = escape_html(post.credit or "منبع")
        parts.append(f'🔗 منبع: <a href="{escape_attr(post.source_url)}">{label}</a>')

    if post.hashtags:
        parts.append(" ".join(post.hashtags))

    signature = str(cfg.get("channel.signature") or "").strip()
    if signature:
        parts.append(escape_html(signature))

    return "\n\n".join(part for part in parts if part)


def _safe_cut(text: str, maxlen: int) -> int:
    if maxlen >= len(text):
        return len(text)
    cut = max(1, maxlen)
    # Never cut in the middle of an HTML entity like &amp;
    amp = text.rfind("&", 0, cut)
    semi = text.rfind(";", 0, cut)
    if amp > semi and (cut - amp) < 12:
        cut = amp
    for sep in ("\n\n", "\n", ". ", "! ", "? ", "؟ ", "، ", " "):
        index = text.rfind(sep, 0, cut)
        if index >= int(maxlen * 0.5):
            return index + len(sep)
    return cut


def split_html(text: str, limit: int = DEFAULT_LIMIT) -> list[str]:
    """Split Telegram HTML without breaking tags, entities or spoilers."""
    text = text or ""
    if limit < 256:
        raise ValueError("limit is too small")
    if len(text) <= limit:
        return [text] if text.strip() else []

    chunks: list[str] = []
    buffer: list[str] = []
    size = 0
    stack: list[tuple[str, str]] = []

    def closing() -> str:
        return "".join(f"</{name}>" for name, _ in reversed(stack))

    def reopen() -> None:
        nonlocal buffer, size
        buffer = [tag for _, tag in stack]
        size = sum(len(tag) for tag in buffer)

    def flush() -> None:
        nonlocal buffer, size
        chunk = "".join(buffer) + closing()
        if chunk.strip():
            chunks.append(chunk)
        reopen()

    for token in TAG_TOKEN_RE.split(text):
        if not token:
            continue
        if token.startswith("<") and token.endswith(">"):
            match = TAG_NAME_RE.match(token)
            if not match:
                buffer.append(token)
                size += len(token)
                continue
            name = match.group(1).lower()
            if token.startswith("</"):
                for index in range(len(stack) - 1, -1, -1):
                    if stack[index][0] == name:
                        stack.pop(index)
                        break
                buffer.append(token)
                size += len(token)
            else:
                self_closing = token.rstrip().endswith("/>") or name in VOID_TAGS
                buffer.append(token)
                size += len(token)
                if not self_closing:
                    stack.append((name, token))
            continue

        remaining = token
        while remaining:
            reserve = len(closing()) + 8
            available = limit - size - reserve
            if available <= 40:
                flush()
                continue
            if len(remaining) <= available:
                buffer.append(remaining)
                size += len(remaining)
                remaining = ""
            else:
                cut = _safe_cut(remaining, available)
                buffer.append(remaining[:cut])
                size += cut
                remaining = remaining[cut:]
                flush()

    final = "".join(buffer) + closing()
    if final.strip():
        chunks.append(final)
    return chunks


def plain_text(post: QueuePost, cfg: Config) -> str:
    return strip_html(render_post(post, cfg))
