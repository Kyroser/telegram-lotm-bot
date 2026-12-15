"""Build local (no-LLM) posts: pathway, character, trivia and native quiz polls."""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any
from urllib.parse import quote

from bot.config import Config
from bot.llm.base import normalize_spoiler, sanitize_hashtags
from bot.models import QueuePost
from bot.utils import short_hash, to_iso

log = logging.getLogger(__name__)


def _wiki_base(cfg: Config) -> str:
    return str(cfg.get("sources.fandom.base_url") or "https://lordofthemysteries.fandom.com").rstrip("/")


def _wiki_url(cfg: Config, title: str) -> str:
    safe = "()_-,.'"
    return f"{_wiki_base(cfg)}/wiki/{quote(title.replace(' ', '_'), safe=safe)}"


def _make_post(
    *,
    cfg: Config,
    kind: str,
    topic: dict[str, Any],
    day: date,
    now: datetime,
    hook_title: str,
    body: str,
    tags: list[str],
    source_url: str,
    source_title: str,
    credit: str,
    poll: dict[str, Any] | None = None,
) -> QueuePost:
    topic_id = str(topic.get("id") or "topic")
    hashtags = sanitize_hashtags(tags, [str(h) for h in cfg.get_list("content.default_hashtags")])
    return QueuePost(
        id=f"{day.isoformat()}-{kind}-{topic_id}-{short_hash(day.isoformat(), kind, topic_id, length=4)}",
        day=day.isoformat(),
        kind=kind,
        source="local",
        source_id=f"local:{kind}:{topic_id}",
        source_url=source_url,
        source_title=source_title,
        credit=credit,
        hook_title=hook_title,
        body=body,
        spoiler_level=normalize_spoiler(topic.get("spoiler", "anime")),
        hashtags=hashtags,
        scheduled_at="",
        created_at=to_iso(now),
        image_url=None,
        poll=poll,
        source_score=0.0,
    )


def pathway_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    name_fa = str(topic.get("name_fa") or topic.get("name_en") or "مسیر")
    summary = str(topic.get("summary_fa") or "")
    seq9 = str(topic.get("seq9_fa") or topic.get("seq9_en") or "—")
    notable = str(topic.get("notable_fa") or "—")
    body = f"{summary}\n\n🧬 سکانس ۹: {seq9}\n👤 چهره‌های آشنا: {notable}"
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="lore_pathway",
        topic=topic,
        day=day,
        now=now,
        hook_title=f"مسیر روز: {name_fa}",
        body=body,
        tags=tags,
        source_url=_wiki_url(cfg, str(topic.get("name_en") or name_fa)),
        source_title=name_fa,
        credit="ویکی لرد آو د میستریز",
    )


def character_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    name_fa = str(topic.get("name_fa") or topic.get("name_en") or "شخصیت")
    summary = str(topic.get("summary_fa") or "")
    role = str(topic.get("role_fa") or "")
    body = f"{summary}\n\n📖 نقش: {role}" if role else summary
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="lore_character",
        topic=topic,
        day=day,
        now=now,
        hook_title=f"شخصیت روز: {name_fa}",
        body=body,
        tags=tags,
        source_url=_wiki_url(cfg, str(topic.get("name_en") or name_fa)),
        source_title=name_fa,
        credit="ویکی لرد آو د میستریز",
    )


def trivia_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    text = str(topic.get("text_fa") or "")
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="trivia",
        topic=topic,
        day=day,
        now=now,
        hook_title="💡 دانستنی لرد آو د میستریز",
        body=text,
        tags=tags,
        source_url=_wiki_url(cfg, "Lord of the Mysteries Wiki"),
        source_title="دانستنی",
        credit="ویکی لرد آو د میستریز",
    )


def quiz_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost | None:
    question = str(topic.get("question_fa") or "").strip()
    options = [str(o).strip() for o in topic.get("options_fa", []) if str(o).strip()]
    if len(question) < 3 or len(options) < 2:
        return None

    correct = int(topic.get("correct", 0) or 0)
    if correct < 0 or correct >= len(options):
        correct = 0
    explanation = str(topic.get("explanation_fa") or "").strip()[:200]

    poll = {
        "question": question[:300],
        "options": [o[:100] for o in options[:10]],
        "correct_option_id": correct,
        "explanation": explanation,
    }
    tags = ["#کوییز", "#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="quiz",
        topic=topic,
        day=day,
        now=now,
        hook_title="🧠 کوییز لرد آو د میستریز",
        body="",
        tags=tags,
        source_url="",
        source_title=question,
        credit="",
        poll=poll,
    )


BUILDERS = {
    "lore_pathway": pathway_post,
    "lore_character": character_post,
    "trivia": trivia_post,
    "quiz": quiz_post,
}


def build_local_posts(
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    mix: dict[str, int],
) -> list[QueuePost]:
    posts: list[QueuePost] = []
    for kind, builder in BUILDERS.items():
        count = max(0, int(mix.get(kind, 0)))
        for _ in range(count):
            topic = bank.pick(kind, state, day)
            if not topic:
                break
            post = builder(cfg, topic, day, now)
            if post:
                posts.append(post)
    return posts


def build_local_fill(
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    wanted: int,
    existing: list[QueuePost],
) -> list[QueuePost]:
    """Fill leftover queue slots with local lore posts.

    External feeds and free LLM tiers are unreliable: on a quiet day they can
    return nothing. This keeps the channel full by rotating through the local
    lore bank without repeating a topic already queued today.
    """
    if wanted <= 0:
        return []
    seen = {post.source_id for post in existing}
    posts: list[QueuePost] = []
    while len(posts) < wanted:
        progressed = False
        for kind, builder in BUILDERS.items():
            if len(posts) >= wanted:
                break
            topic = bank.pick(kind, state, day)
            if not topic:
                continue
            post = builder(cfg, topic, day, now)
            if not post or post.source_id in seen:
                continue
            seen.add(post.source_id)
            posts.append(post)
            progressed = True
        if not progressed:
            break
    return posts
