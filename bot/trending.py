"""Trending detection combining Reddit velocity, news mentions, YouTube uploads and trends.

Produces explainable topic scores. A hot topic can be promoted to a breaking
post when its score crosses the configured threshold (still only published
inside active hours).
"""

from __future__ import annotations

import logging
import re
from typing import Any

from bot.config import Config
from bot.models import RawItem
from bot.state import StateStore
from bot.utils import hours_since, utcnow

log = logging.getLogger(__name__)


def _mentions(text: str, topic: str) -> bool:
    topic = topic.strip().lower()
    if not topic:
        return False
    return topic in (text or "").lower()


def detect_trending(
    cfg: Config,
    items: list[RawItem],
    trend_terms: list[str],
    now=None,
) -> list[dict[str, Any]]:
    if not cfg.get_bool("trending.enabled", True):
        return []
    now = now or utcnow()
    window = cfg.get_float("trending.velocity_window_hours", 12)
    min_mentions = max(1, cfg.get_int("trending.min_mentions", 3))
    configured = [str(k).strip() for k in cfg.get_list("sources.trends.keywords") if str(k).strip()]
    topics: list[str] = []
    for topic in list(trend_terms) + configured:
        if topic and topic not in topics:
            topics.append(topic)
    if not topics:
        # Fall back to the strongest looking repeated title words is risky;
        # keep trending detection quiet instead of inventing a topic.
        return []

    results: list[dict[str, Any]] = []
    for topic in topics:
        mentions = 0
        reddit_velocity = 0.0
        reddit_mentions = 0
        news_mentions = 0
        youtube_uploads = 0
        google_mentions = 0
        for item in items:
            text = f"{item.title} {item.summary}"
            if not _mentions(text, topic):
                continue
            mentions += 1
            age = max(0.5, hours_since(item.published_at, now))
            if item.source == "reddit":
                reddit_mentions += 1
                if age <= max(window, 24):
                    reddit_velocity += (item.comments / age) + (item.score / max(age * 20, 1))
            elif item.source == "youtube":
                if age <= max(window, 48):
                    youtube_uploads += 1
            elif item.source == "news":
                news_mentions += 1
                if str(item.extra.get("provider") or "") == "google" or "news.google." in item.url:
                    google_mentions += 1
        # Weighted, bounded score in roughly 0..15.
        score = (
            min(4.0, mentions * 0.6)
            + min(3.0, google_mentions * 0.8)
            + min(2.5, news_mentions * 0.5)
            + min(3.0, youtube_uploads * 1.0)
            + min(3.0, reddit_velocity)
        )
        if mentions < min_mentions and score < float(cfg.get_float("trending.breaking_min_score", 7.0)):
            continue
        results.append({
            "topic": topic,
            "score": round(score, 2),
            "mentions": mentions,
            "reddit_mentions": reddit_mentions,
            "reddit_velocity": round(reddit_velocity, 2),
            "news_mentions": news_mentions,
            "youtube_uploads": youtube_uploads,
        })
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:8]


def choose_breaking_item(cfg: Config, trending: list[dict[str, Any]], ranked: list[RawItem], now=None) -> tuple[dict[str, Any] | None, RawItem | None]:
    if not cfg.get_bool("trending.breaking_enabled", True):
        return None, None
    threshold = cfg.get_float("trending.breaking_min_score", 7.0)
    now = now or utcnow()
    for trend in trending:
        if float(trend.get("score", 0)) < threshold:
            continue
        topic = str(trend.get("topic") or "")
        if not topic:
            continue
        for item in ranked[:25]:
            if hours_since(item.published_at, now) > 96:
                continue
            if _mentions(f"{item.title} {item.summary}", topic):
                return trend, item
    return None, None
