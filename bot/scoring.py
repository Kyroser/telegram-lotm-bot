"""Trend scoring: keyword relevance + engagement + recency + velocity.

The output is a 0..100 score. It is intentionally simple and explainable so
the channel owner can tune weights in one place.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime

from bot.config import Config
from bot.models import RawItem
from bot.utils import canonical_url, ensure_aware, hours_since, utcnow

log = logging.getLogger(__name__)

# How quickly an item loses half of its recency value.
HALF_LIFE_HOURS = {
    "news": 18.0,
    "reddit": 12.0,
    "youtube": 36.0,
    "fandom": 96.0,
    "twitter": 10.0,
    "trends": 12.0,
}

# Subreddits / wiki pages are already on-topic; give them a relevance floor.
SOURCE_BASELINE = {
    "reddit": 0.45,
    "fandom": 0.90,
    "news": 0.70,
    "youtube": 0.55,
    "twitter": 0.50,
    "trends": 0.80,
}

SOURCE_WEIGHT_DEFAULT = {
    "reddit": 1.0,
    "fandom": 0.65,
    "news": 1.15,
    "youtube": 0.8,
    "twitter": 0.5,
    "trends": 0.7,
}


def _compile(phrases: list[str]) -> list[re.Pattern[str]]:
    patterns = []
    for phrase in phrases:
        phrase = str(phrase).strip()
        if not phrase:
            continue
        patterns.append(
            re.compile(r"(?<![a-z0-9])" + re.escape(phrase.lower()) + r"(?![a-z0-9])", re.IGNORECASE)
        )
    return patterns


class Scorer:
    def __init__(self, cfg: Config, trend_terms: list[str] | None = None) -> None:
        self.cfg = cfg
        self.strong = _compile(cfg.get_list("keywords.strong"))
        self.weak = _compile(cfg.get_list("keywords.weak"))
        self.negative = _compile(cfg.get_list("keywords.negative"))
        self.trend_terms = [t.lower().strip() for t in (trend_terms or []) if t.strip()]
        self.trend_boost = max(0.0, cfg.get_float("sources.trends.boost", 8.0)) / 100.0

    @staticmethod
    def _count(patterns: list[re.Pattern[str]], text: str) -> int:
        return sum(1 for pattern in patterns if pattern.search(text))

    def relevance(self, item: RawItem) -> float:
        title = item.title or ""
        summary = item.summary or ""
        strong_title = self._count(self.strong, title)
        strong_summary = self._count(self.strong, summary)
        weak_title = self._count(self.weak, title)
        weak_summary = self._count(self.weak, summary)

        raw = (
            0.55 * min(1.0, strong_title / 1.5)
            + 0.20 * min(1.0, strong_summary / 2.0)
            + 0.15 * min(1.0, weak_title / 2.0)
            + 0.10 * min(1.0, weak_summary / 3.0)
        )
        baseline = SOURCE_BASELINE.get(item.source, 0.3)
        value = max(raw, baseline)

        if self._count(self.negative, title):
            value *= 0.1
        return round(min(1.0, value), 4)

    @staticmethod
    def engagement(item: RawItem) -> float:
        if item.source == "reddit":
            score_part = math.log1p(max(0.0, item.score)) / math.log1p(600)
            comment_part = math.log1p(max(0, item.comments)) / math.log1p(120)
            return min(1.0, (score_part + comment_part) / 2)
        if item.source == "youtube":
            return min(1.0, math.log1p(max(0.0, item.score)) / math.log1p(50_000))
        if item.source == "twitter":
            return min(1.0, math.log1p(max(0.0, item.score)) / math.log1p(2_000))
        return 0.45

    def velocity(self, item: RawItem, now: datetime) -> float:
        age = max(0.5, hours_since(item.published_at, now))
        if item.source == "reddit":
            per_hour = item.comments / age
            return min(1.0, per_hour / 8.0)
        if item.source == "youtube":
            per_hour = item.score / age
            return min(1.0, per_hour / 2_000.0)
        return 0.0

    def recency(self, item: RawItem, now: datetime) -> float:
        age = hours_since(item.published_at, now)
        half_life = HALF_LIFE_HOURS.get(item.source, 24.0)
        return 0.5 ** (age / half_life)

    def score(self, item: RawItem, now: datetime | None = None) -> float:
        now = ensure_aware(now or utcnow())
        relevance = self.relevance(item)
        item.relevance = relevance
        if relevance < 0.18:
            item.final_score = 0.0
            return 0.0

        engagement = self.engagement(item)
        recency = self.recency(item, now)
        velocity = self.velocity(item, now)

        base = 0.38 * relevance + 0.27 * engagement + 0.25 * recency + 0.10 * velocity
        weight = self.cfg.get_float(f"sources.{item.source}.weight", SOURCE_WEIGHT_DEFAULT.get(item.source, 1.0))

        text = f"{item.title} {item.summary}".lower()
        if self.trend_terms and any(term in text for term in self.trend_terms):
            base *= 1.0 + self.trend_boost

        item.final_score = round(100.0 * base * max(0.0, weight), 2)
        return item.final_score

    def rank(self, items: list[RawItem], now: datetime | None = None) -> list[RawItem]:
        now = ensure_aware(now or utcnow())
        for item in items:
            self.score(item, now)
        return sorted((i for i in items if i.final_score > 0), key=lambda i: i.final_score, reverse=True)


DEFAULT_CLICKBAIT = (
    "you won't believe", "you wont believe", "shocking", "click here", "must see",
    "insane", "unbelievable", "this one trick", "top 10 secrets", "باورت نمی‌شه",
    "باورت نمی‌شود", "شوکه", "حتماً ببین", "حتما ببین", "کلیک کنید", "فوری!",
)

_SEMANTIC_STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "was", "were", "be", "at", "by", "from", "as", "this", "that", "new",
    "video", "official", "watch", "news", "lord", "mysteries", "mystery", "lotm",
}


def semantic_tokens(text: str) -> set[str]:
    import re
    cleaned = re.sub(r"[^\w\s\u0600-\u06FF]+", " ", (text or "").lower())
    tokens = {t for t in cleaned.split() if len(t) >= 3 and t not in _SEMANTIC_STOP}
    return tokens


def _semantic_duplicate(a: str, b: str, threshold: float = 0.72) -> bool:
    ta, tb = semantic_tokens(a), semantic_tokens(b)
    if len(ta) < 3 or len(tb) < 3:
        return False
    overlap = len(ta & tb) / max(1, len(ta | tb))
    return overlap >= threshold


def dedupe_items(items: list[RawItem], threshold: float = 0.86) -> list[RawItem]:
    """Drop near-duplicate titles, semantic keyword overlaps and identical URLs."""
    from bot.utils import title_similarity

    ordered = sorted(items, key=lambda i: i.final_score, reverse=True)
    kept: list[RawItem] = []
    kept_urls: set[str] = set()
    for item in ordered:
        url_key = canonical_url(item.url)
        if url_key and url_key in kept_urls:
            continue
        duplicate = False
        for other in kept:
            if title_similarity(item.title, other.title) >= threshold:
                duplicate = True
                break
            if _semantic_duplicate(
                f"{item.title} {item.summary[:240]}",
                f"{other.title} {other.summary[:240]}",
            ):
                duplicate = True
                break
        if duplicate:
            continue
        kept.append(item)
        if url_key:
            kept_urls.add(url_key)
    return kept


def _compile_phrases(phrases: list[str]) -> list[str]:
    return [str(p).strip().lower() for p in phrases if str(p).strip()]


def filter_candidates(cfg: Config, items: list[RawItem], now: datetime | None = None) -> list[RawItem]:
    """Quality / link-safety / relevance filter applied after scoring.

    Drops clickbait, explicit negative keywords, non-LOTM lookalikes from
    generic feeds, low-score known Reddit posts and non-http URLs. Trusted
    franchise sources (subreddits, Fandom wiki) are kept without a keyword hit.
    """
    now = ensure_aware(now or utcnow())
    negative = _compile_phrases(cfg.get_list("keywords.negative"))
    strong = _compile_phrases(cfg.get_list("keywords.strong"))
    weak = _compile_phrases(cfg.get_list("keywords.weak"))
    clickbait = _compile_phrases(cfg.get_list("keywords.clickbait"))
    if not clickbait:
        clickbait = list(DEFAULT_CLICKBAIT)
    min_reddit = cfg.get_float("sources.reddit.min_score", 3)
    trusted = {"reddit", "fandom", "local"}

    kept: list[RawItem] = []
    for item in items:
        url = (item.url or "").lower()
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        title_lower = (item.title or "").lower()
        if any(word in title_lower for word in clickbait):
            log.info("[filter] clickbait dropped: %s", item.title[:80])
            continue
        if any(word in title_lower for word in negative):
            log.info("[filter] negative keyword dropped: %s", item.title[:80])
            continue
        haystack = f"{item.title} {item.summary}".lower()
        if item.source not in trusted:
            if not any(word in haystack for word in strong + weak):
                log.info("[filter] non-LOTM lookalike dropped: %s", item.title[:80])
                continue
        if item.source == "reddit" and item.extra.get("score_known") and item.score < min_reddit:
            log.info("[filter] low-score Reddit dropped: %s (score=%.1f)", item.title[:60], item.score)
            continue
        if item.final_score <= 0:
            continue
        kept.append(item)
    return kept
