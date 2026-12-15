"""Google Trends signals (free, best effort).

Two independent mechanisms:
  * Google Trends daily RSS  -> no dependencies, very cheap
  * pytrends                 -> optional, gives 7-day momentum per keyword

Failure here must never affect the rest of the pipeline, so everything is
wrapped and returns an empty signal set.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from urllib.parse import quote

from bot.config import Config
from bot.models import RawItem
from bot.state import StateStore
from bot.utils import clean_summary, fetch_feed, feed_time, short_hash, utcnow

log = logging.getLogger(__name__)

TRENDS_RSS = "https://trends.google.com/trending/rss?geo={geo}"


@dataclass
class TrendSignals:
    terms: list[str] = field(default_factory=list)
    items: list[RawItem] = field(default_factory=list)


def collect_trends(cfg: Config, state: StateStore) -> TrendSignals:
    if not cfg.get_bool("sources.trends.enabled", False):
        return TrendSignals()

    keywords = [str(k).strip() for k in cfg.get_list("sources.trends.keywords") if str(k).strip()]
    terms: set[str] = set()
    items: list[RawItem] = []

    if cfg.get_bool("sources.trends.rss", True):
        try:
            rss_terms, rss_items = _rss_signals(cfg, keywords)
            terms.update(rss_terms)
            items.extend(rss_items)
        except Exception as exc:
            log.warning("[trends] RSS failed: %s", exc)

    if cfg.get_bool("sources.trends.pytrends", False):
        try:
            terms.update(_pytrends_momentum(cfg, keywords))
        except Exception as exc:
            log.warning("[trends] pytrends failed: %s", exc)

    clean_terms = sorted({t for t in terms if t})
    if clean_terms:
        state.set_trend(clean_terms)
        log.info("[trends] rising terms: %s", ", ".join(clean_terms))
    return TrendSignals(terms=clean_terms, items=items)


def _rss_signals(cfg: Config, keywords: list[str]) -> tuple[set[str], list[RawItem]]:
    geo = str(cfg.get("sources.trends.geo", "US") or "US")
    feed = fetch_feed(TRENDS_RSS.format(geo=quote(geo)), timeout=20)
    terms: set[str] = set()
    items: list[RawItem] = []
    now = datetime.now(timezone.utc)

    for entry in feed.entries:
        title = str(entry.get("title") or "").strip()
        if not title:
            continue
        lower = title.lower()
        matched = [k for k in keywords if k.lower() in lower]
        if not matched:
            continue
        terms.update(matched)
        traffic = str(entry.get("ht_approx_traffic") or entry.get("approx_traffic") or "")
        link = str(entry.get("link") or f"https://trends.google.com/trends/explore?q={quote(title)}")
        summary_parts = []
        if traffic:
            summary_parts.append(f"حجم جست‌وجوی تقریبی: {traffic}")
        news_items = entry.get("ht_news_item") or []
        if isinstance(news_items, list):
            for news in news_items[:2]:
                if isinstance(news, dict) and news.get("ht_news_item_title"):
                    summary_parts.append(str(news["ht_news_item_title"]))
        items.append(
            RawItem(
                source="trends",
                source_id=f"trend:{short_hash(title)}",
                title=f"ترند گوگل: {title}",
                url=link,
                published_at=feed_time(entry) or now,
                summary=clean_summary(" — ".join(summary_parts), 500),
                author="Google Trends",
                score=50.0,
                comments=0,
                kind_hint="news",
                extra={"publisher": "Google Trends", "query": title},
            )
        )
    return terms, items


def _pytrends_momentum(cfg: Config, keywords: list[str]) -> set[str]:
    try:
        from pytrends.request import TrendReq  # optional dependency
    except ImportError:
        log.info("[trends] pytrends is not installed; skipping momentum check")
        return set()

    if not keywords:
        return set()
    geo = str(cfg.get("sources.trends.geo", "US") or "US")
    pytrends = TrendReq(hl="en-US", tz=0, timeout=(10, 25))
    pytrends.build_payload(kw_list=keywords[:5], timeframe="now 7-d", geo=geo)
    frame = pytrends.interest_over_time()
    if frame is None or frame.empty:
        return set()

    frame = frame.drop(columns=["isPartial"], errors="ignore")
    if len(frame) < 4:
        return set()

    recent = frame.tail(2).mean()
    baseline = frame.head(max(1, len(frame) - 2)).mean()
    rising: set[str] = set()
    for keyword in frame.columns:
        try:
            base_value = float(baseline.get(keyword, 0) or 0)
            recent_value = float(recent.get(keyword, 0) or 0)
        except (TypeError, ValueError):
            continue
        if recent_value >= 5 and base_value > 0 and (recent_value / base_value) >= 1.3:
            rising.add(str(keyword))
    return rising
