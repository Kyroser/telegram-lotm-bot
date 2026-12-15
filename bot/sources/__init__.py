"""Source registry. Add a new source by implementing BaseSource and listing it here."""

from __future__ import annotations

from bot.config import Config
from bot.sources.base import BaseSource
from bot.sources.fandom import FandomSource
from bot.sources.news import NewsSource
from bot.sources.reddit import RedditSource
from bot.sources.twitter import TwitterSource
from bot.sources.youtube import YouTubeSource

SOURCE_CLASSES: tuple[type[BaseSource], ...] = (
    RedditSource,
    FandomSource,
    YouTubeSource,
    NewsSource,
    TwitterSource,
)


def build_sources(cfg: Config) -> list[BaseSource]:
    sources: list[BaseSource] = []
    for source_cls in SOURCE_CLASSES:
        source = source_cls(cfg)
        if source.enabled:
            sources.append(source)
    return sources


__all__ = [
    "BaseSource",
    "FandomSource",
    "NewsSource",
    "RedditSource",
    "TwitterSource",
    "YouTubeSource",
    "build_sources",
]
