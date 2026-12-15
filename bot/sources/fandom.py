"""Fandom / MediaWiki source (free, no key).

Two modes:
  * recent changes -> fresh lore updates
  * random pages   -> backfill "did you know" style wiki posts
The working wiki base URL is cached in state because several Fandom domains
exist for the same franchise.

Fandom wikis usually run without the TextExtracts extension, so `prop=extracts`
returns nothing. This module fetches raw wikitext instead and cleans it locally.
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

from bot.errors import SourceError
from bot.models import RawItem
from bot.sources.base import BaseSource
from bot.state import StateStore
from bot.utils import http_get, parse_iso, truncate, utcnow

log = logging.getLogger(__name__)

SKIP_TITLES = {
    "main page", "recent changes", "wiki", "lord of the mysteries wiki",
    "special:recentchanges", "special:random",
}
SKIP_PREFIXES = (
    "chapter ", "volume ", "category:", "file:", "template:", "user:",
    "talk:", "blog:", "special:", "mediawiki:", "help:",
)

REF_RE = re.compile(r"<ref[^>]*?/>|<ref[^>]*?>.*?</ref>", re.IGNORECASE | re.DOTALL)
COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
COMMENT_TEMPLATE_RE = re.compile(r"\{\{[^{}]*\}\}")
TABLE_RE = re.compile(r"\{\|.*?\|\}", re.DOTALL)
LINK_RE = re.compile(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]")
EXTERNAL_LINK_RE = re.compile(r"\[https?://\S+\s+([^\]]*)\]")
HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
TAG_RE = re.compile(r"<[^>]+>")
INFOBOX_IMAGE_RE = re.compile(r"\|\s*image(?:1|2)?\s*=\s*([^\n|]+)", re.IGNORECASE)


def wikitext_to_text(raw: str) -> str:
    """Turn MediaWiki markup into readable plain text (best effort)."""
    text = str(raw or "")
    text = COMMENT_RE.sub(" ", text)
    text = REF_RE.sub(" ", text)
    # Templates may nest, so strip repeatedly until the text stabilises.
    for _ in range(4):
        cleaned = COMMENT_TEMPLATE_RE.sub(" ", text)
        if cleaned == text:
            break
        text = cleaned
    text = TABLE_RE.sub(" ", text)
    text = LINK_RE.sub(r"\1", text)
    text = EXTERNAL_LINK_RE.sub(r"\1", text)
    text = re.sub(r"'{2,}", "", text)
    text = HEADING_RE.sub(r"\1", text)
    text = TAG_RE.sub(" ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&").replace("__TOC__", " ")
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def page_content(page: dict[str, Any]) -> str:
    """Read the main-slot wikitext from a MediaWiki page object."""
    revisions = page.get("revisions") or []
    if isinstance(revisions, dict):
        revisions = [revisions]
    for revision in revisions:
        slots = revision.get("slots") or {}
        main = slots.get("main") or {}
        if main.get("content"):
            return str(main["content"])
        if revision.get("content"):
            return str(revision["content"])
    return ""


class FandomSource(BaseSource):
    name = "fandom"

    def fetch(self, state: StateStore) -> list[RawItem]:
        base = self._ensure_base(state)
        limit = max(1, self.cfg.get_int("sources.fandom.limit", 5))
        items: list[RawItem] = []

        if self.cfg.get_bool("sources.fandom.recent_changes", True):
            try:
                items.extend(self._recent(base, limit))
            except Exception as exc:
                log.warning("[fandom] recent changes failed: %s", exc)

        if self.cfg.get_bool("sources.fandom.random_pages", True) and len(items) < limit:
            try:
                items.extend(self._random(base, limit - len(items)))
            except Exception as exc:
                log.warning("[fandom] random pages failed: %s", exc)

        return self._dedupe(items)

    # ------------------------------------------------------------------
    def _ensure_base(self, state: StateStore) -> str:
        candidates: list[str] = []
        for value in [state.get_fandom_base(), self.cfg.get("sources.fandom.base_url")] + self.cfg.get_list(
            "sources.fandom.fallback_base_urls"
        ):
            text = str(value or "").strip().rstrip("/")
            if text and text not in candidates:
                candidates.append(text)

        for base in candidates:
            try:
                payload = self._api(base, {"action": "query", "meta": "siteinfo"}, timeout=12)
                if payload.get("query"):
                    state.set_fandom_base(base)
                    return base
            except Exception as exc:
                log.debug("[fandom] base %s unavailable: %s", base, exc)
        raise SourceError("No reachable Lord of the Mysteries Fandom wiki")

    def _api(self, base: str, params: dict[str, Any], timeout: float = 20) -> dict[str, Any]:
        query = dict(params)
        query.update({"format": "json", "formatversion": 2})
        response = http_get(
            f"{base}/api.php",
            params=query,
            timeout=timeout,
            headers={"Accept": "application/json"},
        )
        payload = response.json()
        if not isinstance(payload, dict):
            raise SourceError("Unexpected MediaWiki response")
        if payload.get("error"):
            raise SourceError(str(payload["error"].get("info") or payload["error"]))
        return payload

    # ------------------------------------------------------------------
    def _recent(self, base: str, limit: int) -> list[RawItem]:
        payload = self._api(
            base,
            {
                "action": "query",
                "list": "recentchanges",
                "rcprop": "title|timestamp|ids|sizes|comment",
                "rclimit": 50,
                "rcnamespace": 0,
                "rctype": "edit|new",
                "rcdir": "older",
            },
        )
        changes = payload.get("query", {}).get("recentchanges", []) or []
        max_age = self._max_age_hours(168)
        now = utcnow()
        titles: list[str] = []
        meta: dict[str, dict[str, Any]] = {}
        for change in changes:
            title = str(change.get("title") or "")
            if not self._acceptable(title):
                continue
            published = parse_iso(change.get("timestamp"))
            if published and (now - published).total_seconds() / 3600 > max_age:
                # recentchanges is newest-first, so everything after is older.
                break
            if title in meta:
                continue
            meta[title] = change
            titles.append(title)
            if len(titles) >= limit * 2:
                break

        if not titles:
            return []

        pages = self._contents(base, titles[: max(limit * 2, 4)])
        items: list[RawItem] = []
        for title, page in pages.items():
            raw = page_content(page)
            text = wikitext_to_text(raw)
            if len(text) < 200:
                continue
            change = meta.get(title) or meta.get(title.replace("_", " ")) or {}
            try:
                diff = abs(int(change.get("newlen", 0) or 0) - int(change.get("oldlen", 0) or 0))
            except (TypeError, ValueError):
                diff = 0
            items.append(
                RawItem(
                    source=self.name,
                    source_id=f"fandom:{title}",
                    title=title,
                    url=self._page_url(base, page, title),
                    published_at=parse_iso(change.get("timestamp")) or utcnow(),
                    summary=truncate(text, 1000),
                    author="Lord of the Mysteries Wiki",
                    score=float(min(120, diff)),
                    comments=0,
                    image_url=self._page_image(base, page, raw),
                    kind_hint="wiki",
                    spoiler_hint="anime",
                    extra={"diff": diff, "change_comment": change.get("comment", "")},
                )
            )
            if len(items) >= limit:
                break
        return items

    def _random(self, base: str, limit: int) -> list[RawItem]:
        payload = self._api(
            base,
            {
                "action": "query",
                "generator": "random",
                "grnnamespace": 0,
                "grnlimit": max(4, limit * 4),
                "prop": "revisions|info|pageimages",
                "rvprop": "content",
                "rvslots": "main",
                "inprop": "url",
                "piprop": "original|thumbnail",
                "pithumbsize": 900,
            },
        )
        pages = payload.get("query", {}).get("pages", []) or []
        if isinstance(pages, dict):
            pages = list(pages.values())
        items: list[RawItem] = []
        for page in pages:
            title = str(page.get("title") or "")
            raw = page_content(page)
            text = wikitext_to_text(raw)
            if not self._acceptable(title) or len(text) < 300:
                continue
            items.append(
                RawItem(
                    source=self.name,
                    source_id=f"fandom:{title}",
                    title=title,
                    url=self._page_url(base, page, title),
                    published_at=utcnow(),
                    summary=truncate(text, 1000),
                    author="Lord of the Mysteries Wiki",
                    score=20.0,
                    comments=0,
                    image_url=self._page_image(base, page, raw),
                    kind_hint="wiki",
                    spoiler_hint="anime",
                    extra={"random": True},
                )
            )
            if len(items) >= limit:
                break
        return items

    # ------------------------------------------------------------------
    def _contents(self, base: str, titles: list[str]) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for start in range(0, len(titles), 5):
            batch = titles[start : start + 5]
            payload = self._api(
                base,
                {
                    "action": "query",
                    "prop": "revisions|info|pageimages",
                    "rvprop": "content",
                    "rvslots": "main",
                    "inprop": "url",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 900,
                    "redirects": 1,
                    "titles": "|".join(batch),
                },
            )
            pages = payload.get("query", {}).get("pages", []) or []
            if isinstance(pages, dict):
                pages = list(pages.values())
            for page in pages:
                title = str(page.get("title") or "")
                if title:
                    result[title] = page
        return result

    @classmethod
    def _page_image(cls, base: str, page: dict[str, Any], raw_wikitext: str) -> str | None:
        """Best-effort infobox/page image from pageimages or wikitext."""
        for key in ("original", "thumbnail"):
            node = page.get(key)
            if isinstance(node, dict) and node.get("source"):
                return str(node["source"])
        match = INFOBOX_IMAGE_RE.search(raw_wikitext or "")
        if not match:
            return None
        value = match.group(1).strip()
        value = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", value)
        value = value.replace("{{", "").replace("}}", "").strip()
        if not value:
            return None
        if value.startswith("//"):
            return "https:" + value
        if value.startswith("http://") or value.startswith("https://"):
            return value
        filename = value.removeprefix("File:").removeprefix("Image:").replace(" ", "_").strip()
        if not filename:
            return None
        return f"{base}/wiki/Special:FilePath/{quote(filename)}?width=900"

    @staticmethod
    def _page_url(base: str, page: dict[str, Any], title: str) -> str:
        url = page.get("fullurl")
        if url:
            return str(url)
        safe_chars = "()_-,.'"
        slug = quote(title.replace(" ", "_"), safe=safe_chars)
        return f"{base}/wiki/{slug}"

    @staticmethod
    def _acceptable(title: str) -> bool:
        lower = title.strip().lower()
        if not lower or lower in SKIP_TITLES:
            return False
        if any(lower.startswith(prefix) for prefix in SKIP_PREFIXES):
            return False
        if ":" in title:
            return False
        return True

    @staticmethod
    def _dedupe(items: list[RawItem]) -> list[RawItem]:
        seen: set[str] = set()
        result = []
        for item in items:
            if item.source_id in seen:
                continue
            seen.add(item.source_id)
            result.append(item)
        return result
