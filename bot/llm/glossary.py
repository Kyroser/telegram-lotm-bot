"""Glossary loader: keeps Persian transliterations consistent across posts."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from bot.utils import load_json

log = logging.getLogger(__name__)


class Glossary:
    def __init__(self, terms: list[dict[str, Any]]) -> None:
        self.terms = [t for t in terms if isinstance(t, dict) and t.get("en") and t.get("fa")]

    @classmethod
    def load(cls, path: Path) -> "Glossary":
        try:
            data = load_json(path, {}) or {}
            terms = data.get("terms", []) if isinstance(data, dict) else []
            return cls(terms)
        except (OSError, ValueError) as exc:
            log.warning("Could not load glossary %s: %s", path, exc)
            return cls([])

    def select(self, text: str, limit: int = 26) -> list[dict[str, Any]]:
        haystack = (text or "").lower()
        chosen: list[dict[str, Any]] = []
        seen: set[str] = set()

        for term in self.terms:
            if term.get("always") and term["en"] not in seen:
                seen.add(term["en"])
                chosen.append(term)

        for term in self.terms:
            if len(chosen) >= limit:
                break
            if term["en"] in seen:
                continue
            names = [str(term.get("en", ""))] + [str(a) for a in term.get("aliases", [])]
            for name in names:
                if not name:
                    continue
                pattern = r"(?<![a-z0-9])" + re.escape(name.lower()) + r"(?![a-z0-9])"
                if re.search(pattern, haystack):
                    seen.add(term["en"])
                    chosen.append(term)
                    break
        return chosen[:limit]

    def known_tokens(self) -> set[str]:
        known: set[str] = set()
        for term in self.terms:
            names = [str(term.get("en", ""))] + [str(a) for a in term.get("aliases", [])]
            for name in names:
                for token in re.findall(r"[A-Za-z]{3,}", name):
                    known.add(token.lower())
        return known

    def find_unknown_names(self, text: str) -> list[str]:
        """Flag Latin capitalized names that look like proper nouns but are not in the glossary.

        This is a lightweight heuristic for the QC prompt, not a hard reject:
        common title words and acronyms are ignored.
        """
        allow = self.known_tokens() | {
            "the", "lord", "mysteries", "circle", "inevitability", "tarot", "club",
            "pathway", "sequence", "beyonder", "potion", "fool", "reddit", "youtube",
            "news", "google", "wiki", "fandom", "telegram", "lotm", "coi", "ai",
            "ok", "vs", "and", "of", "in", "on", "to", "a", "an", "for", "from",
        }
        found: list[str] = []
        # Strip URLs, hashtags and HTML-ish markup before looking for names.
        cleaned = re.sub(r"https?://\S+|#\S+|<[^>]+>", " ", text or "")
        for match in re.finditer(r"\b([A-Z][A-Za-z]{2,})\b", cleaned):
            word = match.group(1)
            if word.lower() in allow:
                continue
            if word not in found:
                found.append(word)
        return found[:20]

    @staticmethod
    def as_prompt_lines(terms: list[dict[str, Any]]) -> str:
        lines = []
        for term in terms:
            note = f" ({term['note']})" if term.get("note") else ""
            lines.append(f"- {term['en']} => {term['fa']}{note}")
        return "\n".join(lines) if lines else "- (no specific names)"
