"""Small post-processing checks: facts blacklist + glossary name matching.

These never rewrite content by themselves; they flag suspicious strings so the
optional QC LLM pass (or the logs) can catch repeated factual and naming errors.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from bot.utils import load_json

log = logging.getLogger(__name__)


class FactsBlacklist:
    def __init__(self, entries: list[dict[str, Any]]) -> None:
        self.entries = [e for e in entries if isinstance(e, dict)]
        self._compiled: list[tuple[str, re.Pattern[str]]] = []
        for entry in self.entries:
            pattern = entry.get("pattern")
            if not pattern:
                continue
            try:
                self._compiled.append((str(entry.get("id") or "fact"), re.compile(str(pattern), re.IGNORECASE)))
            except re.error as exc:
                log.warning("Invalid facts_blacklist pattern %r: %s", pattern, exc)

    @classmethod
    def load(cls, path: Path) -> "FactsBlacklist":
        try:
            data = load_json(path, {}) or {}
            entries = data.get("facts", []) if isinstance(data, dict) else []
            return cls(entries if isinstance(entries, list) else [])
        except (OSError, ValueError) as exc:
            log.warning("Could not load facts blacklist %s: %s", path, exc)
            return cls([])

    def as_prompt_lines(self) -> str:
        lines = []
        for entry in self.entries[:20]:
            wrong = str(entry.get("wrong") or "").strip()
            correct = str(entry.get("correct") or "").strip()
            if wrong or correct:
                lines.append(f"- AVOID: {wrong} | CORRECT/SAFE: {correct}")
        return "\n".join(lines) if lines else "- (none)"

    def find_violations(self, text: str) -> list[str]:
        haystack = text or ""
        found: list[str] = []
        for entry_id, pattern in self._compiled:
            if pattern.search(haystack):
                found.append(f"blacklist:{entry_id}")
        return found
