"""Curated lore bank with cooldowns, so topics do not repeat too often."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path
from typing import Any

from bot.state import StateStore
from bot.utils import load_json, short_hash

log = logging.getLogger(__name__)

KIND_KEYS = {
    "lore_pathway": "pathways",
    "lore_character": "characters",
    "trivia": "trivia",
    "quiz": "quizzes",
}

COOLDOWN_DAYS = {
    "lore_pathway": 18,
    "lore_character": 25,
    "trivia": 30,
    "quiz": 40,
}


class LoreBank:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data

    @classmethod
    def load(cls, path: Path) -> "LoreBank":
        try:
            data = load_json(path, {}) or {}
            if not isinstance(data, dict):
                raise ValueError("lore.json must be an object")
            return cls(data)
        except (OSError, ValueError) as exc:
            log.error("Could not load lore bank %s: %s", path, exc)
            return cls({})

    def entries(self, kind: str) -> list[dict[str, Any]]:
        key = KIND_KEYS.get(kind)
        if not key:
            return []
        pool = self.data.get(key) or []
        return [entry for entry in pool if isinstance(entry, dict) and entry.get("id")]

    def pick(self, kind: str, state: StateStore, today: date) -> dict[str, Any] | None:
        key = KIND_KEYS.get(kind)
        if not key:
            return None
        pool = self.data.get(key) or []
        pool = [entry for entry in pool if isinstance(entry, dict) and entry.get("id")]
        if not pool:
            return None

        cooldown = COOLDOWN_DAYS.get(kind, 30)
        available = [
            entry for entry in pool
            if not state.topic_used_within(f"{kind}:{entry['id']}", cooldown, today)
        ]
        if not available:
            available = pool

        seed = int(short_hash(today.isoformat(), kind, length=8), 16)
        entry = available[seed % len(available)]
        state.mark_topic_used(f"{kind}:{entry['id']}", today)
        return entry
