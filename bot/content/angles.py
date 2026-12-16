"""Persian angle bank: one concrete angle per queued post, no 30-day repeats."""

from __future__ import annotations

import logging
import random
from datetime import date
from pathlib import Path
from typing import Any, Iterable

from bot.state import StateStore
from bot.utils import load_json, short_hash, to_iso, utcnow

log = logging.getLogger(__name__)

EXTRA_KIND_GROUPS = {
    "fan_art_spotlight": "fan_art",
    "if_liked": "lore_pathway",
    "top5": "lore_character",
    "this_day": "trivia",
    "mini_theory": "discussion",
    "versus": "lore_character",
    "sequence_ladder": "lore_pathway",
}

FALLBACK_GROUP = "extra"


class AngleBank:
    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data if isinstance(data, dict) else {}
        groups = self.data.get("groups")
        self.groups: dict[str, list[dict[str, str]]] = {}
        if isinstance(groups, dict):
            for name, entries in groups.items():
                clean: list[dict[str, str]] = []
                if isinstance(entries, list):
                    for index, entry in enumerate(entries):
                        if isinstance(entry, str):
                            clean.append({"id": f"{name}-legacy-{index + 1}", "text": entry})
                        elif isinstance(entry, dict) and entry.get("text"):
                            angle_id = str(entry.get("id") or f"{name}-{index + 1}")
                            clean.append({"id": angle_id, "text": str(entry.get("text") or "")})
                if clean:
                    self.groups[str(name)] = clean

    @classmethod
    def load(cls, path: Path) -> "AngleBank":
        try:
            data = load_json(path, {}) or {}
        except (OSError, ValueError) as exc:
            log.error("Could not load angle bank %s: %s", path, exc)
            data = {}
        bank = cls(data)
        total = sum(len(items) for items in bank.groups.values())
        if total < 20:
            log.warning("Angle bank at %s has only %d angles; variety will be limited", path, total)
        return bank

    def group_for(self, kind: str) -> str:
        kind = str(kind or "")
        if kind in self.groups:
            return kind
        mapped = EXTRA_KIND_GROUPS.get(kind, "")
        if mapped in self.groups:
            return mapped
        return FALLBACK_GROUP if FALLBACK_GROUP in self.groups else next(iter(self.groups), "")

    def entries(self, kind: str) -> list[dict[str, str]]:
        group = self.group_for(kind)
        return list(self.groups.get(group, []))

    def all_entries(self) -> list[dict[str, str]]:
        return [entry for entries in self.groups.values() for entry in entries]

    def pick(
        self,
        kind: str,
        state: StateStore,
        day: date,
        rng: random.Random | None = None,
        *,
        exclude_ids: Iterable[str] = (),
        cooldown_days: int = 30,
        avoid_placeholder: bool = False,
    ) -> dict[str, str] | None:
        entries = self.entries(kind)
        if not entries:
            return None
        rng = rng or random.Random(short_hash(day.isoformat(), kind, length=16))
        excluded = {str(item) for item in exclude_ids if item}
        if avoid_placeholder:
            without_placeholder = [
                entry for entry in entries if "{entity}" not in entry.get("text", "")
            ]
            if without_placeholder:
                entries = without_placeholder
        available = [
            entry for entry in entries
            if entry["id"] not in excluded
            and not state.angle_used_within(entry["id"], cooldown_days, day)
        ]
        if not available:
            # Extremely small banks can run dry; prefer an unused id over
            # silently repeating an exact angle on the same day.
            available = [entry for entry in entries if entry["id"] not in excluded] or entries
        chosen = rng.choice(available)
        return {"id": chosen["id"], "text": chosen["text"], "group": self.group_for(kind)}

    @staticmethod
    def render_text(angle: dict[str, Any], entity: str) -> str:
        text = str(angle.get("text") or "").strip()
        return text.replace("{entity}", entity.strip() or "این موضوع")

    @staticmethod
    def mark_used(state: StateStore, angle: dict[str, Any] | None, day: date) -> None:
        if angle and angle.get("id"):
            state.mark_angle_used(str(angle["id"]), day)


def save_proposed_angles(
    state: StateStore,
    proposals: Any,
    *,
    limit: int = 40,
) -> list[dict[str, str]]:
    """Save LLM-proposed angles for human review (never auto-used)."""
    if not isinstance(proposals, list):
        return []
    existing = state.data.get("proposed_angles")
    if not isinstance(existing, list):
        existing = []
    known = {str(item.get("text") or "").strip() for item in existing if isinstance(item, dict)}
    added: list[dict[str, str]] = []
    for item in proposals:
        if isinstance(item, str):
            angle_type, text = "extra", item
        elif isinstance(item, dict):
            angle_type = str(item.get("type") or item.get("kind") or "extra")
            text = str(item.get("text") or item.get("angle") or "")
        else:
            continue
        text = " ".join(text.split()).strip()
        if not text or len(text) < 8 or text in known:
            continue
        record = {
            "type": angle_type,
            "text": text[:240],
            "proposed_at": to_iso(utcnow()),
        }
        existing.append(record)
        known.add(text)
        added.append(record)
        if len(existing) >= limit:
            break
    state.data["proposed_angles"] = existing[-limit:]
    return added
