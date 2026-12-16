"""Editorial planning and feedback-aware mix adjustment.

The plan is created at the start of the daily collect run. It considers the
admin's /note messages, yesterday's report, trending topics, recent topics
(last N days) and optional reaction/poll feedback. The LLM plan is preferred
when quota allows; a deterministic fallback always exists.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

from bot.config import Config
from bot.content.planner import LOCAL_KINDS, LLM_KINDS, scale_mix
from bot.models import RawItem
from bot.state import QueueStore, StateStore
from bot.utils import load_json, parse_iso, truncate, utcnow

log = logging.getLogger(__name__)

VALID_KINDS = list(LLM_KINDS) + list(LOCAL_KINDS)


def _recent_topics(cfg: Config, state: StateStore, today: date, history_days: int) -> list[str]:
    cutoff = today - timedelta(days=max(1, history_days))
    topics: list[str] = []
    used = state.data.get("used_topics") or {}
    if isinstance(used, dict):
        for key, raw_day in used.items():
            try:
                used_day = date.fromisoformat(str(raw_day))
            except (TypeError, ValueError):
                continue
            if used_day >= cutoff:
                topics.append(str(key))
    return topics[-100:]


def _yesterday_report_summary(cfg: Config, state: StateStore) -> str:
    summary = str(state.data.get("last_report_summary") or "").strip()
    if summary:
        return summary[:1800]
    try:
        reports_dir = cfg.path("reports")
        if reports_dir.is_dir():
            files = sorted(reports_dir.glob("*.md"))
            if files:
                return files[-1].read_text(encoding="utf-8")[:1800]
    except Exception:
        pass
    return ""


def _feedback_summary(state: StateStore) -> str:
    weights = state.feedback_weights()
    if not weights:
        return ""
    lines = []
    for kind, stats in sorted(weights.items(), key=lambda kv: kv[1].get("avg", 0), reverse=True):
        lines.append(f"- {kind}: avg engagement={stats.get('avg', 0):.1f} (n={int(stats.get('n', 0))})")
    return "\n".join(lines)


KIND_NOTE_ALIASES: dict[str, tuple[str, ...]] = {
    "wiki": ("wiki", "ویکی", "دانش‌نامه", "دانشنامه"),
    "news": ("news", "خبر"),
    "discussion": ("discussion", "بحث", "نظریه"),
    "mini_discussion": ("mini_discussion", "mini discussion", "بحث کوچک", "نظرسنجی بحث"),
    "meme_art": ("meme_art", "meme", "میم"),
    "fan_art_spotlight": ("fan_art_spotlight", "fan art", "فن‌آرت", "فن آرت"),
    "video": ("video", "ویدیو"),
    "lore_pathway": ("lore_pathway", "pathway", "مسیر روز"),
    "lore_character": ("lore_character", "character", "شخصیت روز"),
    "trivia": ("trivia", "دانستنی"),
    "quiz": ("quiz", "کوییز", "کویز"),
    "poll": ("poll", "نظرسنجی", "نظرسنجی هفته"),
    "if_liked": ("if_liked", "اگر دوست داشتی"),
    "top5": ("top5", "پنج‌تای برتر", "پنج تا"),
    "this_day": ("this_day", "این روز"),
    "mini_theory": ("mini_theory", "نظریه‌ی کوچک", "نظریه کوچک"),
    "versus": ("versus", "روبه‌رو", "رو به رو"),
    "sequence_ladder": ("sequence_ladder", "نردبان سکانس"),
}

_LESS_RE = re.compile(
    r"(?:\b(?:less|fewer|no|without|reduce|avoid|remove|skip|stop|don'?t|do not)\b"
    r"|کمتر|کم‌تر|کاهش|حذف|بدون|ننویس|نزن|کم\s*کن|بیشتر\s*نه|بس(?:ته)?\s*بسه)",
    re.IGNORECASE,
)
_MORE_RE = re.compile(
    r"(?:\b(?:more|increase|boost|add)\b|بیشتر|بیش‌تر|زیاد|افزایش|اضافه)",
    re.IGNORECASE,
)
_AVOID_RE = re.compile(
    r"(?:\bavoid\s*[:\-]?\s*([^\n,،]+)|پرهیز\s+از\s+([^\n,،]+)"
    r"|درباره(?:[\u200c\s]*ی)?[\u200c\s]*(.+?)\s*ننویس)",
    re.IGNORECASE,
)
_FILL_ORDER = (
    "discussion", "mini_discussion", "meme_art", "trivia", "news",
    "lore_pathway", "lore_character", "quiz", "if_liked", "top5",
    "this_day", "mini_theory", "versus", "sequence_ladder", "fan_art_spotlight",
    "video", "poll",
)


def _nearest_direction(note: str, start: int, end: int) -> str:
    """Return 'less' or 'more' using the closest direction marker to an alias."""
    best: tuple[int, int] | None = None
    best_direction = ""
    for direction, marker, tie in (("less", _LESS_RE, 0), ("more", _MORE_RE, 1)):
        for match in marker.finditer(note):
            if match.end() <= start:
                distance = start - match.end()
            elif match.start() >= end:
                distance = match.start() - end
            else:
                distance = 0
            if distance > 28:
                continue
            candidate = (distance, tie)
            if best is None or candidate < best:
                best = candidate
                best_direction = direction
    return best_direction


def parse_note_directives(notes: list[str]) -> dict[str, Any]:
    """Turn simple admin notes like 'less wiki' into deterministic planner rules."""
    directives: dict[str, Any] = {"less": set(), "more": set(), "avoid": []}
    for raw in notes or []:
        note = str(raw or "").strip()
        if not note:
            continue
        lowered = note.lower().translate(str.maketrans({"ي": "ی", "ك": "ک"}))
        for kind, aliases in KIND_NOTE_ALIASES.items():
            for alias in aliases:
                needle = alias.lower()
                start = 0
                while True:
                    index = lowered.find(needle, start)
                    if index < 0:
                        break
                    direction = _nearest_direction(
                        lowered, index, index + len(needle),
                    )
                    if direction == "less":
                        directives["less"].add(kind)
                    elif direction == "more":
                        directives["more"].add(kind)
                    start = index + len(needle)
                    if start >= len(lowered):
                        break
        for match in _AVOID_RE.finditer(note):
            term = next((group.strip(" .،,;؛") for group in match.groups() if group), "")
            term = re.sub(r"^درباره(?:[\u200c\s]*ی)?[\u200c\s]*", "", term).strip()
            if 2 <= len(term) <= 80 and term not in directives["avoid"]:
                directives["avoid"].append(term)
    return directives


def _kind_day_cap(cfg: Config, kind: str) -> int | None:
    caps = cfg.get("content.diversity.daily_caps", {}) or {}
    if isinstance(caps, dict) and kind in caps:
        try:
            return max(0, int(caps.get(kind)))
        except (TypeError, ValueError):
            return None
    return None


def apply_note_directives(
    cfg: Config,
    mix: dict[str, int],
    notes: list[str],
    target: int,
) -> tuple[dict[str, int], dict[str, Any]]:
    """Apply admin note preferences deterministically and keep the total target."""
    directives = parse_note_directives(notes)
    adjusted = {k: max(0, int(v)) for k, v in (mix or {}).items() if int(v or 0) >= 0}
    less = sorted(directives["less"])
    more = sorted(directives["more"])
    for kind in less:
        if kind == "wiki":
            adjusted["wiki"] = 0
        elif adjusted.get(kind, 0) > 0:
            adjusted[kind] = adjusted[kind] - 1
    for kind in more:
        cap = _kind_day_cap(cfg, kind)
        current = adjusted.get(kind, 0)
        limit = cap if cap is not None else current + 1
        if kind == "wiki":
            ratio = cfg.get_float("content.diversity.wiki_max_day_ratio", 0.2)
            limit = min(limit, max(0, int(target * max(0.0, min(1.0, ratio)))))
        if current < limit:
            adjusted[kind] = current + 1
    if not adjusted:
        return dict(mix), directives

    # Trim if "more" pushed us over target.
    total = sum(adjusted.values())
    while total > target:
        pool = [k for k in adjusted if adjusted[k] > 0 and k not in more
                and k not in ("quiz", "poll")]
        if not pool:
            pool = [k for k in adjusted if adjusted[k] > 0 and k not in more]
        if not pool:
            pool = [k for k in adjusted if adjusted[k] > 0]
        if not pool:
            break
        key = max(pool, key=lambda k: (adjusted[k], k))
        adjusted[key] -= 1
        total -= 1

    # Refill after "less"/"no" without bringing the reduced kind back.
    # Spread the missing slots across kinds with the smallest current count so
    # one kind does not silently absorb the whole day.
    guard = 0
    while total < target and guard < target * 4:
        guard += 1
        eligible: list[str] = []
        for kind in _FILL_ORDER:
            if kind in less or kind in more:
                continue
            cap = _kind_day_cap(cfg, kind)
            if kind == "wiki":
                ratio = cfg.get_float("content.diversity.wiki_max_day_ratio", 0.2)
                cap = min(cap if cap is not None else 0,
                          max(0, int(target * max(0.0, min(1.0, ratio)))))
                if cap <= 0:
                    continue
            if cap is not None and adjusted.get(kind, 0) >= cap:
                continue
            eligible.append(kind)
        if not eligible:
            break
        order_index = {kind: index for index, kind in enumerate(_FILL_ORDER)}
        key = min(eligible, key=lambda k: (adjusted.get(k, 0), order_index.get(k, 999)))
        adjusted[key] = adjusted.get(key, 0) + 1
        total += 1
    return {k: v for k, v in adjusted.items() if v > 0}, directives


def _fallback_plan(day: date, base_mix: dict[str, int], trends: list[str]) -> dict[str, Any]:
    theme = f"روز مه‌آلود: {trends[0]}" if trends else "یک روز تازه در مه"
    focus = sorted(
        ((k, v) for k, v in base_mix.items() if v > 0),
        key=lambda kv: kv[1], reverse=True,
    )
    return {
        "theme": theme,
        "focus_kinds": [k for k, _ in focus[:4]],
        "mix": dict(base_mix),
        "slot_notes": {
            "morning": "محتوای سبک‌تر مثل دانستنی و کوییز",
            "evening": "نظرسنجی/مقایسه و گفت‌وگوی تعاملی",
            "night": "لور عمیق و پست‌های داستانی",
        },
        "reasoning": "برنامه‌ی خودکار بدون هوش مصنوعی: ترکیب متعادل بر اساس تنظیمات کانال.",
        "avoid": [],
        "_provider": "deterministic",
    }


def _apply_feedback(cfg: Config, mix: dict[str, int], state: StateStore) -> dict[str, int]:
    if not cfg.get_bool("editorial.learn_from_feedback", True):
        return mix
    weights = state.feedback_weights()
    if not weights:
        return mix
    averages = [float(v.get("avg", 0)) for v in weights.values() if float(v.get("n", 0)) > 0]
    if not averages:
        return mix
    overall = sum(averages) / len(averages)
    if overall <= 0:
        return mix
    strength = max(0.0, min(1.0, cfg.get_float("editorial.feedback_strength", 0.25)))
    adjusted = dict(mix)
    for kind, stats in weights.items():
        if kind not in adjusted or int(stats.get("n", 0)) <= 0:
            continue
        avg = float(stats.get("avg", 0))
        if avg >= overall * (1.0 + strength * 0.5) and adjusted[kind] > 0:
            adjusted[kind] = min(adjusted[kind] + 1, 6)
        elif avg <= overall * (1.0 - strength) and adjusted[kind] > 1:
            adjusted[kind] = adjusted[kind] - 1
    return adjusted


def build_editorial_plan(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    day: date,
    target: int,
    base_mix: dict[str, int],
    chain,
    trends: list[str],
    ranked: list[RawItem],
) -> dict[str, Any]:
    """Create today's short plan (LLM if available, otherwise deterministic)."""
    if not cfg.get_bool("editorial.enabled", True):
        plan = _fallback_plan(day, base_mix, trends)
        plan["mix"] = _apply_feedback(cfg, base_mix, state)
        plan["mix"], note_directives = apply_note_directives(
            cfg, plan["mix"], state.recent_notes(10), target,
        )
        if note_directives.get("avoid"):
            avoid = plan.get("avoid") if isinstance(plan.get("avoid"), list) else []
            for term in note_directives["avoid"]:
                if term not in avoid:
                    avoid.append(term)
            plan["avoid"] = avoid
        state.data["content_plan"] = {"date": day.isoformat(), **plan, "target": target,
                                      "created_at": utcnow().isoformat(timespec="seconds")}
        return plan

    history_days = cfg.get_int("editorial.history_days", 7)
    recent_topics = _recent_topics(cfg, state, day, history_days)
    notes = state.recent_notes(10)
    yesterday = _yesterday_report_summary(cfg, state)
    feedback = _feedback_summary(state)
    plan: dict[str, Any] | None = None
    if chain is not None and chain.available_for("planning"):
        try:
            plan = chain.plan_day(
                day=day.isoformat(),
                target=target,
                kinds=VALID_KINDS,
                base_mix=base_mix,
                notes=notes,
                trends=trends,
                recent_topics=recent_topics,
                yesterday_report=yesterday,
                feedback_summary=feedback,
            )
        except Exception as exc:
            log.warning("[editorial] LLM planning failed, using fallback: %s", exc)
    if not isinstance(plan, dict) or not plan:
        plan = _fallback_plan(day, base_mix, trends)
    else:
        # Validate LLM mix defensively.
        raw_mix = plan.get("mix") if isinstance(plan.get("mix"), dict) else {}
        clean_mix: dict[str, int] = {}
        for key, value in raw_mix.items():
            if str(key) not in VALID_KINDS:
                continue
            try:
                count = int(value)
            except (TypeError, ValueError):
                continue
            if count > 0:
                clean_mix[str(key)] = min(count, target)
        if sum(clean_mix.values()) > 0:
            plan["mix"] = scale_mix(clean_mix, target)
        else:
            plan["mix"] = dict(base_mix)
        plan.setdefault("theme", "")
        plan.setdefault("focus_kinds", [k for k, _ in sorted(base_mix.items(), key=lambda kv: kv[1], reverse=True)[:4]])
        plan.setdefault("slot_notes", {})
        plan.setdefault("reasoning", "")
        if not isinstance(plan.get("avoid"), list):
            plan["avoid"] = []

    plan["mix"] = _apply_feedback(cfg, dict(plan.get("mix") or base_mix), state)
    plan["mix"], note_directives = apply_note_directives(
        cfg, plan["mix"], notes, target,
    )
    if note_directives.get("avoid"):
        existing_avoid = plan.get("avoid") if isinstance(plan.get("avoid"), list) else []
        for term in note_directives["avoid"]:
            if term not in existing_avoid:
                existing_avoid.append(term)
        plan["avoid"] = existing_avoid
    if note_directives.get("less") or note_directives.get("more"):
        log.info(
            "[editorial] admin note directives applied: less=%s more=%s mix=%s",
            sorted(note_directives.get("less") or []),
            sorted(note_directives.get("more") or []), plan["mix"],
        )
    state.data["content_plan"] = {
        "date": day.isoformat(),
        **{k: v for k, v in plan.items() if not str(k).startswith("_")},
        "target": target,
        "created_at": utcnow().isoformat(timespec="seconds"),
    }
    log.info(
        "[editorial] plan for %s: theme=%r focus=%s provider=%s",
        day.isoformat(), truncate(str(plan.get("theme") or ""), 80),
        plan.get("focus_kinds"), plan.get("_provider", "llm"),
    )
    return plan
