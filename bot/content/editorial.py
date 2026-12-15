"""Editorial planning and feedback-aware mix adjustment.

The plan is created at the start of the daily collect run. It considers the
admin's /note messages, yesterday's report, trending topics, recent topics
(last N days) and optional reaction/poll feedback. The LLM plan is preferred
when quota allows; a deterministic fallback always exists.
"""

from __future__ import annotations

import logging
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


def _fallback_plan(day: date, base_mix: dict[str, int], trends: list[str]) -> dict[str, Any]:
    theme = f"روز مه‌آلود: {trends[0]}" if trends else "یک روز تازه در دنیای لرد آو د میستریز"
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
