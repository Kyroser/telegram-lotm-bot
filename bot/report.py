"""Daily Persian admin report + rolling markdown archive in data/reports/."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from bot.config import Config
from bot.content.diversity import compute_variety
from bot.content.editorial import parse_note_directives
from bot.content.planner import scale_mix
from bot.llm.chain import LLMChain
from bot.models import KIND_LABELS_FA, QueuePost
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.utils import ensure_aware, escape_html, parse_iso, truncate, utcnow

log = logging.getLogger(__name__)

KIND_LABELS = dict(KIND_LABELS_FA)


def parse_report_time(value: str, default: str = "23:30") -> tuple[int, int]:
    raw = str(value or default).strip()
    try:
        hour_text, minute_text = raw.split(":", 1)
        hour, minute = int(hour_text), int(minute_text)
        if 0 <= hour <= 23 and 0 <= minute <= 59:
            return hour, minute
    except (ValueError, AttributeError):
        pass
    try:
        hour_text, minute_text = default.split(":", 1)
        return int(hour_text), int(minute_text)
    except ValueError:
        return 23, 30


def report_due(cfg: Config, state: StateStore, now_local: datetime) -> bool:
    if not cfg.get_bool("report.enabled", True):
        return False
    today = now_local.date().isoformat()
    if str(state.data.get("last_report_date") or "") == today:
        return False
    hour, minute = parse_report_time(str(cfg.get("report.time", "23:30")))
    return (now_local.hour, now_local.minute) >= (hour, minute)


def message_link(channel_id: str, username: str, message_id: Any) -> str:
    """Build a t.me link for public and private channels."""
    try:
        mid = int(message_id)
    except (TypeError, ValueError):
        return ""
    if mid <= 0:
        return ""
    clean_user = str(username or "").lstrip("@").strip()
    if clean_user:
        return f"https://t.me/{clean_user}/{mid}"
    channel = str(channel_id or "").strip()
    if channel.startswith("@"):
        return f"https://t.me/{channel.lstrip('@')}/{mid}"
    if channel.startswith("-100") and len(channel) > 4:
        return f"https://t.me/c/{channel[4:]}/{mid}"
    return ""


def _local_date(iso_text: str | None, cfg: Config) -> str:
    stamp = parse_iso(iso_text)
    return stamp.astimezone(cfg.tz).date().isoformat() if stamp else ""


def _post_label(post: QueuePost) -> str:
    label = KIND_LABELS.get(post.kind, post.format_label or post.kind)
    title = truncate(post.hook_title or post.source_title or post.id, 70)
    parts = [f"[{label}] {title}"]
    if post.entity:
        parts.append(f"موجودیت: {truncate(post.entity, 30)}")
    if post.angle_text:
        parts.append(f"زاویه: {truncate(post.angle_text, 45)}")
    return " | ".join(parts)


def _post_url(cfg: Config, state: StateStore, post: QueuePost) -> str:
    username = str(state.data.get("channel_username") or "")
    return message_link(cfg.channel_id, username, post.message_id)


def _mix_preview(cfg: Config, state: StateStore) -> str:
    target = max(1, cfg.get_int("schedule.posts_per_day", 6))
    mix = scale_mix(cfg.get("content.mix", {}) or {}, target)
    # Show a feedback-aware nudge if we have data, without inventing a new plan.
    weights = state.feedback_weights()
    notes: list[str] = []
    if weights:
        best = max(weights.items(), key=lambda kv: float(kv[1].get("avg", 0)))
        if float(best[1].get("n", 0)) > 0:
            notes.append(f"بازخورد مثبت‌تر روی «{KIND_LABELS.get(best[0], best[0])}»")
    parts = [f"{KIND_LABELS.get(k, k)}×{v}" for k, v in sorted(mix.items(), key=lambda kv: kv[1], reverse=True) if v > 0]
    line = f"ترکیب پیشنهادی: {'، '.join(parts)}"
    if notes:
        line += f"\nنکته‌ی بازخورد: {'؛ '.join(notes)}"
    notes_from_admin = state.recent_notes(5)
    if notes_from_admin:
        line += "\nیادداشت‌های ادمین: " + " | ".join(truncate(n, 80) for n in notes_from_admin)
        directives = parse_note_directives(notes_from_admin)
        directive_bits: list[str] = []
        if directives.get("less"):
            directive_bits.append("کمتر: " + "، ".join(
                KIND_LABELS.get(k, k) for k in sorted(directives["less"])
            ))
        if directives.get("more"):
            directive_bits.append("بیشتر: " + "، ".join(
                KIND_LABELS.get(k, k) for k in sorted(directives["more"])
            ))
        if directives.get("avoid"):
            directive_bits.append("پرهیز از موضوع: " + "، ".join(
                truncate(str(t), 40) for t in directives["avoid"][:3]
            ))
        if directive_bits:
            line += "\nدستورهای شناسایی‌شده: " + " | ".join(directive_bits)
    plan = state.data.get("content_plan") if isinstance(state.data.get("content_plan"), dict) else {}
    if plan.get("theme"):
        line += f"\nتم آخرین برنامه‌ریزی: {truncate(str(plan.get('theme')), 120)}"
    return line


def _fallback_suggestions(
    published: int,
    planned: int,
    skipped: list[QueuePost],
    needs: list[QueuePost],
    failed_sources: list[dict[str, Any]],
    feedback_count: int,
) -> list[str]:
    suggestions: list[str] = []
    if needs:
        suggestions.append(
            f"{len(needs)} پست منتظر عکس است؛ برای حفظ تنوع بصری، یک عکس با کپشن #ID یا ریپلای به پیام درخواست بفرستید."
        )
    if failed_sources:
        names = "، ".join(str(s.get("name")) for s in failed_sources[:3])
        suggestions.append(
            f"منبع/منابع {names} خطا داشتند؛ در صورت تکرار، تنظیمات یا جایگزین آن‌ها را بررسی کنید."
        )
    if planned and published < planned:
        reasons = len(skipped)
        suggestions.append(
            f"امروز {published} پست از {planned} پست برنامه‌ریزی‌شده منتشر شد"
            + (f" و {reasons} پست رد شد" if reasons else "")
            + "؛ در صورت نیاز از /now یا /queue برای مدیریت صف استفاده کنید."
        )
    if feedback_count == 0:
        suggestions.append(
            "هنوز واکنش/رأی ثبت نشده؛ مطمئن شوید ربات ادمین کانال است و یک نظرسنجی هفتگی هم فعال بگذارید تا بازخورد جمع شود."
        )
    if not suggestions:
        suggestions.append("روند امروز متعادل بود؛ برای تنوع بیشتر می‌توانید از /note یک ایده‌ی موضوعی برای فردا ثبت کنید.")
    return suggestions[:3]


def build_report(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    now: datetime | None = None,
    *,
    suggestions: list[str] | None = None,
) -> tuple[str, str, str]:
    """Return (markdown, html_text, short_summary) for today's report."""
    now = ensure_aware(now or utcnow())
    now_local = now.astimezone(cfg.tz)
    today = now_local.date().isoformat()
    yesterday = (now_local.date() - timedelta(days=1)).isoformat()
    username = str(state.data.get("channel_username") or "")
    lines: list[str] = []
    lines.append(f"📊 گزارش روزانه‌ی کانال — {today}")
    lines.append("")

    # Planned vs published by kind.
    planned_posts = [p for p in queue.posts if p.day == today]
    published_today = [
        p for p in queue.posts
        if p.status == "published"
        and (_local_date(p.published_at, cfg) == today or (not p.published_at and p.day == today))
    ]
    planned_by_kind: dict[str, int] = {}
    for post in planned_posts:
        planned_by_kind[post.kind] = planned_by_kind.get(post.kind, 0) + 1
    published_by_kind: dict[str, int] = {}
    for post in published_today:
        published_by_kind[post.kind] = published_by_kind.get(post.kind, 0) + 1
    lines.append(f"✅ انتشار امروز: {len(published_today)} از {len(planned_posts)} پست برنامه‌ریزی‌شده")
    if planned_by_kind or published_by_kind:
        kinds = sorted(set(planned_by_kind) | set(published_by_kind))
        kind_parts = []
        for kind in kinds:
            label = KIND_LABELS.get(kind, kind)
            kind_parts.append(f"{label}: {published_by_kind.get(kind, 0)}/{planned_by_kind.get(kind, 0)}")
        lines.append("   " + " | ".join(kind_parts))
    if published_today:
        lines.append("🔗 پست‌های منتشرشده:")
        for post in sorted(published_today, key=lambda p: p.published_at or ""):
            url = _post_url(cfg, state, post)
            suffix = f" — {url}" if url else ""
            lines.append(f"   • {_post_label(post)}{suffix}")
    lines.append("")

    # Skipped / failed reasons.
    skipped_today = [
        p for p in queue.posts
        if p.status == "skipped"
        and (p.day in (today, yesterday) or not p.day)
        and (p.last_error or "")
    ]
    # Prefer posts with day == today if we have too many historical skips.
    today_skips = [p for p in skipped_today if p.day == today]
    if today_skips:
        skipped_today = today_skips
    lines.append(f"⏭ ردشده/ناموفق: {len(skipped_today)}")
    for post in skipped_today[-8:]:
        reason = truncate(str(post.last_error or "بدون دلیل"), 100)
        lines.append(f"   • {_post_label(post)} — {reason}")
    cutoff_failures = now - timedelta(hours=24)
    recent_failures = [
        f for f in (state.data.get("failures") or [])
        if isinstance(f, dict)
        and (parse_iso(str(f.get("at") or "")) or now) >= cutoff_failures
        and not str(f.get("context") or "").startswith("llm:")
    ]
    if recent_failures:
        lines.append(f"❌ خطاهای ثبت‌شده در ۲۴ ساعت گذشته: {len(recent_failures)}")
        for failure in recent_failures[-5:]:
            lines.append(
                f"   • {failure.get('context') or 'خطا'}: "
                f"{truncate(str(failure.get('message') or ''), 90)}"
            )
    lines.append("")

    # Variety score: hard-rule compliance for today's queue.
    target_today = max(1, cfg.get_int("schedule.posts_per_day", 6))
    variety = compute_variety(cfg, state, queue, now_local.date(), target=target_today)
    saved_variety = (state.data.get("variety_log") or {}).get(today)
    if isinstance(saved_variety, dict) and saved_variety.get("total"):
        variety = saved_variety
    lines.append(f"🎛 تنوع محتوا: امتیاز {variety.get('score', 0.0)}/100")
    type_dist = variety.get("type_distribution") or {}
    if type_dist:
        lines.append(
            "   توزیع نوع: " + "، ".join(
                f"{KIND_LABELS.get(k, k)} {v}%"
                for k, v in sorted(type_dist.items(), key=lambda kv: kv[1], reverse=True)
            )
        )
    repeated_today = variety.get("repeated_entities") or {}
    repeated_week = variety.get("repeated_entities_week") or {}
    lines.append(
        "   موجودیت‌های تکراری امروز: "
        + ("، ".join(f"{k}×{v}" for k, v in repeated_today.items()) if repeated_today else "ندارد")
    )
    lines.append(
        "   تکرار موجودیت در ۷ روز: "
        + ("، ".join(f"{k}×{v}" for k, v in list(repeated_week.items())[:5]) if repeated_week else "ندارد")
    )
    lines.append(
        f"   سهم دانش‌نامه/ویکی: {variety.get('wiki_share', 0.0)}٪ "
        f"(حداکثر {variety.get('wiki_ratio_limit', 20.0)}٪)"
    )
    lengths = variety.get("lengths") or {}
    if lengths:
        length_labels = {"short": "کوتاه", "medium": "متوسط", "long": "بلند", "unknown": "نامشخص"}
        lines.append(
            "   ترکیب طول: " + "، ".join(
                f"{length_labels.get(k, k)} {v}" for k, v in sorted(lengths.items())
            )
        )
    lines.append(f"   تداخل مجاور: {variety.get('adjacency_conflicts', 0)}")
    editor_log = state.editor_log_for(today)
    if editor_log:
        status = "اعمال شد" if editor_log.get("applied") else (
            f"رد شد ({editor_log.get('skipped') or 'غیرفعال'})"
        )
        dropped = editor_log.get("dropped") or []
        dropped_bits = "، ".join(
            f"{str(item.get('id') if isinstance(item, dict) else item)}"
            f"{(' (' + truncate(str(item.get('reason')), 40) + ')') if isinstance(item, dict) and item.get('reason') else ''}"
            for item in dropped[:4]
        ) or "ندارد"
        flags = editor_log.get("flags") or []
        flag_bits = "، ".join(
            f"{str(item.get('id') if isinstance(item, dict) else item)}"
            for item in flags[:4]
        ) or "ندارد"
        lines.append(
            f"🎬 ویراستار نهایی: {status} | حذف‌شده: {dropped_bits} | "
            f"پرچم‌دار: {flag_bits} | ترتیب جدید: {len(editor_log.get('order') or [])} مورد"
        )
        if editor_log.get("notes"):
            lines.append(
                "   یادداشت ویراستار: "
                + "؛ ".join(truncate(str(n), 100) for n in editor_log.get("notes")[:2])
            )
        pre_drops = editor_log.get("pre_filter_drops") or {}
        if pre_drops:
            lines.append(
                "   ردهای پیش از ویراستار: "
                + "، ".join(f"{k}={v}" for k, v in pre_drops.items())
            )
    lines.append("")

    # Sources health.
    sources = state.last_sources()
    last_collect = parse_iso(str(state.data.get("last_collect") or ""))
    if sources:
        collect_local = last_collect.astimezone(cfg.tz).strftime("%Y-%m-%d %H:%M") if last_collect else "?"
        lines.append(f"📡 وضعیت منابع (آخرین collect: {collect_local}):")
        ok_sources = [s for s in sources if s.get("ok")]
        bad_sources = [s for s in sources if not s.get("ok")]
        if ok_sources:
            lines.append("   موفق: " + "، ".join(
                f"{s.get('name')} ({s.get('items', 0)})" for s in ok_sources
            ))
        if bad_sources:
            lines.append("   ناموفق: " + "، ".join(
                f"{s.get('name')}: {truncate(str(s.get('error') or 'خطا'), 60)}" for s in bad_sources
            ))
    else:
        lines.append("📡 وضعیت منابع: هنوز گزارشی از اجرای collect ثبت نشده.")
        bad_sources = []
    lines.append("")

    # Quota and fallback events.
    quota_today = (state.data.get("quota") or {}).get(now.date().isoformat(), {})
    priority_usage = ((state.data.get("llm_priority") or {}).get(now.date().isoformat()) or {})
    lines.append("🤖 مصرف هوش مصنوعی امروز:")
    if quota_today:
        limit = cfg.get_int("llm.daily_limit", 80)
        parts = [f"{provider}={used}/{limit}" for provider, used in quota_today.items()]
        lines.append("   " + "، ".join(parts))
    else:
        lines.append("   مصرفی ثبت نشده (یا امروز کلیدی فعال نبوده).")
    if priority_usage:
        prio_parts = []
        for priority, providers in priority_usage.items():
            if isinstance(providers, dict):
                prio_parts.append(f"{priority}: " + ", ".join(f"{k}={v}" for k, v in providers.items()))
        if prio_parts:
            lines.append("   به تفکیک کار: " + " | ".join(prio_parts))
    cutoff = now - timedelta(hours=24)
    events = [
        e for e in (state.data.get("llm_events") or [])
        if isinstance(e, dict) and (parse_iso(str(e.get("at") or "")) or now) >= cutoff
        and str(e.get("kind") or "") in ("fallback", "quota_exhausted")
    ]
    if events:
        lines.append(f"   رویدادهای fallback/تمام‌شدن سهمیه (۲۴ ساعت): {len(events)}")
        lines.append("   آخرین: " + truncate(str(events[-1].get("message") or ""), 90))
    lines.append("")

    # Feedback: reactions / poll participation. Be explicit about no view counts.
    feedback = state.data.get("feedback") if isinstance(state.data.get("feedback"), dict) else {}
    ranked_feedback: list[tuple[float, QueuePost, dict[str, Any]]] = []
    for post_id, entry in feedback.items():
        if not isinstance(entry, dict):
            continue
        metrics = entry.get("metrics") if isinstance(entry.get("metrics"), dict) else {}
        if "reactions" not in metrics and "poll_votes" not in metrics:
            continue
        post = queue.find(str(post_id))
        if not post:
            continue
        try:
            score = float(metrics.get("reactions", 0) or 0) + float(metrics.get("poll_votes", 0) or 0)
        except (TypeError, ValueError):
            score = 0.0
        ranked_feedback.append((score, post, entry))
    lines.append("❤️ بازخورد (تلگرام آمار بازدید نمی‌دهد؛ فقط واکنش‌ها و رأی نظرسنجی):")
    if ranked_feedback:
        ranked_feedback.sort(key=lambda item: item[0], reverse=True)

        def fmt_feedback(entry: tuple[float, QueuePost, dict[str, Any]]) -> str:
            score, post, data = entry
            metrics = data.get("metrics") if isinstance(data.get("metrics"), dict) else {}
            url = _post_url(cfg, state, post)
            suffix = f" — {url}" if url else ""
            return (
                f"{_post_label(post)} — واکنش‌ها: {metrics.get('reactions', 0)}، "
                f"رأی نظرسنجی: {metrics.get('poll_votes', 0)}{suffix}"
            )

        lines.append("   🔝 ۳ تای برتر:")
        for entry in ranked_feedback[:3]:
            lines.append("   • " + fmt_feedback(entry))
        if len(ranked_feedback) > 3:
            lines.append("   🔻 ۳ تای ضعیف‌تر:")
            for entry in list(reversed(ranked_feedback))[:3]:
                lines.append("   • " + fmt_feedback(entry))
    else:
        lines.append("   هنوز داده‌ی واکنش/نظرسنجی ثبت نشده است.")
    lines.append("")

    # Trending topics.
    trending = state.data.get("trending_today") if isinstance(state.data.get("trending_today"), list) else []
    lines.append("🔥 ترندهای امروز:")
    if trending:
        for item in trending[:5]:
            if not isinstance(item, dict):
                continue
            lines.append(
                f"   • {item.get('topic')} (امتیاز {item.get('score')}، اشاره {item.get('mentions', 0)})"
            )
    else:
        lines.append("   ترندی شناسایی نشد.")
    lines.append("")

    # Tomorrow plan preview.
    lines.append("🗓 برنامه‌ی فردا (پیش‌نمایش؛ برنامه‌ی نهایی در collect ساخته می‌شود):")
    lines.append("   " + _mix_preview(cfg, state).replace("\n", "\n   "))
    lines.append("")

    # Suggestions.
    effective_suggestions = suggestions
    if effective_suggestions is None:
        effective_suggestions = []
    lines.append("💡 پیشنهادهای عملی:")
    if effective_suggestions:
        for item in effective_suggestions[:3]:
            lines.append(f"   • {truncate(str(item), 220)}")
    else:
        lines.append("   پیشنهادی ثبت نشد.")
    lines.append("")

    # Pending admin actions.
    needs = queue.needs_image()
    pending_approval = [p for p in queue.active() if p.approval_state == "pending"]
    lines.append("⏳ کارهای باز مانده برای ادمین:")
    pending_lines: list[str] = []
    for post in needs:
        pending_lines.append(f"   • عکس لازم است: {post.id} — {truncate(post.hook_title, 60)}")
    for post in pending_approval:
        pending_lines.append(f"   • منتظر تأیید: {post.id} — /ok {post.id}")
    if not pending_lines:
        pending_lines.append("   موردی نیست. 🃏")
    lines.extend(pending_lines[:10])
    if len(pending_lines) > 10:
        lines.append(f"   … و {len(pending_lines) - 10} مورد دیگر")

    markdown = "\n".join(lines).strip() + "\n"
    html_text = escape_html("\n".join(lines).strip())

    top_kind = ""
    if published_by_kind:
        top_kind = max(published_by_kind.items(), key=lambda kv: kv[1])[0]
    summary = (
        f"گزارش {today}: انتشار {len(published_today)}/{len(planned_posts)}"
        + (f"، بیشترین نوع {KIND_LABELS.get(top_kind, top_kind)}" if top_kind else "")
        + f"، ردشده {len(skipped_today)}، نیازمند عکس {len(needs)}"
        + f"، امتیاز تنوع {variety.get('score', 0.0)}"
        + (f"، منابع ناموفق: {', '.join(str(s.get('name')) for s in bad_sources[:4])}" if bad_sources else "")
    )
    return markdown, html_text, summary


def save_report_file(cfg: Config, day: str, markdown: str) -> Path | None:
    try:
        reports_dir = cfg.path("reports")
        reports_dir.mkdir(parents=True, exist_ok=True)
        path = reports_dir / f"{day}.md"
        path.write_text(markdown, encoding="utf-8")
        keep = max(1, cfg.get_int("report.keep_days", 14))
        files = sorted(reports_dir.glob("*.md"), key=lambda p: p.name)
        for old in files[:-keep]:
            try:
                old.unlink()
            except OSError:
                pass
        return path
    except Exception as exc:
        log.warning("[report] could not save report file: %s", exc)
        return None


def run_daily_report(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient | None = None,
    *,
    now: datetime | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Build, save, and send today's report. Best effort; never raises."""
    now = ensure_aware(now or utcnow())
    now_local = now.astimezone(cfg.tz)
    today = now_local.date().isoformat()
    result: dict[str, Any] = {"date": today, "sent": False, "saved": None}
    try:
        # Deterministic suggestions first; LLM suggestions are optional.
        published_today = [
            p for p in queue.posts
            if p.status == "published"
            and (_local_date(p.published_at, cfg) == today or (not p.published_at and p.day == today))
        ]
        planned_today = [p for p in queue.posts if p.day == today]
        skipped = [p for p in queue.posts if p.status == "skipped" and p.day == today]
        needs = queue.needs_image()
        feedback = state.data.get("feedback") if isinstance(state.data.get("feedback"), dict) else {}
        bad_sources = [s for s in state.last_sources() if not s.get("ok")]
        suggestions = _fallback_suggestions(
            len(published_today), len(planned_today), skipped, needs, bad_sources, len(feedback),
        )
        # Optional LLM suggestions: only if quota allows (reserve protects writing).
        try:
            chain = LLMChain(cfg, state)
            if cfg.get_bool("report.enabled", True) and chain.available_for("report"):
                draft_md, _, _ = build_report(cfg, state, queue, now, suggestions=[])
                llm_suggestions = chain.report_suggestions(draft_md)
                if llm_suggestions:
                    suggestions = llm_suggestions
        except Exception as exc:
            log.warning("[report] LLM suggestions failed (using fallback): %s", exc)
            state.record_llm_event("fallback", f"report suggestions: {exc}")

        markdown, html_text, summary = build_report(cfg, state, queue, now, suggestions=suggestions)
        path = save_report_file(cfg, today, markdown)
        result["saved"] = str(path) if path else None
        if client is not None:
            admin = cfg.admin_chat_id
            if admin:
                try:
                    # send_message splits at 3800 chars automatically; report is usually < 4096.
                    client.send_message(admin, html_text, disable_preview=True, silent=True)
                    result["sent"] = True
                except Exception as exc:
                    log.error("[report] sending admin report failed: %s", exc)
                    state.record_failure("report:send", str(exc))
            else:
                log.info("[report] TELEGRAM_ADMIN_CHAT_ID empty; report saved only")
        state.data["last_report_date"] = today
        state.data["last_report_summary"] = summary
        log.info("[report] daily report %s generated (%d chars)", today, len(markdown))
    except Exception as exc:
        log.exception("[report] daily report failed: %s", exc)
        state.record_failure("report", str(exc))
        result["error"] = str(exc)
    return result
