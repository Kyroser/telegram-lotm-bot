"""Hourly publisher: send due posts from queue.json, with flood protection."""

from __future__ import annotations

import logging
import time
from datetime import timedelta

from bot.config import Config
from bot.errors import TelegramError, TelegramFatalError, TelegramPostError
from bot.models import QueuePost
from bot.scheduler import next_run_hint, within_active_hours
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.formatting import render_post, spoiler_badge
from bot.telegram.notify import notify_admin
from bot.utils import parse_iso, to_iso, utcnow

log = logging.getLogger(__name__)


def send_post(cfg: Config, client: TelegramClient, post: QueuePost) -> int | None:
    if post.poll:
        poll = dict(post.poll)
        badge = spoiler_badge(post.spoiler_level)
        if badge:
            # Native polls cannot hide their question, so the warning must be
            # part of the question itself.
            poll["question"] = f"{badge} | {poll.get('question', '')}"[:300]
        return client.send_poll(None, poll)

    text = render_post(post, cfg)
    if not text.strip():
        raise TelegramPostError(f"Post {post.id} is empty")

    caption_limit = min(1024, cfg.get_int("content.photo_caption_chars", 950))
    can_send_photo = (
        cfg.get_bool("content.allow_photos", True)
        and bool(post.image_url)
        and post.spoiler_level == "none"
        and len(text) <= caption_limit
    )
    if can_send_photo:
        try:
            return client.send_photo(None, str(post.image_url), text, caption_limit=caption_limit)
        except TelegramPostError as exc:
            log.warning("Photo failed for %s, falling back to text: %s", post.id, exc)

    return client.send_message(None, text)


def run_publish(cfg: Config, dry_run: bool = False, limit: int | None = None) -> int:
    now = utcnow()
    now_local = now.astimezone(cfg.tz)
    state = StateStore.load(cfg.path("state"))
    queue = QueueStore.load(cfg.path("queue"))

    start = cfg.get_int("schedule.active_hours.start", 9)
    end = cfg.get_int("schedule.active_hours.end", 23)
    grace = cfg.get_int("schedule.grace_minutes", 60)
    if cfg.get_bool("schedule.strict_active_hours", True):
        if not within_active_hours(now_local, start, end, grace):
            log.info(
                "Outside active hours; nothing to publish (%s)",
                next_run_hint(now, start, end, cfg.tz),
            )
            return 0

    cfg.validate_for_publish(dry_run=dry_run)

    max_per_run = max(1, int(limit or cfg.get_int("schedule.max_per_run", 2)))
    due = queue.due(now)
    if not due:
        pending = queue.pending()
        next_at = min((p.scheduled_at for p in pending), default="—")
        log.info("No posts due. Pending=%d, next=%s", len(pending), next_at)
        return 0

    max_delay = timedelta(hours=cfg.get_float("schedule.max_delay_hours", 8))
    fresh: list[QueuePost] = []
    changed = False
    for post in due:
        scheduled = parse_iso(post.scheduled_at)
        if not scheduled:
            queue.mark_skipped(post.id, "missing scheduled_at")
            state.bump("skipped")
            changed = True
            continue
        if (now - scheduled) > max_delay:
            log.warning("Skipping stale post %s (scheduled %s)", post.id, post.scheduled_at)
            queue.mark_skipped(post.id, "stale: older than max_delay_hours")
            state.bump("skipped")
            changed = True
            continue
        fresh.append(post)

    if not fresh:
        if changed and not dry_run:
            queue.save()
            state.save()
        log.info("Nothing fresh to publish (%d due were stale)", len(due))
        return 0

    client = TelegramClient(cfg, dry_run=dry_run)
    if not dry_run:
        client.validate_channel()

    to_send = fresh[:max_per_run]
    sent = 0
    failed = 0
    try:
        for post in to_send:
            try:
                message_id = send_post(cfg, client, post)
            except TelegramFatalError:
                raise
            except TelegramError as exc:
                failed += 1
                attempts = queue.record_failure(post.id, str(exc))
                state.record_failure(f"publish:{post.id}", str(exc))
                log.error("Failed to publish %s (attempt %d): %s", post.id, attempts, exc)
                if attempts >= 3:
                    queue.mark_skipped(post.id, f"failed {attempts} times: {exc}")
                if not dry_run:
                    queue.save()
                    state.save()
                continue

            queue.mark_published(post.id, message_id)
            state.bump("published")
            state.data["last_publish"] = to_iso(utcnow())
            if not dry_run:
                queue.save()
                state.save()
            sent += 1
            log.info(
                "Published %s | %s | %s | id=%s",
                post.id, post.kind, post.day, message_id,
            )
            if not dry_run and sent < len(to_send):
                gap = cfg.get_float("telegram.min_seconds_between_posts", 15)
                if gap > 0:
                    time.sleep(gap)
    finally:
        if not dry_run:
            queue.prune()
            queue.save()
            state.prune()
            state.save()

    log.info("Run finished: sent=%d, due=%d, pending=%d", sent, len(due), len(queue.pending()))
    if failed and not sent and not dry_run:
        notify_admin(
            cfg,
            f"❌ هیچ‌کدام از {failed} پست این اجرا ارسال نشد.\n"
            "لاگ GitHub Actions را بررسی کنید.",
        )
    return 0
