"""Publish due posts from queue.json, process admin updates and daily report."""

from __future__ import annotations

import logging
import time
from datetime import timedelta
from pathlib import Path

from bot.admin import notify_approval_needed, process_admin_updates
from bot.config import Config
from bot.errors import RetryableError, TelegramError, TelegramFatalError, TelegramPostError
from bot.models import QueuePost
from bot.report import report_due, run_daily_report
from bot.scheduler import next_run_hint, within_active_hours
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.formatting import render_post, spoiler_badge
from bot.telegram.notify import notify_admin
from bot.utils import escape_html, parse_iso, to_iso, truncate, utcnow

log = logging.getLogger(__name__)


def _photo_args(cfg: Config, post: QueuePost) -> tuple[str, str | None, str | None]:
    path: str | None = None
    if post.image_path:
        candidate = Path(post.image_path)
        if not candidate.is_absolute():
            candidate = cfg.root / candidate
        if candidate.exists():
            path = str(candidate)
    return (post.image_url or "", path, post.image_file_id)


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
    image_url, image_path, image_file_id = _photo_args(cfg, post)
    has_image = bool(image_url or image_path or image_file_id)
    can_send_photo = (
        cfg.get_bool("content.allow_photos", True)
        and has_image
        and post.spoiler_level == "none"
    )
    if can_send_photo:
        if len(text) <= caption_limit:
            try:
                return client.send_photo(
                    None,
                    image_url,
                    text,
                    caption_limit=caption_limit,
                    photo_path=image_path,
                    photo_file_id=image_file_id,
                )
            except TelegramFatalError:
                raise
            except (TelegramError, RetryableError) as exc:
                log.warning("Photo failed for %s, falling back to text: %s", post.id, exc)
        else:
            # Telegram caption limit is 1024. Clean approach: photo carries the
            # short hook caption, and the full body is sent right after as a
            # reply to the photo (so the image + full text both appear once).
            hook_source = (post.hook_title or "").strip() or truncate(text, 800)
            hook_html = escape_html(hook_source)
            if len(hook_html) > caption_limit:
                hook_html = escape_html(truncate(hook_source, max(50, caption_limit - 20)))
            photo_id: int | None = None
            try:
                photo_id = client.send_photo(
                    None,
                    image_url,
                    hook_html,
                    caption_limit=caption_limit,
                    photo_path=image_path,
                    photo_file_id=image_file_id,
                )
            except TelegramFatalError:
                raise
            except (TelegramError, RetryableError) as exc:
                log.warning("Photo failed for %s, falling back to text: %s", post.id, exc)
            else:
                if photo_id:
                    try:
                        client.send_message(None, text, reply_to=photo_id)
                    except TelegramFatalError:
                        raise
                    except (TelegramError, RetryableError) as exc:
                        log.warning("Full text reply after photo %s failed: %s", post.id, exc)
                        # The image with its hook caption is already delivered;
                        # try once more as a standalone message so the full body
                        # is not silently lost (never resend the photo).
                        try:
                            client.send_message(None, text)
                        except (TelegramError, RetryableError) as retry_exc:
                            log.error(
                                "Standalone full text after photo %s also failed: %s",
                                post.id, retry_exc,
                            )
                    return photo_id

    return client.send_message(None, text)


def _mark_approval_notified(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient,
    post: QueuePost,
    *,
    now,
    dry_run: bool,
) -> None:
    if dry_run:
        log.info("[dry-run] would send approval preview for %s", post.id)
        post.approval_state = "pending"
        post.approval_sent_at = to_iso(now)
        return
    try:
        notify_approval_needed(cfg, state, client, post, now=now)
    except Exception as exc:
        log.warning("Could not send approval preview for %s: %s", post.id, exc)
        # Mark pending anyway so we don't spam the admin every run forever;
        # timeout fallback still applies.
        post.approval_state = "pending"
        post.approval_sent_at = to_iso(now)


def run_publish(cfg: Config, dry_run: bool = False, limit: int | None = None) -> int:
    now = utcnow()
    now_local = now.astimezone(cfg.tz)
    state = StateStore.load(cfg.path("state"))
    queue = QueueStore.load(cfg.path("queue"))
    cfg.validate_for_publish(dry_run=dry_run)

    start = cfg.get_int("schedule.active_hours.start", 9)
    end = cfg.get_int("schedule.active_hours.end", 23)
    grace = cfg.get_int("schedule.grace_minutes", 60)
    strict = cfg.get_bool("schedule.strict_active_hours", True)
    inside_hours = within_active_hours(now_local, start, end, grace)
    can_publish = (not strict) or inside_hours

    client = TelegramClient(cfg, dry_run=dry_run)
    dirty = False

    # ------------------------------------------------------------------
    # 1) Admin chat commands / photos / approvals / feedback via getUpdates.
    #    Processed every run (even paused/outside active hours) so /status,
    #    /note, /pause, /ok and photo replies always work.
    # ------------------------------------------------------------------
    admin_stats = {"updates": 0, "processed": 0}
    if not dry_run and cfg.get_bool("admin.enabled", True):
        try:
            admin_stats = process_admin_updates(cfg, state, queue, client, now=now)
        except Exception as exc:
            log.warning("[admin] update processing failed: %s", exc)
            state.record_failure("admin:updates", str(exc))
        if admin_stats.get("updates"):
            dirty = True

    # ------------------------------------------------------------------
    # 2) Publish due posts (if allowed right now and not paused).
    # ------------------------------------------------------------------
    sent = 0
    failed = 0
    if state.paused:
        log.info("Publishing paused by admin (/pause). Use /resume to continue.")
    elif not can_publish:
        log.info(
            "Outside active hours; nothing to publish (%s)",
            next_run_hint(now, start, end, cfg.tz),
        )
    else:
        if not dry_run:
            try:
                info = client.validate_channel()
                if isinstance(info, dict) and info.get("channel_username"):
                    state.data["channel_username"] = info.get("channel_username")
            except Exception:
                # Fatal validation errors should not be swallowed: they mean
                # posting will fail and the admin must know.
                raise
        max_per_run = max(1, int(limit or cfg.get_int("schedule.max_per_run", 2)))
        due = queue.due(now)
        if not due:
            pending = queue.active()
            next_at = min((p.scheduled_at for p in pending), default="—")
            log.info(
                "No posts due. Pending=%d, needs_image=%d, next=%s",
                len(queue.pending()), len(queue.needs_image()), next_at,
            )
        else:
            max_delay = timedelta(hours=cfg.get_float("schedule.max_delay_hours", 8))
            image_timeout = timedelta(hours=cfg.get_float("images.needs_image_timeout_hours", 6))
            image_timeout_action = str(cfg.get("images.needs_image_timeout_action", "publish_text")).strip().lower()
            if image_timeout_action not in ("publish_text", "skip"):
                image_timeout_action = "publish_text"
            approval_mode = cfg.get_bool("admin.approval_mode", False)
            approval_timeout = timedelta(hours=cfg.get_float("admin.approval_timeout_hours", 6))
            approval_timeout_action = str(cfg.get("admin.approval_timeout_action", "publish")).strip().lower()
            if approval_timeout_action not in ("publish", "skip"):
                approval_timeout_action = "publish"

            fresh: list[QueuePost] = []
            for post in due:
                # -- needs_image waiting flow --
                if post.status == "needs_image" and not post.has_image:
                    since = parse_iso(post.needs_image_since)
                    expired = bool(since) and (now - since) > image_timeout
                    if not expired:
                        log.debug("[images] %s waiting for admin photo", post.id)
                        continue
                    if image_timeout_action == "skip":
                        log.info("[images] %s has no image after timeout; skipping", post.id)
                        queue.mark_skipped(post.id, "needs_image timeout (no admin photo)")
                        state.bump("skipped")
                        dirty = True
                        continue
                    # publish_text fallback: clear any partial image and publish text-only.
                    log.info("[images] %s timeout reached; publishing text-only", post.id)
                    post.needs_image_since = None
                    post.status = "pending"
                    post.image_url = None
                    post.image_path = None
                    post.image_file_id = None
                    post.image_source = ""
                    post.image_note = ""
                    dirty = True

                # -- approval flow --
                if approval_mode and post.approval_state != "approved":
                    sent_at = parse_iso(post.approval_sent_at)
                    expired = bool(sent_at) and (now - sent_at) > approval_timeout
                    if post.approval_state == "pending" and not expired:
                        log.debug("[approval] %s waiting for /ok", post.id)
                        continue
                    if post.approval_state == "pending" and expired:
                        if approval_timeout_action == "skip":
                            log.info("[approval] %s timeout; skipping", post.id)
                            queue.mark_skipped(post.id, "approval timeout (no /ok)")
                            state.bump("skipped")
                            dirty = True
                            continue
                        log.info("[approval] %s timeout; publishing without /ok", post.id)
                        post.approval_state = "approved"
                        dirty = True
                    else:
                        # First time this post needs approval: send preview and wait.
                        _mark_approval_notified(
                            cfg, state, queue, client, post, now=now, dry_run=dry_run,
                        )
                        dirty = True
                        continue

                scheduled = parse_iso(post.scheduled_at)
                if not scheduled:
                    queue.mark_skipped(post.id, "missing scheduled_at")
                    state.bump("skipped")
                    dirty = True
                    continue
                if (now - scheduled) > max_delay:
                    log.warning("Skipping stale post %s (scheduled %s)", post.id, post.scheduled_at)
                    queue.mark_skipped(post.id, "stale: older than max_delay_hours")
                    state.bump("skipped")
                    dirty = True
                    continue
                fresh.append(post)

            if not fresh:
                log.info(
                    "Nothing fresh to publish (due=%d; waiting/approval/stale handled)",
                    len(due),
                )
            else:
                to_send = fresh[:max_per_run]
                try:
                    for post in to_send:
                        try:
                            message_id = send_post(cfg, client, post)
                        except TelegramFatalError:
                            raise
                        except (TelegramError, RetryableError) as exc:
                            failed += 1
                            attempts = queue.record_failure(post.id, str(exc))
                            state.record_failure(f"publish:{post.id}", str(exc))
                            log.error("Failed to publish %s (attempt %d): %s", post.id, attempts, exc)
                            if attempts >= 3:
                                queue.mark_skipped(post.id, f"failed {attempts} times: {exc}")
                            dirty = True
                            if not dry_run:
                                queue.save()
                                state.save()
                                dirty = False
                            continue

                        queue.mark_published(post.id, message_id)
                        if post.poll and getattr(client, "last_poll_id", None):
                            post.poll_id = str(client.last_poll_id)
                        if not dry_run:
                            # Feed the similarity corpus + weekly entity variety
                            # metrics with what actually went out.
                            state.record_published_history(post)
                        state.bump("published")
                        state.data["last_publish"] = to_iso(utcnow())
                        dirty = True
                        if not dry_run:
                            queue.save()
                            state.save()
                            dirty = False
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
                        dirty = False

    # ------------------------------------------------------------------
    # 3) Daily admin report (default 23:30 local). Runs even if paused or
    #    outside active hours, once per local day.
    # ------------------------------------------------------------------
    if not dry_run and report_due(cfg, state, now_local):
        result = run_daily_report(cfg, state, queue, client, now=now)
        dirty = True
        if result.get("error"):
            log.warning("[report] completed with error: %s", result.get("error"))

    if dirty and not dry_run:
        queue.prune()
        queue.save()
        state.prune()
        state.save()

    log.info(
        "Run finished: sent=%d, due=%d, pending=%d, needs_image=%d",
        sent, len(queue.due(now)), len(queue.pending()), len(queue.needs_image()),
    )
    if failed and not sent and not dry_run:
        notify_admin(
            cfg,
            f"❌ هیچ‌کدام از {failed} پست این اجرا ارسال نشد.\n"
            "لاگ GitHub Actions را بررسی کنید.",
        )
    return 0
