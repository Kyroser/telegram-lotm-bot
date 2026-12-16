"""Admin chat bridge: getUpdates, commands, photo replies, approvals, feedback.

GitHub Actions has no always-on server, so every publish run calls getUpdates
once (after deleteWebhook) and processes only messages from the configured
TELEGRAM_ADMIN_CHAT_ID. The persisted offset in state.json prevents replays.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from bot.config import Config
from bot.content.editorial import parse_note_directives
from bot.errors import TelegramError
from bot.models import KIND_LABELS_FA, QueuePost
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.formatting import render_post, spoiler_badge
from bot.utils import escape_html, parse_iso, strip_html, to_iso, truncate, utcnow

log = logging.getLogger(__name__)

PHOTO_ID_RE = re.compile(r"#([A-Za-z0-9][A-Za-z0-9_\-]{1,})")

HELP_TEXT = (
    "🃏 دستورهای مدیریتی:\n"
    "/status — وضعیت صف، تعداد پست امروز و مصرف هوش مصنوعی\n"
    "/queue — ۱۰ پست بعدی با نوع، موضوع و زاویه‌ی هر پست\n"
    "/skip ID — حذف پست از صف\n"
    "/now ID — ارسال پست در اجرای بعدی\n"
    "/pause و /resume — توقف/ادامه‌ی ارسال\n"
    "/preview ID — ارسال متن و عکس کامل پست به همین چت\n"
    "/note متن — یادداشت سرمقاله‌ای برای پست‌های فردا\n"
    "مثال‌های /note: «less wiki» یا «کمتر ویکی»، «بیشتر بحث»، «درباره‌ی فلان موضوع ننویس»\n"
    "/ok ID — تأیید پست در حالت approval_mode\n"
    "برای دادن عکس: عکس را با کپشن #ID بفرستید یا روی پیام درخواست عکس ریپلای کنید."
)


def _chat_matches(cfg: Config, chat_id: Any) -> bool:
    admin = str(cfg.admin_chat_id or "").strip()
    if not admin or chat_id is None:
        return False
    return str(chat_id).strip() == admin


def send_admin(cfg: Config, client: TelegramClient, text: str, *, silent: bool = False) -> int | None:
    admin = cfg.admin_chat_id
    if not admin:
        return None
    try:
        return client.send_message(admin, text, disable_preview=True, silent=silent)
    except Exception as exc:
        log.error("Admin message failed: %s", exc)
        return None


def _photo_args(cfg: Config, post: QueuePost) -> tuple[str, str | None, str | None]:
    """Return (url, path, file_id); path is absolute when it exists."""
    path = None
    if post.image_path:
        candidate = Path(post.image_path)
        if not candidate.is_absolute():
            candidate = cfg.root / candidate
        if candidate.exists():
            path = str(candidate)
    return (post.image_url or "", path, post.image_file_id)


def send_post_preview(
    cfg: Config,
    client: TelegramClient,
    chat_id: str,
    post: QueuePost,
    *,
    header: str = "",
    silent: bool = False,
) -> int | None:
    """Send a full post preview (text + image) to a private chat."""
    text = render_post(post, cfg)
    if post.poll:
        question = str(post.poll.get("question") or "")
        options = post.poll.get("options") or []
        poll_type = str(post.poll.get("type") or "quiz")
        poll_text = f"📊 نظرسنجی ({poll_type}): {question}\n" + "\n".join(
            f"{i + 1}. {o}" for i, o in enumerate(options)
        )
        full = (header + "\n\n" if header else "") + poll_text
        return client.send_message(chat_id, full, disable_preview=True, silent=silent)

    prefix = (header + "\n\n") if header else ""
    full = prefix + text
    image_url, image_path, file_id = _photo_args(cfg, post)
    can_photo = bool(
        cfg.get_bool("content.allow_photos", True)
        and post.spoiler_level == "none"
        and (image_url or image_path or file_id)
    )
    if can_photo:
        caption_limit = min(1024, cfg.get_int("content.photo_caption_chars", 950))
        if len(full) <= caption_limit:
            try:
                return client.send_photo(
                    chat_id, image_url, full, silent=silent, caption_limit=caption_limit,
                    photo_path=image_path, photo_file_id=file_id,
                )
            except Exception as exc:
                log.warning("Admin preview photo failed for %s: %s", post.id, exc)
        else:
            hook = (header + "\n\n" if header else "") + f"<b>{post.hook_title}</b>"
            if len(hook) > 1024:
                hook = hook[:900] + "…"
            try:
                photo_id = client.send_photo(
                    chat_id, image_url, hook, silent=silent, caption_limit=1024,
                    photo_path=image_path, photo_file_id=file_id,
                )
                return client.send_message(
                    chat_id, text, disable_preview=True, silent=silent, reply_to=photo_id,
                )
            except Exception as exc:
                log.warning("Admin preview split photo failed for %s: %s", post.id, exc)
    try:
        return client.send_message(chat_id, full, disable_preview=True, silent=silent)
    except Exception as exc:
        log.error("Admin preview text failed: %s", exc)
        return None


def notify_image_needed(cfg: Config, state: StateStore, client: TelegramClient, post: QueuePost) -> None:
    if client.dry_run or not cfg.admin_chat_id:
        return
    preview = truncate(strip_html(render_post(post, cfg)), 450)
    text = (
        "🖼 پست بعدی به عکس نیاز دارد\n\n"
        f"🆔 شناسه: <code>{post.id}</code>\n"
        f"📌 عنوان: {post.hook_title}\n\n"
        f"پیش‌نمایش:\n{preview}\n\n"
        "برای دادن عکس: یک عکس با کپشن <code>#" + post.id + "</code> بفرستید "
        "یا روی همین پیام ریپلای کنید و عکس بفرستید."
    )
    try:
        message_id = client.send_message(
            cfg.admin_chat_id, text, disable_preview=True, silent=False,
        )
    except Exception as exc:
        log.warning("Could not notify admin for needs_image %s: %s", post.id, exc)
        return
    post.image_request_message_id = message_id
    if message_id:
        requests = state.data.setdefault("image_requests", {})
        requests[str(message_id)] = post.id


def notify_approval_needed(
    cfg: Config,
    state: StateStore,
    client: TelegramClient,
    post: QueuePost,
    *,
    now: datetime | None = None,
) -> None:
    if client.dry_run or not cfg.admin_chat_id:
        return
    header = (
        "🔎 پست در انتظار تأیید شماست\n"
        f"🆔 شناسه: <code>{post.id}</code>\n"
        "برای انتشار: <code>/ok " + post.id + "</code>\n"
        "برای حذف: <code>/skip " + post.id + "</code>"
    )
    message_id = send_post_preview(cfg, client, cfg.admin_chat_id, post, header=header)
    post.approval_state = "pending"
    post.approval_sent_at = to_iso(now or utcnow())
    if message_id:
        state.data.setdefault("approvals", {})[post.id] = {
            "message_id": message_id,
            "sent_at": post.approval_sent_at,
        }


def _find_post(queue: QueueStore, raw_id: str) -> QueuePost | None:
    post_id = (raw_id or "").strip().strip("<>").strip()
    post = queue.find(post_id)
    if post:
        return post
    lowered = post_id.lower()
    for candidate in queue.posts:
        if candidate.id.lower() == lowered:
            return candidate
    return None


def _post_by_message_id(queue: QueueStore, message_id: Any) -> QueuePost | None:
    try:
        wanted = int(message_id)
    except (TypeError, ValueError):
        return None
    for post in queue.posts:
        if post.message_id is not None and int(post.message_id) == wanted:
            return post
    return None


def _post_by_poll_id(queue: QueueStore, poll_id: str | None) -> QueuePost | None:
    if not poll_id:
        return None
    for post in queue.posts:
        if post.poll_id and post.poll_id == str(poll_id):
            return post
    return None


def _record_reaction(state: StateStore, queue: QueueStore, message_id: Any, reactions: list[Any]) -> None:
    post = _post_by_message_id(queue, message_id)
    if not post:
        return
    total = 0
    for item in reactions or []:
        if isinstance(item, dict):
            try:
                total += int(item.get("total_count") or item.get("count") or 0)
            except (TypeError, ValueError):
                pass
    state.record_feedback(post.id, post.kind, post.topic_key, "reactions", float(total))
    log.info("[feedback] reactions=%d for %s", total, post.id)


def _handle_photo(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient,
    message: dict[str, Any],
) -> None:
    photos = message.get("photo") or []
    if not photos:
        return
    largest = photos[-1]
    file_id = str(largest.get("file_id") or "")
    if not file_id:
        send_admin(cfg, client, "❌ عکس قابل خواندن نبود؛ دوباره تلاش کنید.")
        return
    caption = str(message.get("caption") or "")
    post: QueuePost | None = None
    match = PHOTO_ID_RE.search(caption)
    if match:
        post = _find_post(queue, match.group(1))
    if post is None:
        reply = message.get("reply_to_message") or {}
        reply_id = reply.get("message_id")
        if reply_id is not None:
            post_id = (state.data.get("image_requests") or {}).get(str(reply_id))
            if post_id:
                post = queue.find(str(post_id))
            if post is None:
                # Also allow replying to an approval preview message.
                for candidate_id, entry in (state.data.get("approvals") or {}).items():
                    if isinstance(entry, dict) and str(entry.get("message_id")) == str(reply_id):
                        post = queue.find(str(candidate_id))
                        break
    if post is None:
        send_admin(
            cfg, client,
            "❌ پستی با این شناسه پیدا نشد. کپشن را به شکل <code>#POST_ID</code> بفرستید "
            "یا روی پیام درخواست عکس ریپلای کنید.",
        )
        return
    queue.attach_admin_photo(post.id, file_id)
    send_admin(
        cfg, client,
        f"✅ عکس به پست <code>{post.id}</code> متصل شد.\n"
        f"عنوان: {post.hook_title}\n"
        "در اجرای بعدی publish می‌شود.",
    )
    log.info("[admin] attached photo to %s", post.id)


def _handle_command(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient,
    command: str,
    args: str,
    now: datetime,
) -> None:
    command = command.lower()
    if command in ("/start", "/help"):
        send_admin(cfg, client, HELP_TEXT)
        return
    if command == "/status":
        active = queue.active()
        pending = queue.pending()
        needs = queue.needs_image()
        next_at = min((p.scheduled_at for p in active), default="—")
        today_local = now.astimezone(cfg.tz).date().isoformat()
        published_today = 0
        for p in queue.posts:
            if p.status == "published" and p.published_at:
                stamp = parse_iso(p.published_at)
                if stamp and stamp.astimezone(cfg.tz).date().isoformat() == today_local:
                    published_today += 1
        quota = state.data.get("quota", {}).get(utcnow().date().isoformat(), {})
        quota_text = ", ".join(f"{k}={v}" for k, v in quota.items()) or "—"
        mode = "روشن" if cfg.get_bool("admin.approval_mode", False) else "خاموش"
        send_admin(
            cfg, client,
            "📊 وضعیت کانال\n"
            f"⏸ توقف ارسال: {'بله' if state.paused else 'خیر'}\n"
            f"✅ تأیید قبل از انتشار: {mode}\n"
            f"📦 صف فعال: {len(active)} (pending={len(pending)}, needs_image={len(needs)})\n"
            f"⏭ پست بعدی: {next_at}\n"
            f"📤 منتشرشده‌ی امروز: {published_today}\n"
            f"🤖 مصرف هوش مصنوعی امروز: {quota_text}",
        )
        return
    if command == "/queue":
        active = sorted(queue.active(), key=lambda p: (not p.breaking, p.scheduled_at or ""))[:10]
        if not active:
            send_admin(cfg, client, "📭 صف خالی است.")
            return
        lines = ["🗂 ۱۰ پست بعدی صف (نوع | موضوع | زاویه):"]
        for post in active:
            stamp = parse_iso(post.scheduled_at)
            local = stamp.astimezone(cfg.tz).strftime("%m-%d %H:%M") if stamp else "?"
            marker = "🔥 " if post.breaking else ""
            status = "🖼" if post.status == "needs_image" else ""
            label = KIND_LABELS_FA.get(post.kind, post.format_label or post.kind)
            entity = escape_html(truncate(post.entity or "—", 40))
            angle = escape_html(truncate(post.angle_text or "—", 90))
            title = escape_html(truncate(post.hook_title, 100))
            lines.append(
                f"{marker}<code>{post.id}</code> | {local} | {escape_html(label)} {status}\n"
                f"   📍 موضوع: {entity} | 🎯 زاویه: {angle}\n"
                f"   {title}"
            )
        send_admin(cfg, client, "\n".join(lines)[:3900])
        return
    if command in ("/skip", "/now", "/preview", "/ok"):
        post_id = args.strip().split()[0] if args.strip() else ""
        if not post_id:
            send_admin(cfg, client, f"استفاده: <code>{command} POST_ID</code>")
            return
        post = _find_post(queue, post_id)
        if not post:
            send_admin(cfg, client, f"❌ پستی با شناسه <code>{post_id}</code> پیدا نشد.")
            return
        if command == "/skip":
            if post.status == "published":
                send_admin(cfg, client, "این پست قبلاً منتشر شده است.")
                return
            queue.mark_skipped(post.id, "admin skip")
            state.bump("skipped")
            send_admin(cfg, client, f"🗑 پست <code>{post.id}</code> از صف حذف شد.")
        elif command == "/now":
            if post.status == "published":
                send_admin(cfg, client, "این پست قبلاً منتشر شده است.")
                return
            post.scheduled_at = to_iso(now)
            post.breaking = True
            post.status = "pending"
            post.needs_image_since = None
            post.approval_state = "approved"
            send_admin(
                cfg, client,
                f"⚡ پست <code>{post.id}</code> در اجرای بعدی publish ارسال می‌شود.",
            )
        elif command == "/preview":
            send_post_preview(
                cfg, client, cfg.admin_chat_id, post,
                header=f"👁 پیش‌نمایش پست\n🆔 <code>{post.id}</code>\nوضعیت: {post.status}",
            )
        elif command == "/ok":
            post.approval_state = "approved"
            if post.status == "needs_image" and post.has_image:
                post.status = "pending"
            send_admin(
                cfg, client,
                f"✅ پست <code>{post.id}</code> تأیید شد و در اجرای بعدی منتشر می‌شود.",
            )
        return
    if command in ("/pause", "/resume"):
        paused = command == "/pause"
        state.set_paused(paused)
        if paused:
            text = (
                "⏸ ارسال پست‌ها متوقف شد. با /resume ادامه دهید. "
                "دستورها و گزارش روزانه همچنان پردازش می‌شوند."
            )
        else:
            text = "▶️ ارسال پست‌ها از سر گرفته شد."
        send_admin(cfg, client, text)
        return
    if command == "/note":
        text = args.strip()
        if not text:
            send_admin(cfg, client, "استفاده: <code>/note متن یادداشت</code>")
            return
        state.add_note(text, limit=cfg.get_int("admin.notes_limit", 10))
        directives = parse_note_directives([text])
        effects: list[str] = []
        if directives.get("less"):
            effects.append(
                "کمتر: " + "، ".join(
                    KIND_LABELS_FA.get(k, k) for k in sorted(directives["less"])
                )
            )
        if directives.get("more"):
            effects.append(
                "بیشتر: " + "، ".join(
                    KIND_LABELS_FA.get(k, k) for k in sorted(directives["more"])
                )
            )
        if directives.get("avoid"):
            effects.append(
                "پرهیز از موضوع: " + "، ".join(
                    truncate(str(t), 50) for t in directives["avoid"][:3]
                )
            )
        if effects:
            feedback = "✅ یادداشت ثبت شد و این دستورها در برنامه‌ریزی بعدی اعمال می‌شوند:\n" + "\n".join(
                f"• {escape_html(item)}" for item in effects
            )
        else:
            feedback = (
                "📝 یادداشت ثبت شد و در برنامه‌ریزی/نوشتن پست‌های بعدی لحاظ می‌شود.\n"
                "برای اثر قطعی می‌توانید بنویسید «less wiki» یا «کمتر ویکی» یا «درباره‌ی ... ننویس»."
            )
        send_admin(cfg, client, feedback)
        return
    send_admin(cfg, client, "دستور ناشناخته است.\n\n" + HELP_TEXT)


def handle_update(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient,
    update: dict[str, Any],
    now: datetime | None = None,
) -> None:
    now = now or utcnow()
    if not isinstance(update, dict):
        return

    message = update.get("message") or update.get("edited_message")
    if isinstance(message, dict):
        chat_id = (message.get("chat") or {}).get("id")
        if not _chat_matches(cfg, chat_id):
            log.debug("[admin] ignored message from non-admin chat %s", chat_id)
            return
        if message.get("photo"):
            _handle_photo(cfg, state, queue, client, message)
            return
        text = str(message.get("text") or "").strip()
        if not text.startswith("/"):
            return
        parts = text.split(None, 1)
        command = parts[0].split("@", 1)[0]
        args = parts[1] if len(parts) > 1 else ""
        _handle_command(cfg, state, queue, client, command, args, now)
        return

    # Feedback updates do not come from the admin chat; match message/poll ids.
    reaction_count = update.get("message_reaction_count")
    if isinstance(reaction_count, dict) and cfg.get_bool("feedback.enabled", True):
        _record_reaction(state, queue, reaction_count.get("message_id"), reaction_count.get("reactions") or [])
        return

    reaction = update.get("message_reaction")
    if isinstance(reaction, dict) and cfg.get_bool("feedback.enabled", True):
        post = _post_by_message_id(queue, reaction.get("message_id"))
        if post:
            count = len(reaction.get("new_reaction") or [])
            state.record_feedback(post.id, post.kind, post.topic_key, "reactions", float(count))
        return

    if isinstance(update.get("poll"), dict) and cfg.get_bool("feedback.enabled", True):
        poll = update["poll"]
        poll_id = str(poll.get("id") or "")
        post = _post_by_poll_id(queue, poll_id)
        if post:
            total = 0
            for option in poll.get("options") or []:
                if isinstance(option, dict):
                    try:
                        total += int(option.get("voter_count") or 0)
                    except (TypeError, ValueError):
                        pass
            state.record_feedback(post.id, post.kind, post.topic_key, "poll_votes", float(total))
            log.info("[feedback] poll_votes=%d for %s", total, post.id)
        return

    if isinstance(update.get("poll_answer"), dict) and cfg.get_bool("feedback.enabled", True):
        answer = update["poll_answer"]
        post = _post_by_poll_id(queue, str(answer.get("poll_id") or ""))
        if post:
            # Channel anonymous polls often expose totals via the `poll` update;
            # poll_answer just confirms participation when available.
            state.record_feedback(post.id, post.kind, post.topic_key, "poll_answers", 1.0)
        return


def process_admin_updates(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    client: TelegramClient,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    stats = {"updates": 0, "processed": 0, "offset": state.get_admin_offset()}
    if client.dry_run or not cfg.get_bool("admin.enabled", True):
        return stats
    if not cfg.admin_chat_id:
        log.info("[admin] TELEGRAM_ADMIN_CHAT_ID is empty; skipping getUpdates")
        return stats
    if not cfg.telegram_token:
        log.warning("[admin] TELEGRAM_BOT_TOKEN is empty; skipping getUpdates")
        return stats

    # A webhook would hide getUpdates updates, so clear it once per run (cheap).
    client.delete_webhook()
    offset = state.get_admin_offset()
    limit = cfg.get_int("admin.get_updates_limit", 100)
    try:
        updates = client.get_updates(
            offset=offset,
            timeout=0,
            limit=limit,
            allowed_updates=[
                "message", "edited_message", "message_reaction", "message_reaction_count",
                "poll", "poll_answer",
            ],
        )
    except Exception as exc:
        log.warning("[admin] getUpdates failed: %s", exc)
        return stats

    stats["updates"] = len(updates)
    max_offset = offset
    for update in updates:
        if not isinstance(update, dict):
            continue
        update_id = update.get("update_id")
        try:
            handle_update(cfg, state, queue, client, update, now=now)
            stats["processed"] += 1
        except Exception as exc:
            log.warning("[admin] failed to process update %s: %s", update_id, exc)
            state.record_failure("admin:update", str(exc))
        finally:
            if isinstance(update_id, int):
                max_offset = max(max_offset, update_id + 1)
    state.set_admin_offset(max_offset)
    stats["offset"] = max_offset
    if updates:
        log.info("[admin] processed %d/%d updates, offset=%d", stats["processed"], len(updates), max_offset)
    return stats
