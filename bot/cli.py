"""Command line interface.

python -m bot collect --dry-run
python -m bot publish --dry-run
python -m bot status
python -m bot test-telegram
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from bot.collect import print_previews, run_collect
from bot.config import Config, load_config
from bot.errors import ConfigError, TelegramFatalError
from bot.logging_setup import setup_logging
from bot.publish import run_publish
from bot.report import run_daily_report
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.notify import notify_admin
from bot.utils import utcnow

log = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", default=None, help="path to config.yaml")

    parser = argparse.ArgumentParser(prog="bot", description="LotM Telegram channel automation")
    parser.add_argument("--config", default=None, help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect", parents=[common], help="build the daily queue")
    collect.add_argument("--dry-run", action="store_true", help="print posts, do not save/send")
    collect.add_argument("--limit", type=int, default=None, help="override posts_per_day")
    collect.add_argument("--force", action="store_true", help="rebuild even if today's queue exists")

    publish = sub.add_parser("publish", parents=[common], help="publish due posts")
    publish.add_argument("--dry-run", action="store_true", help="print posts, do not send")
    publish.add_argument("--limit", type=int, default=None, help="override max_per_run")

    preview = sub.add_parser("preview", parents=[common], help="print pending queue")
    preview.add_argument("--limit", type=int, default=None)

    status = sub.add_parser("status", parents=[common], help="show queue/state summary")

    test = sub.add_parser("test-telegram", parents=[common], help="validate bot + channel, send a test message")
    test.add_argument("--admin", action="store_true", help="send the test to the admin chat instead")
    test.add_argument("--dry-run", action="store_true")

    sub.add_parser("validate", parents=[common], help="validate config and Telegram access")

    alert = sub.add_parser("alert", parents=[common], help="send a message to the admin chat")
    alert.add_argument("message")

    report = sub.add_parser("report", parents=[common], help="build and send today's admin report now")
    report.add_argument("--dry-run", action="store_true", help="save the markdown report only, do not send")

    return parser


def cmd_status(cfg: Config) -> int:
    state = StateStore.load(cfg.path("state"))
    queue = QueueStore.load(cfg.path("queue"))
    pending = queue.pending()
    due = queue.due()
    published = [p for p in queue.posts if p.status == "published"]
    skipped = [p for p in queue.posts if p.status == "skipped"]
    now = utcnow()
    data = {
        "now_utc": now.isoformat(timespec="seconds"),
        "now_local": now.astimezone(cfg.tz).isoformat(timespec="seconds"),
        "channel": cfg.channel_id or "(not set)",
        "queue": {
            "pending": len(pending),
            "needs_image": len(queue.needs_image()),
            "due": len(due),
            "published_history": len(published),
            "skipped_history": len(skipped),
            "next_scheduled": min((p.scheduled_at for p in queue.active()), default=None),
        },
        "paused": state.paused,
        "schema_version": state.data.get("schema_version"),
        "admin_offset": state.get_admin_offset(),
        "notes": state.recent_notes(3),
        "last_report_date": state.data.get("last_report_date"),
        "last_collect": state.data.get("last_collect"),
        "last_publish": state.data.get("last_publish"),
        "stats": state.data.get("stats"),
        "quota_today": state.data.get("quota", {}).get(now.date().isoformat(), {}),
        "trend_terms": state.trend_terms(),
        "sources": {
            name: cfg.get_bool(f"sources.{name}.enabled", False)
            for name in ("reddit", "fandom", "youtube", "news", "twitter", "trends")
        },
        "llm_keys_present": {
            "gemini": bool(cfg.llm_key("gemini")),
            "groq": bool(cfg.llm_key("groq")),
        },
    }
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


def cmd_preview(cfg: Config, limit: int | None) -> int:
    queue = QueueStore.load(cfg.path("queue"))
    posts = sorted(queue.pending(), key=lambda p: p.scheduled_at)
    if limit:
        posts = posts[:limit]
    if not posts:
        print("Queue is empty. Run: python -m bot collect --dry-run")
        return 0
    print_previews(cfg, posts)
    return 0


def cmd_test_telegram(cfg: Config, dry_run: bool, admin: bool) -> int:
    dry = dry_run or cfg.dry_run
    client = TelegramClient(cfg, dry_run=dry)
    info = client.validate_channel()
    if admin:
        chat_id = cfg.admin_chat_id
        if not chat_id:
            log.error("TELEGRAM_ADMIN_CHAT_ID is not set")
            return 2
    else:
        chat_id = cfg.channel_id
    if not chat_id and not dry:
        log.error("Channel id is not configured")
        return 2

    text = (
        "✅ اتصال ربات به کانال برقرار است.\n"
        f"📢 کانال: {info.get('channel_title') or cfg.channel_id}\n"
        "این یک پیام تستی است؛ می‌توانید پاکش کنید."
    )
    message_id = client.send_message(chat_id, text)
    print(json.dumps({**info, "message_id": message_id, "dry_run": dry}, ensure_ascii=False, indent=2))
    return 0


def cmd_validate(cfg: Config) -> int:
    cfg.validate_for_publish(dry_run=cfg.dry_run)
    client = TelegramClient(cfg, dry_run=cfg.dry_run)
    info = client.validate_channel()
    summary = {
        "settings": {
            "approval_mode": cfg.get_bool("admin.approval_mode", False),
            "needs_image_timeout_hours": cfg.get_float("images.needs_image_timeout_hours", 6),
            "needs_image_timeout_action": cfg.get("images.needs_image_timeout_action", "publish_text"),
            "ai_images_enabled": cfg.get_bool("images.ai_enabled", False),
            "lore_depth": cfg.get_int("content.lore_depth", 2),
            "local_expand_with_llm": cfg.get_bool("content.local_expand_with_llm", True),
            "qc_enabled": cfg.get_bool("llm.qc_enabled", True),
            "editorial_enabled": cfg.get_bool("editorial.enabled", True),
            "trending_enabled": cfg.get_bool("trending.enabled", True),
            "report_enabled": cfg.get_bool("report.enabled", True),
            "report_time": cfg.get("report.time", "23:30"),
            "weekly_poll_weekday": cfg.get_int("content.weekly_poll_weekday", 4),
            "mix_sum": sum(int(v) for v in (cfg.get("content.mix", {}) or {}).values() if str(v).isdigit()),
            "posts_per_day": cfg.get_int("schedule.posts_per_day", 20),
            "persona_exists": cfg.path("persona").exists(),
            "facts_blacklist_exists": cfg.path("facts_blacklist").exists(),
            "local_images_dir_exists": (cfg.root / str(cfg.get("images.local_dir", "data/images"))).exists(),
            "reports_dir": str(cfg.path("reports")),
        },
        "telegram": info,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_report(cfg: Config, dry_run: bool) -> int:
    state = StateStore.load(cfg.path("state"))
    queue = QueueStore.load(cfg.path("queue"))
    dry = dry_run or cfg.dry_run
    client = None if dry else TelegramClient(cfg, dry_run=False)
    result = run_daily_report(cfg, state, queue, client, force=True)
    if not dry:
        state.save()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not result.get("error") else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg: Config | None = None
    try:
        cfg = load_config(args.config)
        setup_logging(str(cfg.get("logging.level", "INFO")))

        if args.command == "collect":
            return run_collect(
                cfg,
                dry_run=bool(args.dry_run or cfg.dry_run),
                limit=args.limit,
                force=args.force,
            )
        if args.command == "publish":
            return run_publish(cfg, dry_run=bool(args.dry_run or cfg.dry_run), limit=args.limit)
        if args.command == "preview":
            return cmd_preview(cfg, args.limit)
        if args.command == "status":
            return cmd_status(cfg)
        if args.command == "test-telegram":
            return cmd_test_telegram(cfg, args.dry_run, args.admin)
        if args.command == "validate":
            return cmd_validate(cfg)
        if args.command == "alert":
            client = TelegramClient(cfg, dry_run=cfg.dry_run)
            if not cfg.admin_chat_id:
                log.error("TELEGRAM_ADMIN_CHAT_ID is not set")
                return 2
            ok = client.send_admin_alert(args.message)
            return 0 if ok else 1
        if args.command == "report":
            return cmd_report(cfg, bool(args.dry_run))
        parser.error(f"unknown command {args.command}")
        return 2
    except ConfigError as exc:
        message = f"Configuration error: {exc}"
        print(message, file=sys.stderr)
        logging.getLogger("bot").error(message)
        return 2
    except TelegramFatalError as exc:
        log.error("Telegram fatal error: %s", exc)
        if cfg:
            notify_admin(cfg, f"❌ خطای تلگرام:\n{exc}")
        return 1
    except KeyboardInterrupt:
        log.warning("Interrupted")
        return 130
    except Exception as exc:
        log.exception("Unexpected failure")
        if cfg:
            notify_admin(cfg, f"❌ خطای غیرمنتظره:\n{type(exc).__name__}: {exc}")
        return 1
