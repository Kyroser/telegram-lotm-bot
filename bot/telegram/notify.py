"""Admin notifications (best effort, never fatal)."""

from __future__ import annotations

import logging

from bot.config import Config
from bot.telegram.client import TelegramClient

log = logging.getLogger(__name__)


def notify_admin(cfg: Config, text: str, dry_run: bool = False) -> bool:
    if dry_run:
        log.info("[dry-run] admin alert: %s", text[:200])
        return False
    if not cfg.get_bool("telegram.admin_notify", True):
        return False
    if not cfg.admin_chat_id or not cfg.telegram_token:
        log.warning("Admin alert skipped: TELEGRAM_ADMIN_CHAT_ID or token missing")
        return False
    try:
        client = TelegramClient(cfg, dry_run=False)
        return client.send_admin_alert(text)
    except Exception as exc:
        log.error("Admin alert failed: %s", exc)
        return False
