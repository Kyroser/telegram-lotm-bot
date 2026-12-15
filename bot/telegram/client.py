"""Minimal Telegram Bot API client (requests only)."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import requests

from bot.config import Config
from bot.errors import (
    RetryableError,
    TelegramError,
    TelegramFatalError,
    TelegramPostError,
)
from bot.telegram.formatting import DEFAULT_LIMIT, split_html
from bot.utils import escape_html, retry_call, strip_html

log = logging.getLogger(__name__)

FATAL_CODES = {401, 403, 404}


class TelegramClient:
    def __init__(self, cfg: Config, dry_run: bool = False) -> None:
        self.cfg = cfg
        self.token = cfg.telegram_token
        self.channel_id = cfg.channel_id
        self.dry_run = dry_run
        self.timeout = 30
        self.api = f"https://api.telegram.org/bot{self.token}" if self.token else ""
        self.silent = cfg.get_bool("telegram.disable_notification", False)
        self.protect = cfg.get_bool("content.protect_content", False)

    # ------------------------------------------------------------------
    def _request(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        if self.dry_run:
            log.info("[dry-run] telegram.%s %s", method, self._safe_payload(payload))
            return {"message_id": 0, "result": "dry-run"}

        if not self.token:
            raise TelegramFatalError("TELEGRAM_BOT_TOKEN is not set")

        url = f"{self.api}/{method}"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise RetryableError(f"Telegram {method} network error: {exc}") from exc

        try:
            data = response.json()
        except ValueError as exc:
            raise TelegramError(f"Telegram {method} returned non-JSON") from exc

        if data.get("ok"):
            return data.get("result") or {}

        code = int(data.get("error_code") or response.status_code or 0)
        description = str(data.get("description") or "unknown error")
        retry_after = data.get("parameters", {}).get("retry_after")
        if code == 429:
            wait = float(retry_after) if retry_after is not None else 5.0
            raise RetryableError(f"Telegram flood limit: {description}", retry_after=wait)
        if code in FATAL_CODES:
            raise TelegramFatalError(
                f"Telegram {method} failed ({code}): {description}. "
                "Check the token, channel id and that the bot is a channel admin."
            )
        raise TelegramPostError(f"Telegram {method} failed ({code}): {description}")

    @staticmethod
    def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
        safe = dict(payload)
        if "text" in safe:
            safe["text"] = str(safe["text"])[:120] + ("…" if len(str(safe["text"])) > 120 else "")
        if "caption" in safe:
            safe["caption"] = str(safe["caption"])[:80]
        return safe

    def _send(self, method: str, payload: dict[str, Any]) -> dict[str, Any]:
        return retry_call(
            lambda: self._request(method, payload),
            attempts=3,
            base_delay=3,
            max_delay=45,
            label=f"telegram:{method}",
        )

    # ------------------------------------------------------------------
    def send_message(
        self,
        chat_id: str | None,
        text: str,
        *,
        disable_preview: bool | None = None,
        silent: bool | None = None,
        limit: int = DEFAULT_LIMIT,
    ) -> int | None:
        chat_id = chat_id or self.channel_id
        if not chat_id:
            if self.dry_run:
                chat_id = "dry-run"
            else:
                raise TelegramFatalError("No chat id configured")
        if disable_preview is None:
            disable_preview = not self.cfg.get_bool("content.link_preview", True)
        if silent is None:
            silent = self.silent

        last_id: int | None = None
        for index, chunk in enumerate(split_html(text, limit)):
            payload: dict[str, Any] = {
                "chat_id": chat_id,
                "text": chunk,
                "parse_mode": "HTML",
                "disable_web_page_preview": bool(disable_preview),
                "disable_notification": bool(silent),
                "protect_content": self.protect,
            }
            try:
                result = self._send("sendMessage", payload)
            except TelegramPostError as exc:
                if "entit" not in str(exc).lower() and "tag" not in str(exc).lower():
                    raise
                log.warning("HTML rejected by Telegram, sending plain text: %s", exc)
                plain = strip_html(chunk)
                payload.pop("parse_mode", None)
                payload["text"] = plain
                result = self._send("sendMessage", payload)
            message_id = result.get("message_id")
            if message_id:
                last_id = int(message_id)
            if index:
                time.sleep(1)
        return last_id

    def send_photo(
        self,
        chat_id: str | None,
        photo_url: str,
        caption: str,
        *,
        silent: bool | None = None,
        caption_limit: int = 950,
    ) -> int | None:
        chat_id = chat_id or self.channel_id
        if not chat_id:
            if self.dry_run:
                chat_id = "dry-run"
            else:
                raise TelegramFatalError("No chat id configured")
        if not photo_url:
            raise TelegramPostError("Empty photo url")
        if len(caption) > 1024:
            raise TelegramPostError(f"Caption too long for a photo ({len(caption)} chars)")
        if len(caption) > caption_limit:
            raise TelegramPostError("Caption exceeds configured photo limit")
        if silent is None:
            silent = self.silent

        payload = {
            "chat_id": chat_id,
            "photo": photo_url,
            "caption": caption[:1024],
            "parse_mode": "HTML",
            "disable_notification": bool(silent),
            "protect_content": self.protect,
        }
        result = self._send("sendPhoto", payload)
        message_id = result.get("message_id")
        return int(message_id) if message_id else None

    def send_poll(self, chat_id: str | None, poll: dict[str, Any]) -> int | None:
        chat_id = chat_id or self.channel_id
        if not chat_id:
            if self.dry_run:
                chat_id = "dry-run"
            else:
                raise TelegramFatalError("No chat id configured")

        question = str(poll.get("question") or "").strip()[:300]
        options = [str(o).strip()[:100] for o in (poll.get("options") or []) if str(o).strip()]
        options = options[:10]
        if len(question) < 3 or len(options) < 2:
            raise TelegramPostError("Invalid poll: need a question and at least 2 options")

        correct = int(poll.get("correct_option_id") or 0)
        if correct < 0 or correct >= len(options):
            correct = 0

        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "question": question,
            "options": json.dumps([{"text": option} for option in options], ensure_ascii=False),
            "is_anonymous": True,
            "type": "quiz",
            "correct_option_id": correct,
            "disable_notification": bool(self.silent),
            "protect_content": self.protect,
        }
        explanation = str(poll.get("explanation") or "").strip()[:200]
        if explanation:
            payload["explanation"] = escape_html(explanation)
            payload["explanation_parse_mode"] = "HTML"

        result = self._send("sendPoll", payload)
        message_id = result.get("message_id")
        return int(message_id) if message_id else None

    # ------------------------------------------------------------------
    def get_me(self) -> dict[str, Any]:
        if self.dry_run:
            return {"id": 0, "username": "dry-run-bot"}
        result = self._send("getMe", {})
        return result if isinstance(result, dict) else {}

    def get_chat(self, chat_id: str | None = None) -> dict[str, Any]:
        chat_id = chat_id or self.channel_id
        if self.dry_run:
            return {"id": 0, "title": "dry-run", "type": "channel"}
        result = self._send("getChat", {"chat_id": chat_id})
        return result if isinstance(result, dict) else {}

    def get_chat_member(self, chat_id: str, user_id: int) -> dict[str, Any]:
        if self.dry_run:
            return {"status": "administrator", "can_post_messages": True}
        result = self._send("getChatMember", {"chat_id": chat_id, "user_id": user_id})
        return result if isinstance(result, dict) else {}

    def validate_channel(self) -> dict[str, Any]:
        if self.dry_run:
            log.info("[dry-run] skipping Telegram channel validation")
            return {"dry_run": True, "chat_id": self.channel_id}

        me = self.get_me()
        bot_id = int(me.get("id") or 0)
        chat = self.get_chat()
        status = ""
        can_post = False
        try:
            member = self.get_chat_member(self.channel_id, bot_id)
            status = str(member.get("status") or "")
            can_post = bool(member.get("can_post_messages")) or status == "creator"
        except TelegramError as exc:
            log.warning("Could not read bot membership: %s", exc)

        info = {
            "bot": me.get("username"),
            "bot_id": bot_id,
            "channel_id": chat.get("id"),
            "channel_title": chat.get("title"),
            "channel_type": chat.get("type"),
            "status": status,
            "can_post": can_post,
        }
        if status not in ("administrator", "creator"):
            raise TelegramFatalError(
                "The bot is not an administrator of the channel. "
                "Add it as an admin with 'Post messages' permission."
            )
        if not can_post and status != "creator":
            log.warning("Bot is admin but 'can_post_messages' is false; posting may fail")
        log.info("Telegram channel OK: %s (id=%s)", info["channel_title"], info["channel_id"])
        return info

    # ------------------------------------------------------------------
    def send_admin_alert(self, text: str) -> bool:
        chat_id = self.cfg.admin_chat_id
        if not chat_id or not self.token:
            return False
        try:
            self.send_message(chat_id, text, disable_preview=True, silent=True)
            return True
        except TelegramError as exc:
            log.error("Admin alert failed: %s", exc)
            return False
