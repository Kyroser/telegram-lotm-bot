"""Minimal Telegram Bot API client (requests only)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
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
        self.last_poll_id: str | None = None
        self.last_message_id: int | None = None

    # ------------------------------------------------------------------
    @staticmethod
    def _parse_response(method: str, response: requests.Response) -> Any:
        try:
            data = response.json()
        except ValueError as exc:
            raise TelegramError(f"Telegram {method} returned non-JSON") from exc

        if data.get("ok"):
            result = data.get("result")
            return result if result is not None else {}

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

    def _request(self, method: str, payload: dict[str, Any], *, files: dict[str, Any] | None = None) -> Any:
        if self.dry_run:
            log.info("[dry-run] telegram.%s %s", method, self._safe_payload(payload))
            if method == "sendMessage":
                return {"message_id": 0}
            if method in ("sendPhoto", "sendPoll"):
                return {"message_id": 0, "poll": {"id": "dry-run-poll"} if method == "sendPoll" else None}
            if method == "getUpdates":
                return []
            return {}
        if not self.token:
            raise TelegramFatalError("TELEGRAM_BOT_TOKEN is not set")

        url = f"{self.api}/{method}"
        try:
            if files:
                response = requests.post(url, data=payload, files=files, timeout=self.timeout)
            else:
                response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise RetryableError(f"Telegram {method} network error: {exc}") from exc
        result = self._parse_response(method, response)
        if method == "sendMessage" and isinstance(result, dict):
            self.last_message_id = int(result.get("message_id") or 0) or None
        if method == "sendPoll" and isinstance(result, dict):
            self.last_message_id = int(result.get("message_id") or 0) or None
            poll = result.get("poll") if isinstance(result.get("poll"), dict) else {}
            self.last_poll_id = str(poll.get("id") or "") or None
        return result

    @staticmethod
    def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
        safe = dict(payload)
        if "text" in safe:
            safe["text"] = str(safe["text"])[:120] + ("…" if len(str(safe["text"])) > 120 else "")
        if "caption" in safe:
            safe["caption"] = str(safe["caption"])[:80]
        if "photo" in safe and not isinstance(safe["photo"], str):
            safe["photo"] = "<file>"
        return safe

    def _send(self, method: str, payload: dict[str, Any]) -> Any:
        return retry_call(
            lambda: self._request(method, payload),
            attempts=3,
            base_delay=3,
            max_delay=45,
            label=f"telegram:{method}",
        )

    def _send_upload(self, method: str, payload: dict[str, Any], file_path: str) -> Any:
        path = Path(file_path)
        if not path.exists():
            raise TelegramPostError(f"Local photo file not found: {file_path}")

        def call() -> Any:
            with path.open("rb") as handle:
                return self._request(method, payload, files={"photo": (path.name, handle, "application/octet-stream")})

        return retry_call(
            call, attempts=3, base_delay=3, max_delay=45, label=f"telegram:{method}",
        )

    # ------------------------------------------------------------------
    def call(self, method: str, payload: dict[str, Any] | None = None, *, retry: bool = False) -> Any:
        payload = payload or {}
        return self._send(method, payload) if retry else self._request(method, payload)

    def get_updates(
        self,
        offset: int = 0,
        *,
        timeout: int = 0,
        limit: int = 100,
        allowed_updates: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        payload: dict[str, Any] = {
            "offset": max(0, int(offset)),
            "limit": max(1, min(100, int(limit))),
            "timeout": max(0, min(50, int(timeout))),
        }
        if allowed_updates:
            payload["allowed_updates"] = allowed_updates
        result = self._request("getUpdates", payload)
        return result if isinstance(result, list) else []

    def delete_webhook(self) -> bool:
        try:
            result = self._request("deleteWebhook", {"drop_pending_updates": False})
            return bool(result) if not self.dry_run else True
        except Exception as exc:
            log.warning("deleteWebhook failed (continuing with getUpdates): %s", exc)
            return False

    # ------------------------------------------------------------------
    def send_message(
        self,
        chat_id: str | None,
        text: str,
        *,
        disable_preview: bool | None = None,
        silent: bool | None = None,
        limit: int = DEFAULT_LIMIT,
        reply_to: int | None = None,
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
            if reply_to and index == 0:
                payload["reply_to_message_id"] = int(reply_to)
                payload["allow_sending_without_reply"] = True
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
            message_id = result.get("message_id") if isinstance(result, dict) else None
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
        photo_path: str | None = None,
        photo_file_id: str | None = None,
        reply_to: int | None = None,
    ) -> int | None:
        chat_id = chat_id or self.channel_id
        if not chat_id:
            if self.dry_run:
                chat_id = "dry-run"
            else:
                raise TelegramFatalError("No chat id configured")
        if not photo_url and not photo_path and not photo_file_id:
            raise TelegramPostError("Empty photo")
        if len(caption) > 1024:
            raise TelegramPostError(f"Caption too long for a photo ({len(caption)} chars)")
        if len(caption) > caption_limit:
            raise TelegramPostError("Caption exceeds configured photo limit")
        if silent is None:
            silent = self.silent

        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "caption": caption[:1024],
            "parse_mode": "HTML",
            "disable_notification": bool(silent),
            "protect_content": self.protect,
        }
        if reply_to:
            payload["reply_to_message_id"] = int(reply_to)
            payload["allow_sending_without_reply"] = True

        if photo_path:
            result = self._send_upload("sendPhoto", payload, photo_path)
        else:
            payload["photo"] = photo_file_id or photo_url
            result = self._send("sendPhoto", payload)
        message_id = result.get("message_id") if isinstance(result, dict) else None
        return int(message_id) if message_id else (0 if self.dry_run else None)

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

        poll_type = str(poll.get("type") or "quiz").strip().lower()
        if poll_type not in ("quiz", "regular"):
            poll_type = "quiz"

        payload: dict[str, Any] = {
            "chat_id": chat_id,
            "question": question,
            "options": json.dumps([{"text": option} for option in options], ensure_ascii=False),
            "is_anonymous": True,
            "type": poll_type,
            "disable_notification": bool(self.silent),
            "protect_content": self.protect,
        }
        if poll_type == "quiz":
            correct = int(poll.get("correct_option_id") or 0)
            if correct < 0 or correct >= len(options):
                correct = 0
            payload["correct_option_id"] = correct
            explanation = str(poll.get("explanation") or "").strip()[:200]
            if explanation:
                payload["explanation"] = escape_html(explanation)
                payload["explanation_parse_mode"] = "HTML"

        self.last_poll_id = None
        result = self._send("sendPoll", payload)
        message_id = result.get("message_id") if isinstance(result, dict) else None
        poll_obj = result.get("poll") if isinstance(result, dict) else None
        if isinstance(poll_obj, dict) and poll_obj.get("id"):
            self.last_poll_id = str(poll_obj["id"])
        return int(message_id) if message_id else (0 if self.dry_run else None)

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
            "channel_username": chat.get("username") or "",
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
