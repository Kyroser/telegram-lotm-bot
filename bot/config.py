"""config.yaml loading, ${ENV} expansion and typed accessors."""

from __future__ import annotations

import copy
import logging
import os
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml

from bot.errors import ConfigError

log = logging.getLogger(__name__)

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

DEFAULTS: dict[str, Any] = {
    "channel": {"id": "", "timezone": "Asia/Tehran", "language": "fa", "signature": ""},
    "schedule": {
        "posts_per_day": 20,
        "max_per_run": 2,
        "active_hours": {"start": 9, "end": 23},
        "grace_minutes": 60,
        "min_gap_minutes": 30,
        "jitter_minutes": 5,
        "max_delay_hours": 8,
        "strict_active_hours": True,
    },
    "content": {
        "allow_photos": True,
        "link_preview": True,
        "protect_content": False,
        "max_text_chars": 1200,
        "photo_caption_chars": 950,
        "max_novel_spoilers_per_day": 5,
        "wrap_anime_spoilers": True,
        "default_hashtags": ["#لرد_آو_د_میستریز"],
        "lore_depth": 2,
        "local_min_chars": 800,
        "local_max_chars": 1400,
        "local_expand_with_llm": True,
        "local_expand_limit": 6,
        "weekly_poll_weekday": 4,
        "mix": {
            "news": 3, "discussion": 2, "meme_art": 1, "video": 1, "wiki": 1,
            "lore_pathway": 2, "lore_character": 2, "trivia": 2, "quiz": 1,
            "if_liked": 1, "top5": 1, "this_day": 1, "mini_theory": 1,
            "versus": 1, "sequence_ladder": 0, "poll": 0,
        },
    },
    "images": {
        "required_kinds": [
            "news", "meme_art", "video", "wiki", "lore_pathway", "lore_character",
            "if_liked", "top5", "this_day", "mini_theory", "versus", "sequence_ladder",
        ],
        "max_size_mb": 8,
        "timeout": 12,
        "validate_urls": True,
        "local_dir": "data/images",
        "local_map": "data/images/images.json",
        "ai_enabled": False,
        "ai_service": "pollinations",
        "ai_width": 1024,
        "ai_height": 1024,
        "ai_timeout": 25,
        "needs_image_timeout_hours": 6,
        "needs_image_timeout_action": "publish_text",
        "skip_spoiler_images": True,
        "skip_nsfw": True,
    },
    "admin": {
        "enabled": True,
        "get_updates_limit": 100,
        "notes_limit": 10,
        "approval_mode": False,
        "approval_timeout_hours": 6,
        "approval_timeout_action": "publish",
    },
    "feedback": {"enabled": True},
    "editorial": {
        "enabled": True,
        "history_days": 7,
        "cooldown_days": 7,
        "recent_openings": 10,
        "learn_from_feedback": True,
        "feedback_strength": 0.25,
        "previous_report_path": "data/reports",
    },
    "trending": {
        "enabled": True,
        "min_mentions": 3,
        "breaking_enabled": True,
        "breaking_min_score": 7.0,
        "max_breaking_per_day": 2,
        "velocity_window_hours": 12,
    },
    "report": {
        "enabled": True,
        "time": "23:30",
        "keep_days": 14,
    },
    "sources": {},
    "keywords": {"strong": [], "weak": [], "negative": []},
    "llm": {
        "provider": "gemini",
        "fallback": ["groq"],
        "gemini_model": "gemini-2.5-flash",
        "gemini_model_fallbacks": ["gemini-2.0-flash"],
        "groq_model": "llama-3.3-70b-versatile",
        "temperature": 0.85,
        "max_output_tokens": 1400,
        "daily_limit": 80,
        "min_seconds_between_calls": 7,
        "max_retries": 3,
        "timeout": 60,
        "cache": True,
        "qc_enabled": True,
        "qc_min_score": 7,
        "qc_rewrite": True,
        "qc_min_remaining": 2,
        "planning_enabled": True,
        "planning_min_remaining": 1,
        "report_min_remaining": 2,
    },
    "telegram": {
        "admin_notify": True,
        "notify_on_success": False,
        "min_seconds_between_posts": 15,
        "validate_on_collect": True,
        "disable_notification": False,
    },
    "logging": {"level": "INFO"},
    "paths": {
        "state": "data/state.json",
        "queue": "data/queue.json",
        "glossary": "data/glossary.json",
        "lore": "data/lore.json",
        "persona": "data/persona.md",
        "facts_blacklist": "data/facts_blacklist.json",
        "reports": "data/reports",
    },
}


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name, fallback = match.group(1), match.group(2)
            return os.environ.get(name, fallback if fallback is not None else "")

        return _ENV_RE.sub(replace, value)
    if isinstance(value, dict):
        return {k: _expand_env(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v) for v in value]
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def project_root() -> Path:
    env_root = os.environ.get("LOTM_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    return Path(__file__).resolve().parents[1]


class Config:
    def __init__(self, data: dict[str, Any], root: Path) -> None:
        self.data = data
        self.root = root
        self._tz: ZoneInfo | None = None

    # -- generic access ---------------------------------------------------
    def get(self, dotted: str, default: Any = None) -> Any:
        current: Any = self.data
        for part in dotted.split("."):
            if not isinstance(current, dict) or part not in current:
                return default
            current = current[part]
        return default if current is None else current

    def get_int(self, dotted: str, default: int = 0) -> int:
        try:
            return int(self.get(dotted, default))
        except (TypeError, ValueError):
            return default

    def get_float(self, dotted: str, default: float = 0.0) -> float:
        try:
            return float(self.get(dotted, default))
        except (TypeError, ValueError):
            return default

    def get_bool(self, dotted: str, default: bool = False) -> bool:
        value = self.get(dotted, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            return value.strip().lower() in ("1", "true", "yes", "on")
        return bool(value)

    def get_list(self, dotted: str, default: list[Any] | None = None) -> list[Any]:
        value = self.get(dotted, default or [])
        return list(value) if isinstance(value, (list, tuple)) else (default or [])

    # -- convenience ------------------------------------------------------
    @property
    def channel_id(self) -> str:
        return str(self.get("channel.id", "")).strip()

    @property
    def timezone_name(self) -> str:
        return str(self.get("channel.timezone", "Asia/Tehran")).strip() or "Asia/Tehran"

    @property
    def tz(self) -> ZoneInfo:
        if self._tz is None:
            try:
                self._tz = ZoneInfo(self.timezone_name)
            except (ZoneInfoNotFoundError, ValueError):
                log.warning("Unknown timezone %r, falling back to UTC", self.timezone_name)
                self._tz = ZoneInfo("UTC")
        return self._tz

    @property
    def telegram_token(self) -> str:
        return os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()

    @property
    def admin_chat_id(self) -> str:
        env = os.environ.get("TELEGRAM_ADMIN_CHAT_ID", "").strip()
        return env or str(self.get("telegram.admin_chat_id", "")).strip()

    @property
    def dry_run(self) -> bool:
        return os.environ.get("DRY_RUN", "").strip().lower() in ("1", "true", "yes", "on")

    @property
    def is_ci(self) -> bool:
        return os.environ.get("GITHUB_ACTIONS", "").lower() == "true"

    def path(self, name: str) -> Path:
        raw = self.get(f"paths.{name}")
        if not raw:
            raise ConfigError(f"Missing paths.{name} in config.yaml")
        path = Path(str(raw)).expanduser()
        return path if path.is_absolute() else (self.root / path)

    def llm_key(self, provider: str) -> str:
        env_name = {
            "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY",
        }.get(provider, "")
        return os.environ.get(env_name, "").strip() if env_name else ""

    def reddit_credentials(self) -> dict[str, str] | None:
        client_id = os.environ.get("REDDIT_CLIENT_ID", "").strip()
        client_secret = os.environ.get("REDDIT_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            return None
        return {
            "client_id": client_id,
            "client_secret": client_secret,
            "user_agent": os.environ.get("REDDIT_USER_AGENT", "").strip()
            or "linux:lotm-channel-bot:1.0 (by /u/lotm_channel_bot)",
        }

    def validate_config(self) -> None:
        """Validate upgrade settings early (clear Persian-friendly errors)."""
        time_text = str(self.get("report.time", "23:30")).strip()
        if not re.fullmatch(r"([01]?\d|2[0-3]):[0-5]\d", time_text):
            raise ConfigError(f"report.time must be HH:MM (24h), got {time_text!r}")
        for key, allowed in (
            ("images.needs_image_timeout_action", ("publish_text", "skip")),
            ("admin.approval_timeout_action", ("publish", "skip")),
        ):
            value = str(self.get(key, "")).strip().lower()
            if value not in allowed:
                raise ConfigError(f"{key} must be one of {allowed}, got {value!r}")
        weekday = self.get_int("content.weekly_poll_weekday", 4)
        if weekday < 0 or weekday > 6:
            raise ConfigError("content.weekly_poll_weekday must be 0..6 (Monday=0 .. Sunday=6)")
        depth = self.get_int("content.lore_depth", 2)
        if depth < 1 or depth > 3:
            raise ConfigError("content.lore_depth must be 1, 2 or 3")
        caption = self.get_int("content.photo_caption_chars", 950)
        if caption < 100 or caption > 1024:
            raise ConfigError("content.photo_caption_chars must be between 100 and 1024 (Telegram limit)")
        max_text = self.get_int("content.max_text_chars", 1200)
        if max_text < 300 or max_text > 4000:
            raise ConfigError("content.max_text_chars must be between 300 and 4000")
        min_chars = self.get_int("content.local_min_chars", 800)
        max_chars = self.get_int("content.local_max_chars", 1400)
        if min_chars <= 0 or max_chars < min_chars:
            raise ConfigError("content.local_min_chars/local_max_chars must be positive with min <= max")
        for key in ("images.max_size_mb", "images.timeout", "images.ai_timeout",
                    "images.needs_image_timeout_hours", "admin.approval_timeout_hours",
                    "trending.breaking_min_score", "trending.velocity_window_hours",
                    "editorial.feedback_strength"):
            if self.get_float(key, 0) < 0:
                raise ConfigError(f"{key} cannot be negative")
        if self.get_int("schedule.posts_per_day", 20) < 1:
            raise ConfigError("schedule.posts_per_day must be at least 1")
        if self.get_int("llm.qc_min_score", 7) < 0 or self.get_int("llm.qc_min_score", 7) > 10:
            raise ConfigError("llm.qc_min_score must be between 0 and 10")
        mix = self.get("content.mix", {})
        if isinstance(mix, dict):
            for kind, count in mix.items():
                try:
                    if int(count) < 0:
                        raise ConfigError(f"content.mix.{kind} cannot be negative")
                except (TypeError, ValueError):
                    raise ConfigError(f"content.mix.{kind} must be an integer") from None
        state_dir = self.path("persona").parent
        if not state_dir.exists():
            log.warning("Paths directory %s does not exist yet; it will be created as needed", state_dir)

    def validate_for_publish(self, *, dry_run: bool = False) -> None:
        self.validate_config()
        if dry_run:
            return
        if not self.telegram_token:
            raise ConfigError(
                "TELEGRAM_BOT_TOKEN is missing. Add it as a GitHub Secret "
                "(توکن ربات را در Secrets تنظیم کنید)."
            )
        channel = self.channel_id
        if not channel:
            raise ConfigError(
                "channel.id is empty. Set TELEGRAM_CHANNEL_ID or edit config.yaml "
                "(آیدی کانال را تنظیم کنید)."
            )
        if channel.startswith("@"):
            if len(channel) < 5:
                raise ConfigError(f"Invalid channel username: {channel!r}")
        elif not re.fullmatch(r"-?\d{5,}", channel):
            raise ConfigError(
                f"channel.id must be @username or numeric id, got {channel!r}"
            )


def load_config(path: str | Path | None = None) -> Config:
    root = project_root()
    config_path = Path(path or os.environ.get("LOTM_CONFIG") or root / "config.yaml")
    if not config_path.is_absolute():
        config_path = (root / config_path).resolve()
    if not config_path.exists():
        raise ConfigError(f"config.yaml not found at {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {config_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("config.yaml must contain a mapping at the top level")
    merged = _deep_merge(DEFAULTS, raw)
    return Config(_expand_env(merged), root)
