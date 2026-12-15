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
        "max_text_chars": 900,
        "photo_caption_chars": 950,
        "max_novel_spoilers_per_day": 5,
        "wrap_anime_spoilers": True,
        "default_hashtags": ["#لرد_آو_د_میستریز"],
        "mix": {
            "news": 4, "discussion": 3, "meme_art": 2, "video": 2, "wiki": 2,
            "lore_pathway": 2, "lore_character": 2, "trivia": 2, "quiz": 1,
        },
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

    def validate_for_publish(self, *, dry_run: bool = False) -> None:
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
