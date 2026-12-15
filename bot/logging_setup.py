"""Logging setup with secret redaction."""

from __future__ import annotations

import logging
import os
import sys

SECRET_ENV_NAMES = (
    "TELEGRAM_BOT_TOKEN",
    "GEMINI_API_KEY",
    "GROQ_API_KEY",
    "REDDIT_CLIENT_SECRET",
    "REDDIT_CLIENT_ID",
)


class _SecretFilter(logging.Filter):
    def __init__(self, secrets: list[str]) -> None:
        super().__init__()
        self.secrets = [s for s in secrets if s and len(s) >= 6]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.secrets:
            return True
        try:
            message = record.getMessage()
        except Exception:
            return True
        for secret in self.secrets:
            if secret in message:
                message = message.replace(secret, "***REDACTED***")
        record.msg = message
        record.args = ()
        return True


def setup_logging(level: str = "INFO", extra_secrets: list[str] | None = None) -> None:
    secrets = [os.environ.get(name, "") for name in SECRET_ENV_NAMES]
    secrets.extend(extra_secrets or [])

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter(
            fmt="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    handler.addFilter(_SecretFilter(secrets))

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, str(level).upper(), logging.INFO))

    for noisy in ("urllib3", "requests", "feedparser", "praw", "prawcore", "charset_normalizer"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
