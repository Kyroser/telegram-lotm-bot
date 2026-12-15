"""Typed exceptions used across the pipeline.

Every module raises these instead of bare ``Exception`` so the CLI can decide
whether to retry, skip one item, or abort the whole run.
"""

from __future__ import annotations


class BotError(Exception):
    """Base class for all expected bot errors."""


class ConfigError(BotError):
    """Invalid or missing configuration. Always fatal."""


class FatalError(BotError):
    """Unrecoverable error for the current run."""


class RetryableError(BotError):
    """Transient failure (network, 429, 5xx). Safe to retry."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class SourceError(BotError):
    """One data source failed. The pipeline keeps going."""


class LLMError(BotError):
    """Provider returned an unusable answer."""


class LLMQuotaExceeded(LLMError):
    """Daily / per-minute quota exhausted for a provider."""


class TelegramError(BotError):
    """Base Telegram error."""


class TelegramPostError(TelegramError):
    """A single post failed (bad photo, unparsable HTML...). Skip/retry it."""


class TelegramFatalError(TelegramError):
    """Token, chat id or admin rights are wrong. Abort the run."""
