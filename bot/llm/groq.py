"""Groq free-tier provider (OpenAI-compatible chat completions)."""

from __future__ import annotations

import logging

from bot.config import Config
from bot.errors import LLMError, LLMQuotaExceeded, RetryableError
from bot.llm.base import LLMProvider
from bot.utils import http_post_raw, retry_call

log = logging.getLogger(__name__)

API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqProvider(LLMProvider):
    name = "groq"

    def __init__(self, cfg: Config, api_key: str) -> None:
        super().__init__(cfg, api_key)
        self.model = str(cfg.get("llm.groq_model", "llama-3.3-70b-versatile"))
        self.timeout = cfg.get_float("llm.timeout", 60)
        self.attempts = max(1, cfg.get_int("llm.max_retries", 3))
        self.temperature = cfg.get_float("llm.temperature", 0.85)
        self.max_tokens = cfg.get_int("llm.max_output_tokens", 1400)

    def generate(self, system: str, user: str) -> tuple[str, str]:
        text = retry_call(
            lambda: self._call(system, user),
            attempts=self.attempts,
            label=f"groq:{self.model}",
        )
        return text, self.model

    def _call(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        response = http_post_raw(
            API_URL,
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )

        if response.status_code == 429:
            message = self._error_message(response)
            lowered = message.lower()
            if "per day" in lowered or "daily" in lowered or "tpd" in lowered:
                raise LLMQuotaExceeded(f"Groq daily quota exhausted: {message}")
            retry_after = None
            header = response.headers.get("Retry-After")
            if header:
                try:
                    retry_after = float(header)
                except ValueError:
                    pass
            raise RetryableError(f"Groq rate limited: {message}", retry_after=retry_after)
        if response.status_code in (400, 401, 403, 404):
            raise LLMError(f"Groq HTTP {response.status_code}: {self._error_message(response)}")
        if response.status_code >= 500:
            raise RetryableError(f"Groq HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Groq returned non-JSON response") from exc

        choices = data.get("choices") or []
        if not choices:
            raise LLMError("Groq returned no choices")
        choice = choices[0]
        if str(choice.get("finish_reason") or "") == "length":
            raise LLMError("Groq answer was truncated (length)")
        message = (choice.get("message") or {}).get("content") or ""
        if not str(message).strip():
            raise LLMError("Groq returned an empty answer")
        return str(message)

    @staticmethod
    def _error_message(response) -> str:
        try:
            payload = response.json()
            return str(payload.get("error", {}).get("message") or payload)[:300]
        except ValueError:
            return response.text[:300]
