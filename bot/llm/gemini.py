"""Google Gemini free-tier provider (REST, no SDK)."""

from __future__ import annotations

import json
import logging

from bot.config import Config
from bot.errors import LLMError, LLMQuotaExceeded, RetryableError
from bot.llm.base import LLMProvider
from bot.utils import http_post_raw, retry_call

log = logging.getLogger(__name__)

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_ONLY_HIGH"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"},
]


class _ModelUnavailable(LLMError):
    pass


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, cfg: Config, api_key: str) -> None:
        super().__init__(cfg, api_key)
        primary = str(cfg.get("llm.gemini_model", "gemini-2.5-flash"))
        fallbacks = [str(m) for m in cfg.get_list("llm.gemini_model_fallbacks")]
        self.models = []
        for model in [primary] + fallbacks:
            if model and model not in self.models:
                self.models.append(model)
        self.timeout = cfg.get_float("llm.timeout", 60)
        self.attempts = max(1, cfg.get_int("llm.max_retries", 3))
        self.temperature = cfg.get_float("llm.temperature", 0.85)
        self.max_tokens = cfg.get_int("llm.max_output_tokens", 1400)

    def generate(self, system: str, user: str) -> tuple[str, str]:
        last_error: Exception | None = None
        for model in self.models:
            try:
                text = retry_call(
                    lambda m=model: self._call(m, system, user),
                    attempts=self.attempts,
                    label=f"gemini:{model}",
                )
                return text, model
            except _ModelUnavailable as exc:
                log.info("[gemini] model %s unavailable: %s", model, exc)
                last_error = exc
                continue
            except LLMQuotaExceeded:
                raise
            except LLMError as exc:
                last_error = exc
                continue
        raise last_error or LLMError("Gemini request failed")

    def _call(self, model: str, system: str, user: str) -> str:
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
                "responseMimeType": "application/json",
                "topP": 0.95,
            },
            "safetySettings": SAFETY_SETTINGS,
        }
        # Gemini 2.5 enables "thinking" by default, which would eat the output
        # budget and return a truncated/empty JSON answer. Disable it for the
        # models that support the flag; older models reject unknown fields.
        if "2.5" in model:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
        response = http_post_raw(
            f"{API_ROOT}/{model}:generateContent",
            payload,
            headers={"x-goog-api-key": self.api_key},
            timeout=self.timeout,
        )

        if response.status_code == 404:
            raise _ModelUnavailable(f"HTTP 404 for {model}: {self._error_message(response)}")
        if response.status_code == 429:
            self._raise_quota_or_retry(response)
        if response.status_code in (400, 401, 403):
            raise LLMError(f"Gemini HTTP {response.status_code}: {self._error_message(response)}")
        if response.status_code >= 500:
            raise RetryableError(f"Gemini HTTP {response.status_code}")

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMError("Gemini returned non-JSON response") from exc

        candidates = data.get("candidates") or []
        if not candidates:
            feedback = data.get("promptFeedback") or {}
            reason = feedback.get("blockReason") or "no candidates"
            raise LLMError(f"Gemini produced no candidates ({reason})")

        candidate = candidates[0]
        finish = str(candidate.get("finishReason") or "")
        if finish in ("SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT"):
            raise LLMError(f"Gemini blocked the answer ({finish})")
        if finish == "MAX_TOKENS":
            raise LLMError("Gemini answer was truncated (MAX_TOKENS)")

        parts = (candidate.get("content") or {}).get("parts") or []
        text = "".join(str(part.get("text") or "") for part in parts).strip()
        if not text:
            raise LLMError("Gemini returned an empty answer")
        return text

    def _raise_quota_or_retry(self, response) -> None:
        message = self._error_message(response)
        try:
            payload_text = json.dumps(response.json())
        except ValueError:
            payload_text = message
        if "PerDay" in payload_text or "per day" in message.lower() or "daily" in message.lower():
            raise LLMQuotaExceeded(f"Gemini daily quota exhausted: {message}")
        retry_after = None
        header = response.headers.get("Retry-After")
        if header:
            try:
                retry_after = float(header)
            except ValueError:
                pass
        raise RetryableError(f"Gemini rate limited: {message}", retry_after=retry_after)

    @staticmethod
    def _error_message(response) -> str:
        try:
            payload = response.json()
            return str(payload.get("error", {}).get("message") or payload)[:300]
        except ValueError:
            return response.text[:300]
