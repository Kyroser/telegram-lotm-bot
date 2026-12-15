"""Provider fallback chain with throttling, caching and validation."""

from __future__ import annotations

import logging
import time

from bot.config import Config
from bot.errors import LLMError, LLMQuotaExceeded
from bot.llm.base import GeneratedPost, build_generated, extract_json_object
from bot.llm.gemini import GeminiProvider
from bot.llm.glossary import Glossary
from bot.llm.groq import GroqProvider
from bot.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from bot.llm.quota import QuotaManager
from bot.models import RawItem
from bot.state import StateStore
from bot.utils import short_hash

log = logging.getLogger(__name__)

PROVIDER_CLASSES = {
    "gemini": GeminiProvider,
    "groq": GroqProvider,
}


class LLMChain:
    def __init__(self, cfg: Config, state: StateStore) -> None:
        self.cfg = cfg
        self.state = state
        self.providers = []
        self.glossary = Glossary.load(cfg.path("glossary"))
        self.defaults = [str(h) for h in cfg.get_list("content.default_hashtags")]
        self.max_chars = cfg.get_int("content.max_text_chars", 900)
        self.cache_enabled = cfg.get_bool("llm.cache", True)
        self.min_gap = max(0.0, cfg.get_float("llm.min_seconds_between_calls", 4))
        self._last_call = 0.0

        primary = str(cfg.get("llm.provider", "gemini")).strip().lower()
        order = [primary] + [str(x).strip().lower() for x in cfg.get_list("llm.fallback")]
        seen: set[str] = set()
        for name in order:
            if not name or name in seen or name == "none":
                continue
            seen.add(name)
            provider_cls = PROVIDER_CLASSES.get(name)
            if not provider_cls:
                log.warning("[llm] unknown provider %r in config", name)
                continue
            api_key = cfg.llm_key(name)
            if not api_key:
                log.info("[llm] %s skipped: no API key in environment", name)
                continue
            self.providers.append(provider_cls(cfg, api_key))

        limit = cfg.get_int("llm.daily_limit", 80)
        self.quota = QuotaManager(state, {p.name: limit for p in self.providers})

        if not self.providers:
            log.warning(
                "[llm] no provider configured. Only local lore/quiz posts will be produced. "
                "Set GEMINI_API_KEY (or GROQ_API_KEY)."
            )
        else:
            log.info("[llm] providers: %s (daily limit each: %d)", ", ".join(p.name for p in self.providers), limit)

    @property
    def available(self) -> bool:
        return any(self.quota.can_use(p.name) for p in self.providers)

    def remaining(self) -> int:
        return sum(self.quota.remaining(p.name) for p in self.providers if p.name not in self.quota.exhausted)

    def snapshot(self) -> dict:
        return self.quota.snapshot()

    def generate_post(self, item: RawItem) -> GeneratedPost | None:
        if not self.available:
            return None

        cache_key = self._cache_key(item)
        if self.cache_enabled:
            cached = self.state.cache_get(cache_key)
            if cached and isinstance(cached.get("data"), dict):
                try:
                    post = build_generated(
                        cached["data"],
                        defaults=self.defaults,
                        max_chars=self.max_chars,
                        provider=str(cached.get("provider") or "cache"),
                        model=str(cached.get("model") or "cache"),
                        spoiler_hint=item.spoiler_hint,
                    )
                    log.info("[llm] cache hit for %s", item.source_id)
                    return post
                except LLMError:
                    pass

        glossary_terms = self.glossary.select(f"{item.title} {item.summary}")
        glossary_text = self.glossary.as_prompt_lines(glossary_terms)
        user_prompt = build_user_prompt(item, glossary_text, self.max_chars, self.defaults)

        for provider in self.providers:
            if not self.quota.can_use(provider.name):
                continue
            self._throttle()
            self.quota.consume(provider.name)
            self.state.bump("llm_calls")
            try:
                raw, model = provider.generate(SYSTEM_PROMPT, user_prompt)
                data = extract_json_object(raw)
                post = build_generated(
                    data,
                    defaults=self.defaults,
                    max_chars=self.max_chars,
                    provider=provider.name,
                    model=model,
                    spoiler_hint=item.spoiler_hint,
                )
            except LLMQuotaExceeded as exc:
                log.warning("[llm] %s quota exhausted: %s", provider.name, exc)
                self.quota.mark_exhausted(provider.name)
                continue
            except Exception as exc:
                log.warning("[llm] %s failed for %s: %s", provider.name, item.source_id, exc)
                self.state.record_failure(f"llm:{provider.name}", str(exc))
                continue

            log.info(
                "[llm] %s/%s -> %s (%s, %d chars)",
                provider.name, model, item.source_id, post.spoiler_level, len(post.body),
            )
            if self.cache_enabled:
                self.state.cache_set(
                    cache_key,
                    {
                        "data": {
                            "hook_title": post.hook_title,
                            "body": post.body,
                            "spoiler_level": post.spoiler_level,
                            "spoiler_reason": post.spoiler_reason,
                            "hashtags": post.hashtags,
                        },
                        "provider": provider.name,
                        "model": model,
                    },
                    provider.name,
                    model,
                )
            return post
        return None

    def _cache_key(self, item: RawItem) -> str:
        return short_hash(
            "llm",
            item.source,
            item.source_id,
            item.title,
            item.summary[:300],
            self.max_chars,
            item.spoiler_hint,
            length=32,
        )

    def _throttle(self) -> None:
        if self.min_gap <= 0:
            return
        elapsed = time.monotonic() - self._last_call
        wait = self.min_gap - elapsed
        if wait > 0:
            log.debug("[llm] throttling %.1fs", wait)
            time.sleep(wait)
        self._last_call = time.monotonic()
