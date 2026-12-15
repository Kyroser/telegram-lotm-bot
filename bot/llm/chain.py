"""Provider fallback chain with throttling, caching, priorities and QC."""

from __future__ import annotations

import logging
import time
from typing import Any

from bot.config import Config
from bot.errors import LLMError, LLMQuotaExceeded
from bot.llm.base import GeneratedPost, build_generated, extract_json_object, normalize_spoiler
from bot.llm.facts import FactsBlacklist
from bot.llm.gemini import GeminiProvider
from bot.llm.glossary import Glossary
from bot.llm.groq import GroqProvider
from bot.llm.prompts import (
    QC_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
    build_lore_user_prompt,
    build_plan_user_prompt,
    build_qc_user_prompt,
    build_report_user_prompt,
    build_system_prompt,
    build_user_prompt,
    load_persona,
)
from bot.llm.quota import QuotaManager
from bot.models import QueuePost, RawItem
from bot.state import StateStore
from bot.utils import short_hash, truncate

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
        self.facts = FactsBlacklist.load(cfg.path("facts_blacklist"))
        self.persona = load_persona(cfg)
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
        reserves = {
            "writing": 0,
            "qc": cfg.get_int("llm.qc_min_remaining", 2),
            "planning": cfg.get_int("llm.planning_min_remaining", 1),
            "report": cfg.get_int("llm.report_min_remaining", 2),
        }
        self.quota = QuotaManager(state, {p.name: limit for p in self.providers}, reserves=reserves)

        if not self.providers:
            log.warning(
                "[llm] no provider configured. Only local lore/quiz posts will be produced. "
                "Set GEMINI_API_KEY (or GROQ_API_KEY)."
            )
        else:
            log.info("[llm] providers: %s (daily limit each: %d)", ", ".join(p.name for p in self.providers), limit)

    # ------------------------------------------------------------------
    @property
    def available(self) -> bool:
        return any(self.quota.can_use(p.name, "writing") for p in self.providers)

    def available_for(self, priority: str) -> bool:
        return any(self.quota.can_use(p.name, priority) for p in self.providers)

    def remaining(self) -> int:
        return sum(self.quota.remaining(p.name) for p in self.providers if p.name not in self.quota.exhausted)

    def snapshot(self) -> dict:
        return self.quota.snapshot()

    def system_prompt(self, extra_rules: str = "") -> str:
        facts = "FACTUAL MISTAKES TO AVOID (from data/facts_blacklist.json):\n" + self.facts.as_prompt_lines()
        combined = (extra_rules + "\n\n" + facts).strip() if extra_rules else facts
        return build_system_prompt(self.cfg, self.state, extra_rules=combined)

    # ------------------------------------------------------------------
    def _complete_json(
        self,
        system: str,
        user: str,
        *,
        priority: str,
        label: str,
    ) -> tuple[dict, str, str] | None:
        """Call providers in fallback order. Returns (data, provider, model)."""
        if not self.providers:
            return None
        for provider in self.providers:
            if not self.quota.can_use(provider.name, priority):
                continue
            self._throttle()
            self.quota.consume(provider.name, priority)
            self.state.bump("llm_calls")
            try:
                raw, model = provider.generate(system, user)
                data = extract_json_object(raw)
                return data, provider.name, model
            except LLMQuotaExceeded as exc:
                log.warning("[llm] %s quota exhausted: %s", provider.name, exc)
                self.quota.mark_exhausted(provider.name)
                self.state.record_llm_event("quota_exhausted", str(exc), provider.name)
                continue
            except Exception as exc:
                log.warning("[llm] %s failed for %s: %s", provider.name, label, exc)
                self.state.record_failure(f"llm:{provider.name}", str(exc))
                self.state.record_llm_event("fallback", f"{label}: {exc}", provider.name)
                continue
        return None

    def _flags(self, title: str, body: str) -> list[str]:
        text = f"{title}\n{body}"
        flags = self.facts.find_violations(text)
        unknowns = self.glossary.find_unknown_names(text)
        if unknowns:
            flags.append("unknown_names:" + ", ".join(unknowns))
        return flags

    # ------------------------------------------------------------------
    def generate_post(
        self,
        item: RawItem,
        *,
        notes: list[str] | None = None,
        plan_hint: str = "",
        breaking: bool = False,
    ) -> GeneratedPost | None:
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
        user_prompt = build_user_prompt(
            item, glossary_text, self.max_chars, self.defaults,
            notes=notes, plan_hint=plan_hint, breaking=breaking,
        )
        system_prompt = self.system_prompt()
        result = self._complete_json(
            system_prompt, user_prompt, priority="writing",
            label=f"post:{item.source_id}",
        )
        if result is None:
            return None
        data, provider_name, model = result
        try:
            post = build_generated(
                data,
                defaults=self.defaults,
                max_chars=self.max_chars,
                provider=provider_name,
                model=model,
                spoiler_hint=item.spoiler_hint,
            )
        except LLMError as exc:
            log.warning("[llm] invalid post for %s: %s", item.source_id, exc)
            self.state.record_failure("llm:validation", str(exc))
            return None

        flags = self._flags(post.hook_title, post.body)
        if flags:
            post.extra["flags"] = flags
            log.info("[llm] flags for %s: %s", item.source_id, "; ".join(flags))
        log.info(
            "[llm] %s/%s -> %s (%s, %d chars)",
            provider_name, model, item.source_id, post.spoiler_level, len(post.body),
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
                    "provider": provider_name,
                    "model": model,
                },
                provider_name,
                model,
            )
        return post

    # ------------------------------------------------------------------
    def expand_local_post(
        self,
        post: QueuePost,
        lore_context: str,
        wiki_text: str,
        *,
        notes: list[str] | None = None,
    ) -> GeneratedPost | None:
        """Let the LLM turn a short local draft into a richer story-like post."""
        if not self.available_for("writing"):
            return None
        glossary_terms = self.glossary.select(f"{post.hook_title} {post.body} {wiki_text[:1200]}")
        glossary_text = self.glossary.as_prompt_lines(glossary_terms)
        user_prompt = build_lore_user_prompt(
            post,
            lore_context,
            wiki_text,
            glossary_text,
            self.max_chars,
            self.defaults,
            notes=notes,
            lore_depth=self.cfg.get_int("content.lore_depth", 2),
        )
        result = self._complete_json(
            self.system_prompt(), user_prompt, priority="writing",
            label=f"lore:{post.id}",
        )
        if result is None:
            return None
        data, provider_name, model = result
        try:
            generated = build_generated(
                data,
                defaults=self.defaults,
                max_chars=self.max_chars,
                provider=provider_name,
                model=model,
                spoiler_hint=post.spoiler_level,
            )
        except LLMError as exc:
            log.warning("[llm] lore expansion rejected for %s: %s", post.id, exc)
            self.state.record_failure("llm:lore_expand", str(exc))
            return None
        flags = self._flags(generated.hook_title, generated.body)
        if flags:
            generated.extra["flags"] = flags
            log.info("[llm] flags for %s: %s", post.id, "; ".join(flags))
        log.info(
            "[llm] expanded local post %s with %s/%s (%d chars)",
            post.id, provider_name, model, len(generated.body),
        )
        return generated

    # ------------------------------------------------------------------
    def qc_post(self, post: QueuePost) -> dict[str, Any]:
        """Optional second LLM pass. Skips cleanly when disabled or quota is low."""
        if not self.cfg.get_bool("llm.qc_enabled", True):
            return {"approved": True, "skipped": "disabled"}
        if not self.available_for("qc"):
            log.info("[llm] QC skipped for %s: quota low or no provider", post.id)
            return {"approved": True, "skipped": "quota_low"}
        glossary_text = self.glossary.as_prompt_lines(self.glossary.select(f"{post.hook_title} {post.body}"))
        flags = self._flags(post.hook_title, post.body)
        user_prompt = build_qc_user_prompt(
            post, glossary_text, flags, self.facts.as_prompt_lines(), self.persona,
        )
        result = self._complete_json(
            QC_SYSTEM_PROMPT, user_prompt, priority="qc", label=f"qc:{post.id}",
        )
        if result is None:
            return {"approved": True, "skipped": "no_provider"}
        data, provider_name, model = result
        try:
            score = float(data.get("score", 10))
        except (TypeError, ValueError):
            score = 10.0
        issues = data.get("issues") if isinstance(data.get("issues"), list) else []
        min_score = self.cfg.get_float("llm.qc_min_score", 7)
        if data.get("spoiler_ok") is False:
            issues = list(issues) + ["spoiler safety check failed"]
            score = min(score, max(0.0, min_score - 1))
        rewrite = data.get("rewrite") if isinstance(data.get("rewrite"), dict) else None
        if score >= min_score:
            self.state.bump("qc_passed")
            log.info("[llm] QC passed %s score=%.1f (%s/%s)", post.id, score, provider_name, model)
            return {"approved": True, "score": score, "issues": issues, "provider": provider_name, "model": model}
        if rewrite and self.cfg.get_bool("llm.qc_rewrite", True):
            try:
                fixed = build_generated(
                    rewrite,
                    defaults=self.defaults,
                    max_chars=self.max_chars,
                    provider=provider_name,
                    model=model,
                    spoiler_hint=post.spoiler_level,
                )
                self.state.bump("qc_passed")
                log.info("[llm] QC rewrote %s score=%.1f", post.id, score)
                return {
                    "approved": True, "score": score, "issues": issues, "rewritten": fixed,
                    "provider": provider_name, "model": model,
                }
            except LLMError as exc:
                log.warning("[llm] QC rewrite invalid for %s: %s", post.id, exc)
        self.state.bump("qc_rejected")
        log.warning("[llm] QC rejected %s score=%.1f issues=%s", post.id, score, issues)
        return {"approved": False, "score": score, "issues": issues, "provider": provider_name, "model": model}

    # ------------------------------------------------------------------
    def plan_day(self, *, day: str, target: int, kinds: list[str], base_mix: dict[str, int],
                 notes: list[str], trends: list[str], recent_topics: list[str],
                 yesterday_report: str, feedback_summary: str) -> dict[str, Any] | None:
        if not self.cfg.get_bool("llm.planning_enabled", True):
            return None
        if not self.available_for("planning"):
            log.info("[llm] editorial planning skipped: quota low or no provider")
            return None
        user = build_plan_user_prompt(
            day, target, kinds, base_mix, notes, trends, recent_topics,
            yesterday_report, feedback_summary,
        )
        plan_system = (
            PLAN_SYSTEM_PROMPT
            + "\n\nCHANNEL PERSONA (keep the channel's fan voice in the plan theme/reasoning):\n"
            + self.persona
        )
        result = self._complete_json(plan_system, user, priority="planning", label="editorial_plan")
        if result is None:
            return None
        data, provider_name, model = result
        data["_provider"] = f"{provider_name}:{model}"
        return data

    def report_suggestions(self, facts: str) -> list[str]:
        if not self.available_for("report"):
            log.info("[report] suggestion LLM skipped: quota low or no provider")
            return []
        report_system = (
            REPORT_SYSTEM_PROMPT
            + "\n\nCHANNEL PERSONA (friendly fan-editor voice for the suggestions):\n"
            + self.persona
        )
        result = self._complete_json(
            report_system, build_report_user_prompt(facts),
            priority="report", label="daily_report",
        )
        if result is None:
            return []
        data, _, _ = result
        suggestions = data.get("suggestions")
        if isinstance(suggestions, list):
            return [truncate(str(s).strip(), 220) for s in suggestions if str(s).strip()][:3]
        return []

    # ------------------------------------------------------------------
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
