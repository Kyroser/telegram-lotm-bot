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
from bot.content.diversity import find_banned_phrases, length_target, load_banned_phrases
from bot.llm.prompts import (
    ANGLE_PROPOSAL_SYSTEM_PROMPT,
    EDITOR_SYSTEM_PROMPT,
    QC_SYSTEM_PROMPT,
    PLAN_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
    build_angle_proposal_prompt,
    build_editor_user_prompt,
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
        self.max_chars = cfg.get_int("content.max_text_chars", 1200)
        self.max_hashtags = max(0, min(3, cfg.get_int("content.diversity.max_hashtags", 3)))
        self.banned_phrases = load_banned_phrases(cfg)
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
            "editor": cfg.get_int("llm.editor_min_remaining", 0),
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

    def _bounds(self, length_class: str) -> tuple[int, int]:
        low, high = length_target(self.cfg, length_class or "medium")
        high = min(self.max_chars, max(low, high))
        return int(low), int(high)

    def _build_generated(
        self,
        data: dict[str, Any],
        *,
        provider: str,
        model: str,
        spoiler_hint: str,
        length_class: str,
    ) -> GeneratedPost:
        low, high = self._bounds(length_class)
        return build_generated(
            data,
            defaults=self.defaults,
            max_chars=high,
            provider=provider,
            model=model,
            spoiler_hint=spoiler_hint,
            length_class=length_class,
            hashtag_minimum=0,
            hashtag_maximum=self.max_hashtags,
        )

    def _banned(self, title: str, body: str) -> list[str]:
        if not self.banned_phrases:
            return []
        return find_banned_phrases(f"{title}\n{body}", self.banned_phrases)

    def _log_banned(self, label: str, banned: list[str], provider: str = "") -> None:
        message = f"{label}: {'، '.join(banned[:3])}"
        log.warning("[llm] banned phrase rejected (%s)", message)
        self.state.record_llm_event("banned_phrase", message, provider)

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
        angle_text: str = "",
        template: str = "",
        length_class: str = "medium",
        entity: str = "",
    ) -> GeneratedPost | None:
        if not self.available:
            return None

        length_class = length_class or "medium"
        low, high = self._bounds(length_class)
        cache_key = self._cache_key(item, angle_text=angle_text, template=template,
                                    length_class=length_class)
        if self.cache_enabled:
            cached = self.state.cache_get(cache_key)
            if cached and isinstance(cached.get("data"), dict):
                try:
                    post = self._build_generated(
                        cached["data"],
                        provider=str(cached.get("provider") or "cache"),
                        model=str(cached.get("model") or "cache"),
                        spoiler_hint=item.spoiler_hint,
                        length_class=length_class,
                    )
                    if not self._banned(post.hook_title, post.body):
                        log.info("[llm] cache hit for %s", item.source_id)
                        return post
                    log.info("[llm] cached post for %s has a banned phrase; regenerating", item.source_id)
                except LLMError:
                    pass

        glossary_terms = self.glossary.select(f"{item.title} {item.summary}")
        glossary_text = self.glossary.as_prompt_lines(glossary_terms)
        system_prompt = self.system_prompt()
        post: GeneratedPost | None = None
        provider_name = ""
        model = ""
        for attempt in range(2):
            user_prompt = build_user_prompt(
                item, glossary_text, self.max_chars, self.defaults,
                notes=notes, plan_hint=plan_hint, breaking=breaking,
                angle_text=angle_text, template=template, length_class=length_class,
                length_min=low, length_max=high, entity=entity,
            )
            if attempt:
                user_prompt += (
                    "\nRETRY: The previous draft contained a banned robotic/AI-cliché phrase. "
                    "Write a fresh version with natural human phrasing and no banned phrases.\n"
                )
            result = self._complete_json(
                system_prompt, user_prompt, priority="writing",
                label=f"post:{item.source_id}",
            )
            if result is None:
                return None
            data, provider_name, model = result
            try:
                post = self._build_generated(
                    data,
                    provider=provider_name,
                    model=model,
                    spoiler_hint=item.spoiler_hint,
                    length_class=length_class,
                )
            except LLMError as exc:
                log.warning("[llm] invalid post for %s: %s", item.source_id, exc)
                self.state.record_failure("llm:validation", str(exc))
                return None
            banned = self._banned(post.hook_title, post.body)
            if not banned:
                break
            self._log_banned(f"post:{item.source_id}", banned, provider_name)
            post = None
        if post is None:
            return None

        flags = self._flags(post.hook_title, post.body)
        if flags:
            post.extra["flags"] = flags
            log.info("[llm] flags for %s: %s", item.source_id, "; ".join(flags))
        log.info(
            "[llm] %s/%s -> %s (%s, %s, %d chars)",
            provider_name, model, item.source_id, post.spoiler_level,
            length_class, len(post.body),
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
        length_class = post.length_class or "medium"
        low, high = self._bounds(length_class)
        glossary_terms = self.glossary.select(f"{post.hook_title} {post.body} {wiki_text[:1200]}")
        glossary_text = self.glossary.as_prompt_lines(glossary_terms)
        system_prompt = self.system_prompt()
        generated: GeneratedPost | None = None
        provider_name = ""
        model = ""
        for attempt in range(2):
            user_prompt = build_lore_user_prompt(
                post,
                lore_context,
                wiki_text,
                glossary_text,
                self.max_chars,
                self.defaults,
                notes=notes,
                lore_depth=self.cfg.get_int("content.lore_depth", 2),
                angle_text=post.angle_text,
                template=post.template,
                length_class=length_class,
                length_min=low,
                length_max=high,
                entity=post.entity,
            )
            if attempt:
                user_prompt += (
                    "\nRETRY: The previous draft contained a banned robotic/AI-cliché phrase. "
                    "Write a fresh version with natural human phrasing and no banned phrases.\n"
                )
            result = self._complete_json(
                system_prompt, user_prompt, priority="writing",
                label=f"lore:{post.id}",
            )
            if result is None:
                return None
            data, provider_name, model = result
            try:
                generated = self._build_generated(
                    data,
                    provider=provider_name,
                    model=model,
                    spoiler_hint=post.spoiler_level,
                    length_class=length_class,
                )
            except LLMError as exc:
                log.warning("[llm] lore expansion rejected for %s: %s", post.id, exc)
                self.state.record_failure("llm:lore_expand", str(exc))
                return None
            banned = self._banned(generated.hook_title, generated.body)
            if not banned:
                break
            self._log_banned(f"lore:{post.id}", banned, provider_name)
            generated = None
        if generated is None:
            return None
        flags = self._flags(generated.hook_title, generated.body)
        if flags:
            generated.extra["flags"] = flags
            log.info("[llm] flags for %s: %s", post.id, "; ".join(flags))
        log.info(
            "[llm] expanded local post %s with %s/%s (%s, %d chars)",
            post.id, provider_name, model, length_class, len(generated.body),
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
                fixed = self._build_generated(
                    rewrite,
                    provider=provider_name,
                    model=model,
                    spoiler_hint=post.spoiler_level,
                    length_class=post.length_class or "medium",
                )
                banned = self._banned(fixed.hook_title, fixed.body)
                if banned:
                    self._log_banned(f"qc:{post.id}", banned, provider_name)
                    raise LLMError("QC rewrite contains banned phrase")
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
    def editor_pass(
        self,
        posts: list[QueuePost],
        day: str,
        *,
        notes: list[str] | None = None,
    ) -> dict[str, Any]:
        """ONE final editorial pass over the day's candidates.

        Returns a validated decision dict; applying drops/reorder/flags happens
        in code (collect/diversity) and never trusts model ids blindly.
        """
        if not self.cfg.get_bool("llm.editor_enabled", True):
            return {"applied": False, "skipped": "disabled"}
        if not posts:
            return {"applied": False, "skipped": "empty"}
        if not self.available_for("editor"):
            log.info("[editor] editorial pass skipped: quota low or no provider")
            return {"applied": False, "skipped": "quota_low"}
        user_prompt = build_editor_user_prompt(posts, day, notes)
        result = self._complete_json(
            EDITOR_SYSTEM_PROMPT, user_prompt, priority="editor", label=f"editor:{day}",
        )
        if result is None:
            return {"applied": False, "skipped": "no_provider"}
        data, provider_name, model = result
        known = {post.id for post in posts}
        drops: list[dict[str, str]] = []
        seen_drop: set[str] = set()
        for entry in data.get("drop") if isinstance(data.get("drop"), list) else []:
            if isinstance(entry, str):
                post_id, reason = entry, "editor drop"
            elif isinstance(entry, dict):
                post_id = str(entry.get("id") or "")
                reason = str(entry.get("reason") or "editor drop")
            else:
                continue
            post_id = post_id.strip()
            if post_id in known and post_id not in seen_drop:
                seen_drop.add(post_id)
                drops.append({"id": post_id, "reason": truncate(reason, 160)})
        order: list[str] = []
        for value in data.get("order") if isinstance(data.get("order"), list) else []:
            post_id = str(value.get("id") if isinstance(value, dict) else value or "").strip()
            if post_id in known and post_id not in seen_drop and post_id not in order:
                order.append(post_id)
        flags: list[dict[str, Any]] = []
        for entry in data.get("flags") if isinstance(data.get("flags"), list) else []:
            if not isinstance(entry, dict):
                continue
            post_id = str(entry.get("id") or "").strip()
            if post_id not in known or post_id in seen_drop:
                continue
            raw_flags = entry.get("flags")
            if isinstance(raw_flags, str):
                raw_flags = [raw_flags]
            clean_flags = [truncate(str(f).strip(), 60) for f in (raw_flags or []) if str(f).strip()][:4]
            flags.append({
                "id": post_id,
                "flags": clean_flags or ["flagged"],
                "reason": truncate(str(entry.get("reason") or ""), 160),
            })
        notes_out = [
            truncate(str(note).strip(), 180)
            for note in (data.get("notes") if isinstance(data.get("notes"), list) else [])
            if str(note).strip()
        ][:3]
        log.info(
            "[editor] pass applied (%s/%s): drops=%d order=%d flags=%d",
            provider_name, model, len(drops), len(order), len(flags),
        )
        return {
            "applied": True,
            "drop": drops,
            "order": order,
            "flags": flags,
            "notes": notes_out,
            "provider": f"{provider_name}:{model}",
        }

    # ------------------------------------------------------------------
    def propose_angles(
        self,
        trends: list[str],
        recent_topics: list[str],
        *,
        limit: int = 6,
    ) -> list[dict[str, str]]:
        """Ask the LLM for trend-based new angles; saved for human review only."""
        if not self.cfg.get_bool("editorial.propose_angles", True):
            return []
        if not self.available_for("planning"):
            log.info("[angles] proposal skipped: quota low or no provider")
            return []
        result = self._complete_json(
            ANGLE_PROPOSAL_SYSTEM_PROMPT,
            build_angle_proposal_prompt(trends, recent_topics, limit),
            priority="planning",
            label="angle_proposals",
        )
        if result is None:
            return []
        data, provider_name, model = result
        raw = data.get("angles")
        proposals: list[dict[str, str]] = []
        for entry in raw if isinstance(raw, list) else []:
            if isinstance(entry, str):
                angle_type, text = "extra", entry
            elif isinstance(entry, dict):
                angle_type = str(entry.get("type") or entry.get("kind") or "extra").strip().lower()
                text = str(entry.get("text") or entry.get("angle") or "")
            else:
                continue
            text = " ".join(text.split()).strip()
            if len(text) < 8:
                continue
            proposals.append({"type": angle_type[:30], "text": text[:240]})
            if len(proposals) >= max(1, int(limit)):
                break
        if proposals:
            log.info("[angles] proposed %d new angles via %s/%s", len(proposals), provider_name, model)
        return proposals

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
    def _cache_key(
        self,
        item: RawItem,
        *,
        angle_text: str = "",
        template: str = "",
        length_class: str = "",
    ) -> str:
        return short_hash(
            "llm",
            item.source,
            item.source_id,
            item.title,
            item.summary[:300],
            self.max_chars,
            item.spoiler_hint,
            angle_text[:160],
            template,
            length_class,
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
