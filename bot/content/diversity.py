"""Hard content-variety rules: caps, cooldowns, adjacency and quality.

Prompts are advisory; everything in this module is enforced in code. The
central entry point is :class:`DiversityTracker`, which the collector uses
while candidates are being written and before the final queue is saved.
"""

from __future__ import annotations

import logging
import random
import re
from collections import Counter
from datetime import date, timedelta
from typing import Any, Iterable

from bot.config import Config
from bot.content.angles import AngleBank
from bot.content.structures import (
    choose_structure_for_kind,
    choose_structure_for_length,
    emoji_set,
    get_template,
    opening_signature,
    closing_signature,
    style_fields,
    template_ids,
)
from bot.models import KIND_LABELS_FA, QueuePost
from bot.state import QueueStore, StateStore
from bot.utils import short_hash

log = logging.getLogger(__name__)

BANNED_PHRASES: tuple[str, ...] = (
    "در دنیای",
    "بیایید با هم",
    "بیاید با هم",
    "امروز می‌خواهیم",
    "امروز می‌خوام",
    "یکی از جذاب‌ترین",
    "بدون شک",
    "شایان ذکر است",
    "لازم به ذکر است",
    "جالب است بدانید",
    "در ادامه با ما همراه باشید",
    "به طور کلی",
    "در این مقاله",
    "به عنوان یک هوش مصنوعی",
    "بدون اغراق",
    "به جرئت می‌توان گفت",
)

_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "]"
)
_SPACE_RE = re.compile(r"[\s\u200c\u200e\u200f]+")
_AR_TO_FA = str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه"})


def load_banned_phrases(cfg: Config | None) -> list[str]:
    if cfg is not None:
        configured = cfg.get_list("content.banned_phrases", list(BANNED_PHRASES))
        if configured:
            return [str(p).strip() for p in configured if str(p).strip()]
    return list(BANNED_PHRASES)


def _normalize_text(text: Any) -> str:
    value = str(text or "").translate(_AR_TO_FA)
    value = _SPACE_RE.sub(" ", value)
    return value.strip().lower()


def find_banned_phrases(text: Any, phrases: Iterable[str] | None = None) -> list[str]:
    haystack = _normalize_text(text)
    if not haystack:
        return []
    matched: list[str] = []
    for phrase in (phrases if phrases is not None else BANNED_PHRASES):
        needle = _normalize_text(phrase)
        if needle and needle in haystack and str(phrase) not in matched:
            matched.append(str(phrase))
    return matched


def strip_emojis(text: str) -> str:
    cleaned = _EMOJI_RE.sub("", str(text or ""))
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def limit_emojis(text: str, maximum: int) -> str:
    """Keep at most ``maximum`` emoji characters, dropping the rest."""
    maximum = max(0, int(maximum))
    source = str(text or "")
    if emoji_only_count(source) <= maximum:
        return source
    seen = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal seen
        seen += 1
        return match.group(0) if seen <= maximum else ""

    cleaned = _EMOJI_RE.sub(_replace, source)
    return re.sub(r"[ \t]{2,}", " ", cleaned).strip()


def emoji_only_count(text: str) -> int:
    return len(_EMOJI_RE.findall(str(text or "")))


def refresh_style_fields(post: QueuePost) -> QueuePost:
    fields = style_fields(post.hook_title or "", post.body or "")
    post.opening_sig = fields["opening"]
    post.closing_sig = fields["closing"]
    post.emoji_set = fields["emoji"]
    return post


def normalize_entity(value: Any) -> str:
    text = _normalize_text(value)
    text = re.sub(r"[\(\)\[\]\{\}\-–—_:,،.!?؟'\"]+", " ", text)
    return " ".join(text.split())[:120]


def topic_entity(topic: dict[str, Any]) -> str:
    """Named entity for a lore topic; trivia/quiz entries have no name -> ""."""
    return str(
        topic.get("name_fa")
        or topic.get("name_en")
        or topic.get("title")
        or ""
    ).strip()


def best_entity(text: Any, known_entities: Iterable[str] | tuple = ()) -> str:
    """Find a known pathway/character/organization name inside a text."""
    haystack = _normalize_text(text)
    if not haystack:
        return ""
    candidates = sorted(
        {str(name).strip() for name in known_entities if str(name or "").strip()},
        key=len, reverse=True,
    )
    for candidate in candidates:
        needle = _normalize_text(candidate)
        if needle and needle in haystack:
            return candidate[:120]
    return ""


def entity_for_item(item: Any, known_entities: Iterable[str] | tuple = ()) -> str:
    extra = getattr(item, "extra", {}) or {}
    explicit = str(extra.get("entity") or "").strip()
    if explicit:
        return explicit
    text = f"{getattr(item, 'title', '') or ''} {str(getattr(item, 'summary', '') or '')[:400]}"
    found = best_entity(text, known_entities)
    if found:
        return found
    title = str(getattr(item, "title", "") or "").strip()
    return title[:120]


def known_entities_from_lore(lore: Any) -> list[str]:
    """Collect Persian/English pathway & character names for entity detection."""
    names: list[str] = []
    try:
        for kind in ("lore_pathway", "lore_character"):
            for entry in lore.entries(kind):
                for key in ("name_fa", "name_en"):
                    value = str(entry.get(key) or "").strip()
                    if value:
                        names.append(value)
                        if "(" in value and value.endswith(")"):
                            names.append(value[value.rfind("(") + 1:-1].strip())
                for key in ("tags",):
                    for tag in entry.get(key) or []:
                        text = str(tag).lstrip("#").replace("_", " ").strip()
                        if text and not text.startswith("مسیر روز"):
                            names.append(text)
    except Exception:
        pass
    # Keep deterministic, non-empty, reasonably long tokens.
    clean = {name.strip() for name in names if len(name.strip()) >= 3}
    return sorted(clean, key=len, reverse=True)


# ---------------------------------------------------------------------------
# Length distribution
# ---------------------------------------------------------------------------
def scaled_distribution(cfg: Config, target: int) -> dict[str, int]:
    target = max(1, int(target))
    raw = cfg.get("content.length_distribution", {"short": 2, "medium": 3, "long": 1})
    if not isinstance(raw, dict):
        raw = {"short": 2, "medium": 3, "long": 1}
    weights: dict[str, int] = {}
    for key in ("short", "medium", "long"):
        try:
            weights[key] = max(0, int(raw.get(key, 0) or 0))
        except (TypeError, ValueError):
            weights[key] = 0
    total = sum(weights.values())
    if total <= 0:
        return {"short": 0, "medium": target, "long": 0}
    result: dict[str, int] = {}
    remainders: list[tuple[float, str]] = []
    used = 0
    for key in ("short", "medium", "long"):
        exact = weights[key] * target / total
        base = int(exact)
        result[key] = base
        used += base
        remainders.append((exact - base, key))
    remainders.sort(key=lambda pair: (-pair[0], ("short", "medium", "long").index(pair[1])))
    index = 0
    while used < target:
        key = remainders[index % len(remainders)][1]
        result[key] += 1
        used += 1
        index += 1
    return result


def assigned_distribution(cfg: Config, target: int) -> list[str]:
    counts = scaled_distribution(cfg, target)
    result: list[str] = []
    for key in ("short", "medium", "long"):
        result.extend([key] * counts.get(key, 0))
    return result


def length_target(cfg: Config, length_class: str) -> tuple[int, int]:
    targets = cfg.get("content.length_targets", {}) or {}
    bucket = targets.get(length_class) if isinstance(targets, dict) else None
    defaults = {
        "short": (40, 260),
        "medium": (400, 700),
        "long": (1000, 1200),
    }
    low, high = defaults.get(length_class, defaults["medium"])
    if isinstance(bucket, dict):
        try:
            low = int(bucket.get("min_chars", low) or low)
            high = int(bucket.get("max_chars", high) or high)
        except (TypeError, ValueError):
            pass
    if high < low:
        high = low
    return low, high


# ---------------------------------------------------------------------------
# Quality score + filters
# ---------------------------------------------------------------------------
def score_quality(cfg: Config, post: QueuePost) -> float:
    """A deterministic 0..10 editorial heuristic used for local posts too."""
    text = f"{post.hook_title}\n{post.body}"
    if not text.strip():
        return 0.0
    banned = find_banned_phrases(text, load_banned_phrases(cfg))
    if banned:
        return 0.0
    if post.poll:
        options = post.poll.get("options") if isinstance(post.poll, dict) else None
        if isinstance(options, list) and len(options) >= 2:
            return 8.0
        return 0.0
    score = 6.4
    if post.angle_id or post.angle_text:
        score += 0.5
    if post.template and post.template in template_ids():
        score += 0.3
    body = post.body.strip()
    length_class = post.length_class or "medium"
    low, high = length_target(cfg, length_class)
    if length_class == "short":
        if 15 <= len(body) <= high:
            score += 0.5
        elif len(body) < 15:
            score -= 2.0
    elif length_class == "long":
        if len(body) >= max(700, int(low * 0.85)):
            score += 0.7
        elif len(body) < 500:
            score -= 1.8
    else:
        if low <= len(body) <= high:
            score += 0.5
        elif len(body) < 250:
            score -= 1.4
        elif len(body) > high + 250:
            score -= 0.3
    max_hashtags = cfg.get_int("content.diversity.max_hashtags", 3)
    if len(post.hashtags) > max_hashtags:
        score -= 0.5
    max_emojis = cfg.get_int("content.diversity.max_emojis", 2)
    if emoji_only_count(f"{post.hook_title}\n{post.body}") > max_emojis + 1:
        score -= 0.4
    if post.kind == "fan_art_spotlight" and not (
        post.image_url or post.image_path or post.image_file_id
    ):
        score -= 2.0
    if post.kind == "mini_discussion":
        options = post.poll.get("options") if isinstance(post.poll, dict) else None
        if not isinstance(options, list) or len(options) < 2:
            score -= 1.0
    # Very long runs of identical punctuation or repeated question marks read
    # like machine output.
    if re.search(r"[!؟?]{4,}", body):
        score -= 0.5
    return round(max(0.0, min(10.0, score)), 2)


def apply_quality_filter(cfg: Config, posts: list[QueuePost]) -> list[QueuePost]:
    minimum = cfg.get_float("content.min_quality_score", 6.0)
    kept: list[QueuePost] = []
    for post in posts:
        score = float(post.quality_score or 0.0)
        if score <= 0.0 or score < minimum:
            heuristic = score_quality(cfg, post)
            if post.quality_score <= 0.0:
                score = heuristic
                post.quality_score = heuristic
        if score < minimum:
            post.last_error = f"quality {score:.1f} < {minimum:.1f}"
            log.info("[quality] dropping %s (%.1f < %.1f)", post.id, score, minimum)
            continue
        kept.append(post)
    return kept


# ---------------------------------------------------------------------------
# Adjacency / ordering
# ---------------------------------------------------------------------------
def _attr(obj: Any, name: str, default: Any = "") -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _style_of(post: QueuePost) -> tuple[str, str, str]:
    opening = post.opening_sig or opening_signature(post.body or post.hook_title or "")
    closing = post.closing_sig or closing_signature(post.body or post.hook_title or "")
    emojis = post.emoji_set or emoji_set(f"{post.hook_title}\n{post.body}")
    return opening, closing, emojis


def pair_conflicts(prev: Any, post: QueuePost) -> list[str]:
    reasons: list[str] = []
    if not prev:
        return reasons
    if _attr(prev, "kind") and _attr(prev, "kind") == post.kind:
        reasons.append("type")
    if _attr(prev, "template") and post.template and _attr(prev, "template") == post.template:
        reasons.append("template")
    prev_entity = normalize_entity(_attr(prev, "entity"))
    post_entity = normalize_entity(post.entity)
    if prev_entity and post_entity and prev_entity == post_entity:
        reasons.append("entity")
    prev_open = str(_attr(prev, "opening_sig") or "")
    prev_close = str(_attr(prev, "closing_sig") or "")
    prev_emoji = str(_attr(prev, "emoji_set") or "")
    cur_open, cur_close, cur_emoji = _style_of(post)
    if prev_open and cur_open and prev_open == cur_open:
        reasons.append("opening")
    if prev_close and cur_close and prev_close == cur_close:
        reasons.append("closing")
    if prev_emoji and cur_emoji and prev_emoji == cur_emoji:
        reasons.append("emoji")
    return reasons


def count_adjacent_conflicts(posts: list[QueuePost], previous: dict[str, Any] | None = None) -> int:
    total = 0
    prev: Any = previous
    for post in posts:
        total += len(pair_conflicts(prev, post))
        prev = post
    return total


def fix_adjacent_emoji(posts: list[QueuePost]) -> None:
    """If two consecutive posts still share an emoji set, strip emojis from the latter."""
    prev = ""
    for post in posts:
        _, _, current = _style_of(post)
        if current and prev and current == prev:
            post.body = strip_emojis(post.body)
            post.hook_title = strip_emojis(post.hook_title)
            refresh_style_fields(post)
            _, _, current = _style_of(post)
        prev = current


def reorder_posts(
    posts: list[QueuePost],
    *,
    seed: str = "",
    previous: dict[str, Any] | None = None,
    attempts: int = 350,
) -> list[QueuePost]:
    """Shuffle-and-validate pass: no adjacent repeated type/template/entity/style."""
    items = list(posts)
    if len(items) <= 1:
        return items
    for post in items:
        if not post.opening_sig or not post.closing_sig:
            refresh_style_fields(post)
    rng = random.Random(short_hash(seed or items[0].day or "order", "adjacency", length=20))
    best = list(items)
    best_score = count_adjacent_conflicts(best, previous)
    if best_score == 0:
        # Respect an already valid order (e.g. the editor's preferred order).
        fix_adjacent_emoji(best)
        return best

    for _ in range(max(20, attempts)):
        candidate = list(items)
        rng.shuffle(candidate)
        conflicts = count_adjacent_conflicts(candidate, previous)
        if conflicts == 0:
            fix_adjacent_emoji(candidate)
            return candidate
        if conflicts < best_score:
            best, best_score = candidate, conflicts

    # Randomized greedy + swap improvement for constrained small queues.
    for _ in range(120):
        pool = list(items)
        rng.shuffle(pool)
        order: list[QueuePost] = []
        prev: Any = previous
        while pool:
            scored = []
            for index, candidate in enumerate(pool):
                scored.append((len(pair_conflicts(prev, candidate)), index, candidate))
            min_conflict = min(item[0] for item in scored)
            choices = [item for item in scored if item[0] == min_conflict]
            _, _, chosen = rng.choice(choices)
            pool.remove(chosen)
            order.append(chosen)
            prev = chosen
        conflicts = count_adjacent_conflicts(order, previous)
        if conflicts < best_score:
            best, best_score = order, conflicts
        if conflicts == 0:
            fix_adjacent_emoji(order)
            return order
    fix_adjacent_emoji(best)
    return best


# ---------------------------------------------------------------------------
# Tracker
# ---------------------------------------------------------------------------
class DiversityTracker:
    """Stateful planner helper that enforces caps, cooldowns and style variety."""

    def __init__(
        self,
        cfg: Config,
        state: StateStore,
        queue: QueueStore,
        day: date,
        *,
        target: int,
        angles: AngleBank | None = None,
        rng: random.Random | None = None,
        ignore_ids: Iterable[str] = (),
    ) -> None:
        self.cfg = cfg
        self.state = state
        self.queue = queue
        self.day = day
        self.today = day.isoformat()
        self.target = max(1, int(target))
        self.angles = angles
        self.rng = rng or random.Random(short_hash(self.today, "diversity", length=20))
        ignore = {str(x) for x in ignore_ids if x}
        # Pending posts for today are being rebuilt; ignore them in cap counts.
        for post in queue.posts:
            if post.day == self.today and post.status in ("pending", "needs_image"):
                ignore.add(post.id)
        self.ignore_ids = ignore
        self.accepted: list[QueuePost] = []
        self.assigned_lengths: Counter[str] = Counter()
        self.desired_lengths = scaled_distribution(cfg, self.target)
        self.used_angle_ids_today = {
            str(angle_id).lower()
            for angle_id, day_value in (state.data.get("angle_usage") or {}).items()
            if str(day_value) == self.today
        }
        self.banned_phrases = load_banned_phrases(cfg)
        self._history: list[dict[str, Any]] = self._build_history()

    # -- history / caps ---------------------------------------------------
    def _build_history(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for post in self.queue.posts:
            if post.status == "skipped" or post.id in self.ignore_ids:
                continue
            entries.append({
                "id": post.id,
                "day": post.day,
                "kind": post.kind,
                "entity": post.entity,
                "template": post.template,
            })
            seen_ids.add(post.id)
        for item in self.state.recent_published(120):
            post_id = str(item.get("id") or "")
            if not post_id or post_id in seen_ids:
                continue
            entries.append({
                "id": post_id,
                "day": str(item.get("day") or ""),
                "kind": str(item.get("kind") or ""),
                "entity": str(item.get("entity") or ""),
                "template": str(item.get("template") or ""),
            })
        return entries

    def _history_for_day(self, day_text: str) -> list[dict[str, Any]]:
        return [entry for entry in self._history if str(entry.get("day") or "") == day_text]

    def kind_count_day(self, kind: str, day_text: str | None = None) -> int:
        day_text = day_text or self.today
        count = sum(1 for entry in self._history_for_day(day_text) if entry.get("kind") == kind)
        if day_text == self.today:
            count += sum(1 for post in self.accepted if post.kind == kind)
        return count

    def kind_count_week(self, kind: str, days: int = 7) -> int:
        start = (self.day - timedelta(days=max(1, days) - 1)).isoformat()
        end = self.today
        count = 0
        for entry in self._history:
            entry_day = str(entry.get("day") or "")
            if entry.get("kind") == kind and start <= entry_day <= end:
                count += 1
        count += sum(1 for post in self.accepted if post.kind == kind)
        return count

    def _cap(self, section: str, kind: str) -> int | None:
        caps = self.cfg.get(f"content.diversity.{section}", {}) or {}
        if not isinstance(caps, dict) or kind not in caps:
            return None
        try:
            return max(0, int(caps.get(kind)))
        except (TypeError, ValueError):
            return None

    def can_add(self, post: QueuePost, *, check_caps: bool = True) -> tuple[bool, str]:
        if not check_caps:
            return True, ""
        kind = post.kind
        daily_cap = self._cap("daily_caps", kind)
        if daily_cap is not None and self.kind_count_day(kind) + 1 > daily_cap:
            return False, f"daily_cap:{kind}"
        weekly_cap = self._cap("weekly_caps", kind)
        if weekly_cap is not None and self.kind_count_week(kind, 7) + 1 > weekly_cap:
            return False, f"weekly_cap:{kind}"
        if kind == "wiki":
            ratio = self.cfg.get_float("content.diversity.wiki_max_day_ratio", 0.2)
            max_wiki = int(self.target * max(0.0, min(1.0, ratio)) + 1e-9)
            if self.kind_count_day("wiki") + 1 > max_wiki:
                return False, "wiki_ratio"
        cooldown = self.cfg.get_int("content.diversity.entity_cooldown_days", 10)
        if cooldown > 0 and post.entity:
            if self.entity_blocked(post.entity):
                return False, "entity_cooldown"
        return True, ""

    def can_add_kind(self, kind: str) -> bool:
        daily_cap = self._cap("daily_caps", kind)
        if daily_cap is not None and self.kind_count_day(kind) >= daily_cap:
            return False
        weekly_cap = self._cap("weekly_caps", kind)
        if weekly_cap is not None and self.kind_count_week(kind, 7) >= weekly_cap:
            return False
        if kind == "wiki":
            ratio = self.cfg.get_float("content.diversity.wiki_max_day_ratio", 0.2)
            max_wiki = int(self.target * max(0.0, min(1.0, ratio)) + 1e-9)
            if self.kind_count_day("wiki") >= max_wiki:
                return False
        return True

    def entity_blocked(self, entity: str) -> bool:
        key = normalize_entity(entity)
        if not key:
            return False
        if any(normalize_entity(post.entity) == key for post in self.accepted):
            return True
        cooldown = self.cfg.get_int("content.diversity.entity_cooldown_days", 10)
        return cooldown > 0 and self.state.entity_used_within(entity, cooldown, self.day)

    # -- topic/angle/template/length assignment ---------------------------
    def pick_topic(self, bank: Any, kind: str, day: date | None = None) -> dict[str, Any] | None:
        day = day or self.day
        pool = bank.entries(kind)
        if not pool:
            return None
        cooldown = max(1, self.cfg.get_int("content.diversity.entity_cooldown_days", 10))
        accepted_entities = {normalize_entity(post.entity) for post in self.accepted}
        available: list[dict[str, Any]] = []
        relaxed: list[dict[str, Any]] = []
        for entry in pool:
            topic_key = f"{kind}:{entry.get('id')}"
            entity = topic_entity(entry)
            entity_key = normalize_entity(entity)
            if entity_key and entity_key in accepted_entities:
                continue
            if self.state.topic_used_within(topic_key, cooldown, day):
                continue
            if self.state.entity_used_within(entity, cooldown, day):
                relaxed.append(entry)
                continue
            available.append(entry)
        chosen_pool = available or relaxed or [
            entry for entry in pool
            if normalize_entity(topic_entity(entry)) not in accepted_entities
        ]
        if not chosen_pool:
            return None
        entry = self.rng.choice(chosen_pool)
        self.state.mark_topic_used(f"{kind}:{entry.get('id')}", day)
        return entry

    def _pick_angle_fields(self, kind: str, entity: str) -> tuple[str, str]:
        if self.angles is None:
            return "", ""
        cooldown = self.cfg.get_int("content.diversity.angle_cooldown_days", 30)
        chosen = self.angles.pick(
            kind,
            self.state,
            self.day,
            self.rng,
            exclude_ids=self.used_angle_ids_today,
            cooldown_days=cooldown,
            avoid_placeholder=not bool(str(entity or "").strip()),
        )
        if not chosen:
            return "", ""
        angle_id = str(chosen.get("id") or "")
        angle_text = self.angles.render_text(chosen, entity)
        self.used_angle_ids_today.add(angle_id.lower())
        return angle_id, angle_text

    def assign_angle(self, post: QueuePost, kind: str | None = None,
                     entity: str | None = None) -> dict[str, Any] | None:
        kind = kind or post.kind
        entity = str(entity or post.entity or post.source_title or post.hook_title or "").strip()
        if entity:
            post.entity = entity[:160]
        if post.angle_id and post.angle_text:
            self.used_angle_ids_today.add(post.angle_id.lower())
            return {"id": post.angle_id, "text": post.angle_text}
        if self.angles is None:
            return None
        angle_id, angle_text = self._pick_angle_fields(kind, post.entity)
        if not angle_id:
            return None
        post.angle_id = angle_id
        post.angle_text = angle_text
        return {"id": post.angle_id, "text": post.angle_text}

    def plan_meta(self, kind: str, entity: str) -> dict[str, str]:
        """Choose angle + length + structure before a draft is composed."""
        entity = str(entity or "").strip()[:160]
        angle_id, angle_text = self._pick_angle_fields(kind, entity)
        length_class = self.choose_length_class(kind)
        template = self.choose_template(kind, length_class)
        return {
            "angle_id": angle_id,
            "angle_text": angle_text,
            "length_class": length_class,
            "template": template,
            "entity": entity,
        }

    def _length_compatible(self, kind: str, length_class: str) -> bool:
        if kind in ("fan_art_spotlight", "quiz", "poll"):
            return length_class == "short"
        if length_class == "long":
            return kind not in ("mini_discussion",)
        if length_class == "short":
            return kind not in ("wiki",)
        return True

    def choose_length_class(self, kind: str) -> str:
        if kind in ("fan_art_spotlight", "quiz", "poll"):
            return "short"
        remaining: dict[str, int] = {}
        for key in ("short", "medium", "long"):
            remaining[key] = max(0, int(self.desired_lengths.get(key, 0))
                                 - int(self.assigned_lengths.get(key, 0)))
        candidates = [
            key for key in ("short", "medium", "long")
            if remaining.get(key, 0) > 0 and self._length_compatible(kind, key)
        ]
        if not candidates:
            candidates = [key for key in ("short", "medium", "long")
                          if remaining.get(key, 0) > 0]
        if not candidates:
            candidates = [key for key in ("short", "medium", "long")
                          if self._length_compatible(kind, key)] or ["medium"]
        weighted: list[str] = []
        for key in candidates:
            weighted.extend([key] * max(1, remaining.get(key, 1)))
        return self.rng.choice(weighted)

    def choose_template(self, kind: str, length_class: str) -> str:
        exclude: set[str] = set()
        if self.accepted:
            last_template = self.accepted[-1].template
            if last_template:
                exclude.add(last_template)
        recent = [str(x) for x in self.state.recent_templates(15)]
        recent.extend(post.template for post in self.accepted if post.template)
        return choose_structure_for_kind(
            self.rng, kind, length_class, exclude=exclude, recent=recent,
        )

    def min_quality_score(self) -> float:
        return self.cfg.get_float("content.min_quality_score", 6.0)

    def quality_ok(self, post: QueuePost) -> tuple[bool, float]:
        score = score_quality(self.cfg, post)
        post.quality_score = score
        return score >= self.min_quality_score(), score

    def similarity_threshold(self) -> float:
        threshold = self.cfg.get_float("content.diversity.similarity_threshold", 0.0)
        if not threshold:
            threshold = self.cfg.get_float("quality.similarity_threshold", 0.62)
        return float(threshold or 0.62)

    def similar_to(self, post: QueuePost,
                   corpus: Iterable[dict[str, str]]) -> tuple[bool, float, str]:
        from bot.content.similarity import find_most_similar

        threshold = self.similarity_threshold()
        text = f"{post.hook_title}\n{post.body}\n{post.angle_text or ''}".strip()
        best_score, best_id = find_most_similar(
            text, list(corpus), threshold=threshold,
        )
        return best_score >= threshold, best_score, best_id

    def prepare_post(
        self,
        post: QueuePost,
        *,
        kind: str | None = None,
        entity: str | None = None,
    ) -> QueuePost:
        if kind:
            post.kind = kind
        item_entity = str(entity or post.entity or post.source_title or "").strip()
        if not item_entity and post.source == "local":
            item_entity = post.source_title or post.id
        if item_entity:
            post.entity = item_entity[:160]
        if post.angle_id and post.angle_text:
            self.used_angle_ids_today.add(post.angle_id.lower())
        else:
            self.assign_angle(post, kind=post.kind, entity=item_entity)
        if not post.length_class:
            post.length_class = self.choose_length_class(post.kind)
        if not post.template:
            post.template = self.choose_template(post.kind, post.length_class)
        post.format_label = KIND_LABELS_FA.get(post.kind, post.format_label or post.kind)
        return post

    def ensure_metadata(self, posts: list[QueuePost]) -> None:
        """Fill any missing entity/template/length/angle/style fields in code."""
        for post in posts:
            if not post.entity:
                post.entity = str(post.source_title or post.hook_title or post.id or "").strip()[:160]
            if not post.length_class:
                post.length_class = self.choose_length_class(post.kind)
                self.assigned_lengths[post.length_class] += 1
            if not post.template:
                post.template = self.choose_template(post.kind, post.length_class)
            if not post.angle_id or not post.angle_text:
                self.assign_angle(post)
            post.format_label = KIND_LABELS_FA.get(post.kind, post.format_label or post.kind)
            refresh_style_fields(post)

    def register(self, post: QueuePost) -> None:
        if any(existing.id == post.id for existing in self.accepted):
            return
        self.accepted.append(post)
        self.assigned_lengths[post.length_class or "medium"] += 1
        if post.quality_score <= 0:
            post.quality_score = score_quality(self.cfg, post)

    def sync_accepted(self, posts: Iterable[QueuePost]) -> None:
        """Drop rejected/removed candidates from the in-memory accepted list."""
        keep_ids = {post.id for post in posts}
        self.accepted = [post for post in self.accepted if post.id in keep_ids]
        self.assigned_lengths = Counter(
            post.length_class or "medium" for post in self.accepted
        )

    def recent_state_styles(self, limit: int | None = None) -> dict[str, Any]:
        window = limit or self.cfg.get_int("content.diversity.recent_style_window", 15)
        templates = self.state.recent_templates(window)
        openings = self.state.recent_opening_sigs(window)
        closings = self.state.recent_closing_sigs(window)
        emojis = self.state.recent_emoji_sets(window)
        return {
            "kind": "",
            "template": templates[-1] if templates else "",
            "entity": "",
            "opening_sig": openings[-1] if openings else "",
            "closing_sig": closings[-1] if closings else "",
            "emoji_set": emojis[-1] if emojis else "",
            "previous_day_emojis": emojis[-3:],
        }

    def finalize_metadata(self, posts: list[QueuePost]) -> None:
        """Refresh style fields and record final cooldowns/openings/closings."""
        last_emoji = ""
        window = max(
            self.cfg.get_int("content.diversity.recent_style_window", 15),
            self.cfg.get_int("editorial.recent_openings", 15),
        )
        max_tags = self.cfg.get_int("content.diversity.max_hashtags", 3)
        max_emojis = max(0, self.cfg.get_int("content.diversity.max_emojis", 2))
        # Hashtags are optional (0-3): never let every single post carry them.
        if len(posts) >= 2 and all(post.hashtags for post in posts):
            tag_rng = random.Random(short_hash(self.today, "hashtags", length=16))
            strip_count = max(1, len(posts) // 3)
            for chosen_post in tag_rng.sample(posts, min(strip_count, len(posts))):
                chosen_post.hashtags = []
        for post in posts:
            if not post.template:
                post.template = self.choose_template(post.kind, post.length_class or "medium")
            # Sparse emoji budget across title + body.
            title_emojis = emoji_only_count(post.hook_title)
            if title_emojis > max_emojis:
                post.hook_title = limit_emojis(post.hook_title, max_emojis)
                title_emojis = emoji_only_count(post.hook_title)
            remaining_emojis = max(0, max_emojis - title_emojis)
            if emoji_only_count(post.body) > remaining_emojis:
                post.body = limit_emojis(post.body, remaining_emojis)
            refresh_style_fields(post)
            if self.banned_phrases:
                banned = find_banned_phrases(f"{post.hook_title}\n{post.body}", self.banned_phrases)
                if banned:
                    post.editor_flags = list(dict.fromkeys(list(post.editor_flags) + [
                        "banned:" + ",".join(banned[:2])
                    ]))
            if post.hashtags:
                post.hashtags = list(post.hashtags)[:max(0, max_tags)]
            if post.emoji_set and post.emoji_set == last_emoji:
                post.body = strip_emojis(post.body)
                post.hook_title = strip_emojis(post.hook_title)
                refresh_style_fields(post)
            last_emoji = post.emoji_set
            if post.angle_id:
                self.state.mark_angle_used(post.angle_id, self.day)
            if post.entity:
                self.state.mark_entity_used(post.entity, self.day)
            self.state.record_opening(
                (post.body.splitlines()[0] if post.body.splitlines() else post.hook_title) or post.hook_title,
                post.opening_sig, window,
            )
            lines = [line.strip() for line in post.body.splitlines() if line.strip()]
            if lines:
                self.state.record_closing(lines[-1], post.closing_sig, window)
            if post.emoji_set:
                self.state.record_emoji_set(post.emoji_set, window)
            if post.template:
                self.state.record_template(post.template, window)


def apply_editor_decision(
    posts: list[QueuePost],
    decision: dict[str, Any],
) -> tuple[list[QueuePost], list[dict[str, str]]]:
    """Apply the validated editor decision in code.

    Drops matching ids, attaches advisory flags, and reorders kept posts in the
    editor's requested order (unknown/missing ids keep their relative order).
    """
    if not isinstance(decision, dict):
        return list(posts), []
    if not decision.get("applied", True):
        return list(posts), []
    drop_reasons: dict[str, str] = {}
    for entry in decision.get("drop") or []:
        if isinstance(entry, dict):
            post_id = str(entry.get("id") or "")
            if post_id:
                drop_reasons[post_id] = str(entry.get("reason") or "editor drop")[:160]
    flag_map: dict[str, list[str]] = {}
    for entry in decision.get("flags") or []:
        if not isinstance(entry, dict):
            continue
        post_id = str(entry.get("id") or "")
        if not post_id:
            continue
        values = entry.get("flags") if isinstance(entry.get("flags"), list) else [entry.get("flags")]
        clean = [str(value).strip() for value in values if str(value or "").strip()]
        reason = str(entry.get("reason") or "").strip()
        if reason:
            clean.append(reason[:100])
        if clean:
            flag_map.setdefault(post_id, []).extend(clean)

    kept: list[QueuePost] = []
    dropped: list[dict[str, str]] = []
    for post in posts:
        if post.id in drop_reasons:
            reason = drop_reasons[post.id]
            post.editor_flags = list(dict.fromkeys(
                list(post.editor_flags) + [f"editor_drop:{reason}"]
            ))
            dropped.append({"id": post.id, "reason": reason})
            log.info("[editor] dropped %s: %s", post.id, reason)
            continue
        for flag in flag_map.get(post.id, []):
            tag = f"editor:{flag}"
            if tag not in post.editor_flags:
                post.editor_flags.append(tag)
        kept.append(post)

    order = [str(value) for value in (decision.get("order") or []) if str(value)]
    if order:
        index = {post_id: position for position, post_id in enumerate(order)}
        original = {post.id: position for position, post in enumerate(kept)}
        kept.sort(key=lambda post: (index.get(post.id, len(order) + original.get(post.id, 0)),
                                    original.get(post.id, 0)))
    return kept, dropped


# ---------------------------------------------------------------------------
# Similarity helper + variety metrics
# ---------------------------------------------------------------------------
def similarity_corpus(cfg: Config, state: StateStore, queue: QueueStore,
                      *, exclude_ids: Iterable[str] = (),
                      published_limit: int = 30) -> list[dict[str, str]]:
    excluded = {str(x) for x in exclude_ids if x}
    corpus: list[dict[str, str]] = []
    for item in state.recent_published(published_limit):
        post_id = str(item.get("id") or "")
        if post_id and post_id in excluded:
            continue
        text = str(item.get("text") or f"{item.get('title', '')}")
        if text.strip():
            corpus.append({"id": post_id or "published", "text": text})
    for post in queue.posts:
        if post.id in excluded:
            continue
        if post.status == "skipped":
            continue
        text = f"{post.hook_title}\n{post.body}\n{post.angle_text or ''}".strip()
        if text.strip():
            corpus.append({"id": post.id, "text": text})
    return corpus


def compute_variety(
    cfg: Config,
    state: StateStore,
    queue: QueueStore,
    day: date,
    *,
    target: int | None = None,
    posts: list[QueuePost] | None = None,
) -> dict[str, Any]:
    target = max(1, int(target or cfg.get_int("schedule.posts_per_day", 6)))
    if posts is None:
        posts = [
            p for p in queue.posts
            if p.day == day.isoformat() and p.status != "skipped"
        ]
    total = len(posts)
    type_counts = Counter(p.kind for p in posts)
    entities = [normalize_entity(p.entity) for p in posts if normalize_entity(p.entity)]
    entity_counts = Counter(entities)
    repeated_entities = {k: v for k, v in entity_counts.items() if v > 1}
    lengths = Counter((p.length_class or "unknown") for p in posts)
    wiki_count = type_counts.get("wiki", 0)
    wiki_share = round((wiki_count / total * 100.0), 1) if total else 0.0
    ratio_limit = cfg.get_float("content.diversity.wiki_max_day_ratio", 0.2) * 100.0
    ordered = sorted(posts, key=lambda p: (p.scheduled_at or "", p.id))
    conflicts = count_adjacent_conflicts(ordered)
    # Week entity repetition (published history + current queue).
    week_start = (day - timedelta(days=6)).isoformat()
    week_entities: Counter[str] = Counter()
    seen_ids: set[str] = set()
    for post in queue.posts:
        if post.day and week_start <= post.day <= day.isoformat() and post.status != "skipped":
            key = normalize_entity(post.entity)
            if key:
                week_entities[key] += 1
            seen_ids.add(post.id)
    for item in state.recent_published(120):
        item_day = str(item.get("day") or "")
        if item_day and week_start <= item_day <= day.isoformat() and str(item.get("id") or "") not in seen_ids:
            key = normalize_entity(item.get("entity"))
            if key:
                week_entities[key] += 1
    repeated_week = {k: v for k, v in week_entities.items() if v > 1}
    distinct_types = len([k for k, v in type_counts.items() if v > 0])
    type_goal = max(1, min(total or target, 6))
    type_score = min(1.0, distinct_types / type_goal) if total else 0.0
    entity_score = 1.0
    if total:
        repeat_pairs = sum(max(0, v - 1) for v in entity_counts.values())
        entity_score = max(0.0, 1.0 - repeat_pairs / total)
    wiki_score = 1.0
    if total and wiki_share > ratio_limit:
        wiki_score = max(0.0, 1.0 - (wiki_share - ratio_limit) / 100.0)
    if total:
        length_goal = min(3, max(1, total // 2))
        present_lengths = len([k for k in lengths if k in ("short", "medium", "long")])
        length_score = min(1.0, present_lengths / length_goal)
    else:
        length_score = 0.0
    adjacency_score = max(0.0, 1.0 - conflicts * 0.2)
    score = 0.0
    if total:
        score = 100.0 * (
            0.30 * type_score
            + 0.25 * entity_score
            + 0.20 * wiki_score
            + 0.15 * length_score
            + 0.10 * adjacency_score
        )
    return {
        "score": round(max(0.0, min(100.0, score)), 1),
        "total": total,
        "types": dict(type_counts),
        "type_distribution": {
            k: round((v / total * 100.0), 1) if total else 0.0
            for k, v in type_counts.items()
        },
        "repeated_entities": repeated_entities,
        "repeated_entities_week": repeated_week,
        "wiki_share": wiki_share,
        "wiki_ratio_limit": ratio_limit,
        "lengths": dict(lengths),
        "adjacency_conflicts": conflicts,
    }
