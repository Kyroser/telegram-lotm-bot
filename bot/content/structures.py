"""Structure templates and lightweight style signatures.

The old bot repeated one template for nearly every post. This module owns the
12+ allowed structures, plus opening/closing/emoji fingerprints used by the
hard anti-repetition checks in :mod:`bot.content.diversity`.
"""

from __future__ import annotations

import hashlib
import random
import re
import unicodedata
from typing import Any, Iterable

# Keep these ids stable: they are stored in queue.json and state.json.
TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "story_first",
        "label": "Story-first",
        "prompt": (
            "Open with a tiny atmospheric scene or concrete moment (2-4 lines), then reveal the "
            "angle and the facts. Do not start with a definition or a generic introduction."
        ),
        "opening": "narrative",
        "closing": "open",
    },
    {
        "id": "question_first",
        "label": "Question-first",
        "prompt": (
            "Open directly with the angle's question (or a sharper version of it). Answer it in a "
            "few compact paragraphs, then end without a second generic question if possible."
        ),
        "opening": "question",
        "closing": "statement",
    },
    {
        "id": "listicle",
        "label": "Mini list",
        "prompt": (
            "Use a short numbered or bulleted list (3-5 items) built ONLY from the supplied facts. "
            "Add one sentence before and one after the list; no long generic intro."
        ),
        "opening": "list",
        "closing": "open",
    },
    {
        "id": "dialogue",
        "label": "Dialogue",
        "prompt": (
            "Write a short original dialogue (2-6 exchanges) between two voices in the LotM world. "
            "It must be clearly fan-made, use no invented canon quotes and reveal the angle through the exchange."
        ),
        "opening": "dialogue",
        "closing": "statement",
    },
    {
        "id": "quote_paraphrase",
        "label": "Paraphrased thought",
        "prompt": (
            "Start with a short paraphrased idea or aphorism (never a long copied quote), then unpack "
            "it with facts from the supplied data. Attribute uncertain claims with hedging."
        ),
        "opening": "quote",
        "closing": "open",
    },
    {
        "id": "fact_hot_take",
        "label": "Fact + hot take",
        "prompt": (
            "Give one concrete fact in 1-2 lines, then a clear, mild hot take / opinion from the "
            "channel voice. Mark opinion as opinion; do not turn it into canon."
        ),
        "opening": "fact",
        "closing": "opinion",
    },
    {
        "id": "myth_vs_truth",
        "label": "Myth vs truth",
        "prompt": (
            "Use a short 'myth vs truth' contrast: what people assume, then what the supplied facts "
            "actually support. Do not invent a myth just to knock it down."
        ),
        "opening": "myth",
        "closing": "open",
    },
    {
        "id": "ranking",
        "label": "Playful ranking",
        "prompt": (
            "Make a playful, clearly subjective ranking from supplied items. Say explicitly that it "
            "is not an official canon ranking; use humour, not fake authority."
        ),
        "opening": "number",
        "closing": "open",
    },
    {
        "id": "mini_story",
        "label": "Fan micro-story",
        "prompt": (
            "Write a 100-160 word original atmospheric micro-story inspired by the facts. Label it "
            "clearly as a fan-made story; it may imagine a mood, but must not add canon events."
        ),
        "opening": "narrative",
        "closing": "open",
    },
    {
        "id": "letter",
        "label": "Fan letter",
        "prompt": (
            "Write a short original letter from one character or fan to another. Label it as a "
            "fan-made letter; avoid quotes and never claim it is canon."
        ),
        "opening": "letter",
        "closing": "statement",
    },
    {
        "id": "tarot_card",
        "label": "Tarot-card reading",
        "prompt": (
            "Use a playful tarot-card reading structure: card name, a symbolic meaning, then a tie to "
            "the supplied facts. Call it a fan reading, not a prediction or canon fact."
        ),
        "opening": "symbol",
        "closing": "open",
    },
    {
        "id": "three_lines",
        "label": "Punchy short",
        "prompt": (
            "Write only 1-3 short lines: a punchline, a question, a meme caption or a sharp "
            "observation. Keep it under 260 characters. No intro, no list, no hashtag block."
        ),
        "opening": "short",
        "closing": "short",
    },
    {
        "id": "poll_prompt",
        "label": "Poll prompt",
        "prompt": (
            "Write a very short invitation for a native poll (1-3 lines). Summarize both sides in one "
            "line if useful, then let the poll carry the actual question."
        ),
        "opening": "poll",
        "closing": "poll",
    },
    {
        "id": "fan_art_appreciation",
        "label": "Fan-art appreciation",
        "prompt": (
            "Write 2-4 lines of genuine appreciation for the artwork, name the credited artist, and "
            "add one honest observation grounded in the supplied title/description. Do not pretend "
            "to see details that are not described."
        ),
        "opening": "art",
        "closing": "open",
    },
)

_TEMPLATE_BY_ID = {entry["id"]: entry for entry in TEMPLATES}

_EMOJI_RE = re.compile(
    "["
    "\U0001F000-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E6-\U0001F1FF"
    "\U0000FE0F"
    "\U0000200D"
    "]"
)
_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0600-\u06FF\u200c]+")
_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")
_HASHTAG_RE = re.compile(r"(?<!\w)#[\w\u0600-\u06FF\u200c]+")


def template_ids() -> list[str]:
    return [entry["id"] for entry in TEMPLATES]


def get_template(template_id: str) -> dict[str, str]:
    return _TEMPLATE_BY_ID.get(str(template_id or ""), TEMPLATES[0])


def template_prompt(template_id: str) -> str:
    entry = get_template(template_id)
    return f"{entry['label']}: {entry['prompt']}"


def choose_structure(
    rng: random.Random,
    *,
    exclude: Iterable[str] = (),
    recent: Iterable[str] = (),
) -> str:
    """Pick a structure, avoiding the previous one and preferring fresh ones."""
    excluded = {str(x) for x in exclude if x}
    recent_set = {str(x) for x in recent if x}
    ids = template_ids()
    hard_ok = [item for item in ids if item not in excluded]
    if not hard_ok:
        return rng.choice(ids)
    fresh = [item for item in hard_ok if item not in recent_set]
    return rng.choice(fresh or hard_ok)


def _clean(text: str) -> str:
    value = unicodedata.normalize("NFKC", str(text or ""))
    value = _HTML_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = _HASHTAG_RE.sub(" ", value)
    value = value.replace("\u200c", " ")
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _tokens(text: str) -> list[str]:
    return [token.lower() for token in _TOKEN_RE.findall(_clean(text))]


def _sentences(text: str) -> list[str]:
    cleaned = _clean(text)
    return [part.strip() for part in re.split(r"(?<=[.!?؟…])\s+|\n+", cleaned) if part.strip()]


def _short_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def opening_signature(text: str) -> str:
    """A compact fingerprint for the opening *pattern*.

    Exact phrase repetition and a repeated rhetorical category should both be
    caught, while two unrelated posts starting with ordinary words can pass.
    """
    tokens = _tokens(text)
    if not tokens:
        return "empty"
    first = " ".join(tokens[:4])
    category = "statement"
    first_word = tokens[0]
    if "?" in str(text)[:160] or "؟" in str(text)[:160]:
        category = "question"
    elif first_word in {"می‌گویند", "میگویند", "شنیده", "افسانه", "خیلی", "بعضی", "گاهی"}:
        category = "myth"
    elif first_word in {"یک", "یه", "دو", "سه", "چهار", "پنج"}:
        category = "number"
    elif first_word in {"اگه", "اگر"}:
        category = "conditional"
    elif len(tokens) <= 5:
        category = "short"
    return f"{category}:{first}:{_short_hash(' '.join(tokens[:8]))}"


def closing_signature(text: str) -> str:
    tokens = _tokens(text)
    if not tokens:
        return "empty"
    last = " ".join(tokens[-4:])
    raw = str(text or "").strip()
    is_question = bool(re.search(r"[?؟]\s*$", raw))
    return f"{'question' if is_question else 'statement'}:{last}:{_short_hash(' '.join(tokens[-10:]))}"


def emoji_set(text: str) -> str:
    found = _EMOJI_RE.findall(str(text or ""))
    # Variation selectors / ZWJ alone are not meaningful emoji characters.
    cleaned = sorted({item for item in found if item not in ("\ufe0f", "\u200d")})
    return "".join(cleaned)


def emoji_count(text: str) -> int:
    return len(emoji_set(text))


def style_fields(title: str, body: str) -> dict[str, str]:
    text = f"{title}\n{body}".strip()
    return {
        "opening": opening_signature(body or title),
        "closing": closing_signature(body or title),
        "emoji": emoji_set(text),
    }


def template_fits_length(template_id: str, length_class: str) -> bool:
    """Only a soft preference; the editor prompt carries the actual length."""
    if length_class == "short":
        return template_id in (
            "three_lines", "poll_prompt", "fan_art_appreciation", "question_first",
            "fact_hot_take", "quote_paraphrase",
        )
    if length_class == "long":
        return template_id not in ("three_lines", "poll_prompt", "fan_art_appreciation")
    # Medium posts should not use the punchy short-only structures; rendering
    # them at 400+ characters contradicts their own template contract.
    return template_id not in ("three_lines", "poll_prompt")


def allowed_templates_for_kind(kind: str, length_class: str = "medium") -> list[str]:
    """Templates that make sense for a content kind, also length-compatible."""
    base = [item for item in template_ids() if template_fits_length(item, length_class)]
    kind = str(kind or "")
    if kind == "fan_art_spotlight":
        allowed = {"fan_art_appreciation", "three_lines", "question_first"}
    elif kind in ("quiz",):
        allowed = {"poll_prompt", "three_lines", "question_first"}
    elif kind == "poll":
        allowed = {"poll_prompt", "three_lines", "question_first"}
    elif kind == "mini_discussion":
        allowed = {
            "poll_prompt", "three_lines", "question_first", "fact_hot_take",
            "myth_vs_truth", "quote_paraphrase",
        }
    elif kind in ("top5", "sequence_ladder", "if_liked"):
        allowed = {
            "listicle", "ranking", "fact_hot_take", "question_first",
            "myth_vs_truth", "story_first", "quote_paraphrase",
        }
    elif kind == "versus":
        allowed = {
            "ranking", "dialogue", "myth_vs_truth", "fact_hot_take",
            "question_first", "poll_prompt", "three_lines",
        }
    elif kind in ("this_day", "mini_theory"):
        allowed = {
            "story_first", "quote_paraphrase", "fact_hot_take", "question_first",
            "myth_vs_truth", "three_lines", "mini_story",
        }
    elif kind in ("meme_art",):
        allowed = {
            "three_lines", "question_first", "quote_paraphrase", "fact_hot_take",
            "story_first", "mini_story", "tarot_card",
        }
    else:
        allowed = {
            item for item in template_ids()
            if item not in ("fan_art_appreciation", "poll_prompt")
        }
    pool = [item for item in base if item in allowed]
    if pool:
        return pool
    # Fall back to any length-compatible template when the kind/length combo is
    # unusual (for example a long quiz), so callers always get a valid id.
    return base or template_ids()


def choose_structure_for_kind(
    rng: random.Random,
    kind: str,
    length_class: str = "medium",
    *,
    exclude: Iterable[str] = (),
    recent: Iterable[str] = (),
) -> str:
    """Pick a kind-appropriate, length-compatible, non-adjacent template."""
    excluded = {str(x) for x in exclude if x}
    recent_set = {str(x) for x in recent if x}
    pool = [
        item for item in allowed_templates_for_kind(kind, length_class)
        if item not in excluded
    ]
    if not pool:
        pool = allowed_templates_for_kind(kind, length_class)
    fresh = [item for item in pool if item not in recent_set]
    return rng.choice(fresh or pool)


def choose_structure_for_length(
    rng: random.Random,
    length_class: str,
    *,
    exclude: Iterable[str] = (),
    recent: Iterable[str] = (),
) -> str:
    excluded = {str(x) for x in exclude if x}
    recent_set = {str(x) for x in recent if x}
    pool = [
        item for item in template_ids()
        if item not in excluded and template_fits_length(item, length_class)
    ]
    if not pool:
        return choose_structure(rng, exclude=excluded, recent=recent)
    fresh = [item for item in pool if item not in recent_set]
    return rng.choice(fresh or pool)
