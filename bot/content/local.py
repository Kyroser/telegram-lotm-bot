"""Build local (no-LLM) posts: lore, trivia, quiz and extra story formats.

Every local draft is rendered with an assigned angle, one of the 12+ structure
templates, and a length class (short / medium / long). The hard variety rules
(caps, cooldowns, quality, similarity, adjacency) live in
:mod:`bot.content.diversity`; collect.py passes a DiversityTracker in so local
drafts obey exactly the same rules as LLM posts. When an LLM key is available,
collect.py later expands these drafts using live wiki text + data/lore.json.
"""

from __future__ import annotations

import logging
import random
from datetime import date, datetime
from typing import Any
from urllib.parse import quote

from bot.config import Config
from bot.content.angles import AngleBank
from bot.content.diversity import (
    best_entity,
    known_entities_from_lore,
    length_target,
    topic_entity,
)
from bot.content.lore_bank import LoreBank
from bot.content.structures import choose_structure_for_kind, get_template
from bot.llm.base import normalize_spoiler, sanitize_hashtags
from bot.models import KIND_LABELS_FA, QueuePost
from bot.utils import short_hash, to_iso, truncate

log = logging.getLogger(__name__)

EXTRA_KINDS = (
    "if_liked", "top5", "this_day", "mini_theory", "versus", "sequence_ladder", "poll",
)
BANK_KIND = {
    "if_liked": "lore_pathway",
    "top5": "lore_character",
    "this_day": "trivia",
    "mini_theory": "trivia",
    "versus": "lore_character",
    "sequence_ladder": "lore_pathway",
    "poll": "lore_pathway",
}


def _wiki_base(cfg: Config) -> str:
    return str(cfg.get("sources.fandom.base_url") or "https://lordofthemysteries.fandom.com").rstrip("/")


def _wiki_url(cfg: Config, title: str) -> str:
    safe = "()_-,.'"
    return f"{_wiki_base(cfg)}/wiki/{quote(title.replace(' ', '_'), safe=safe)}"


def _body_limit(cfg: Config) -> int:
    return max(600, cfg.get_int("content.local_max_chars", 1400))


def _depth(cfg: Config) -> int:
    try:
        return max(1, min(3, int(cfg.get("content.lore_depth", 2))))
    except (TypeError, ValueError):
        return 2


def _angles(cfg: Config) -> AngleBank:
    try:
        return AngleBank.load(cfg.path("angles"))
    except Exception:
        return AngleBank({})


def _direct_angle(cfg: Config, bank: AngleBank | None, kind: str, entity: str,
                  seed: str) -> tuple[str, str]:
    bank = bank or _angles(cfg)
    entries = bank.entries(kind)
    if not entries:
        return "", ""
    if not str(entity or "").strip():
        no_placeholder = [entry for entry in entries if "{entity}" not in entry["text"]]
        if no_placeholder:
            entries = no_placeholder
    rng = random.Random(short_hash(seed, kind, entity, length=20))
    chosen = rng.choice(entries)
    return str(chosen.get("id") or ""), bank.render_text(chosen, entity)


def _make_post(
    *,
    cfg: Config,
    kind: str,
    topic: dict[str, Any],
    day: date,
    now: datetime,
    hook_title: str,
    body: str,
    tags: list[str],
    source_url: str,
    source_title: str,
    credit: str,
    poll: dict[str, Any] | None = None,
    spoiler: str | None = None,
) -> QueuePost:
    topic_id = str(topic.get("id") or "topic")
    max_tags = max(0, min(3, cfg.get_int("content.diversity.max_hashtags", 3)))
    hashtags = sanitize_hashtags(
        tags,
        [str(h) for h in cfg.get_list("content.default_hashtags")],
        minimum=0,
        maximum=max_tags,
    )
    entity = topic_entity(topic) or source_title or ""
    return QueuePost(
        id=f"{day.isoformat()}-{kind}-{topic_id}-{short_hash(day.isoformat(), kind, topic_id, length=4)}",
        day=day.isoformat(),
        kind=kind,
        source="local",
        source_id=f"local:{kind}:{topic_id}",
        source_url=source_url,
        source_title=source_title,
        credit=credit,
        hook_title=hook_title,
        body=body,
        spoiler_level=normalize_spoiler(spoiler if spoiler is not None else topic.get("spoiler", "anime")),
        hashtags=hashtags,
        scheduled_at="",
        created_at=to_iso(now),
        image_url=None,
        poll=poll,
        source_score=0.0,
        entity=entity,
        format_label=KIND_LABELS_FA.get(kind, kind),
    )


# ---------------------------------------------------------------------------
# Raw builders (always styled through _finish_local so no fixed old template
# can leak back in).
# ---------------------------------------------------------------------------
def _base_lore_post(cfg: Config, bank, kind: str, topic: dict[str, Any],
                    day: date, now: datetime) -> QueuePost:
    name_fa = str(topic.get("name_fa") or topic.get("name_en") or (
        "مسیر" if kind in ("lore_pathway", "sequence_ladder") else
        "شخصیت" if kind == "lore_character" else
        "این نکته" if kind == "trivia" else "موضوع"
    ))
    name_en = str(topic.get("name_en") or name_fa)
    tags = [str(t) for t in topic.get("tags", [])]
    return _make_post(
        cfg=cfg,
        kind=kind,
        topic=topic,
        day=day,
        now=now,
        hook_title=name_fa,
        body=str(topic.get("summary_fa") or topic.get("text_fa") or ""),
        tags=tags,
        source_url=_wiki_url(cfg, name_en),
        source_title=name_en,
        credit="ویکی لرد آو د میستریز",
    )


def pathway_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime,
                 *, bank: Any = None, tracker: Any = None, angles: AngleBank | None = None,
                 rng: random.Random | None = None) -> QueuePost:
    post = _base_lore_post(cfg, bank, "lore_pathway", topic, day, now)
    return _finish_local(cfg, post, bank, topic, day, tracker=tracker, angles=angles, rng=rng)


def character_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime,
                   *, bank: Any = None, tracker: Any = None, angles: AngleBank | None = None,
                   rng: random.Random | None = None) -> QueuePost:
    post = _base_lore_post(cfg, bank, "lore_character", topic, day, now)
    return _finish_local(cfg, post, bank, topic, day, tracker=tracker, angles=angles, rng=rng)


def trivia_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime,
                *, bank: Any = None, tracker: Any = None, angles: AngleBank | None = None,
                rng: random.Random | None = None) -> QueuePost:
    post = _base_lore_post(cfg, bank, "trivia", topic, day, now)
    text = str(topic.get("text_fa") or "")
    post.hook_title = truncate(text or "یک نکته‌ی کوچک", 70)
    post.body = text
    return _finish_local(cfg, post, bank, topic, day, tracker=tracker, angles=angles, rng=rng)


def quiz_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime,
              *, bank: Any = None, tracker: Any = None, angles: AngleBank | None = None,
              rng: random.Random | None = None) -> QueuePost | None:
    question = str(topic.get("question_fa") or "").strip()
    options = [str(o).strip() for o in topic.get("options_fa", []) if str(o).strip()]
    if len(question) < 3 or len(options) < 2:
        return None
    correct = int(topic.get("correct", 0) or 0)
    if correct < 0 or correct >= len(options):
        correct = 0
    explanation = str(topic.get("explanation_fa") or "").strip()[:200]
    poll = {
        "type": "quiz",
        "question": question[:300],
        "options": [o[:100] for o in options[:10]],
        "correct_option_id": correct,
        "explanation": explanation,
    }
    post = _make_post(
        cfg=cfg, kind="quiz", topic=topic, day=day, now=now,
        hook_title="کوییز سریع لرد آو د میستریز",
        body="یک سؤال کوتاه؛ جواب را با حدس اولت انتخاب کن.",
        tags=[],
        source_url="",
        source_title=question,
        credit="",
        poll=poll,
        spoiler=topic.get("spoiler", "anime"),
    )
    return _finish_local(cfg, post, bank or LoreBank({}), topic, day,
                         tracker=tracker, angles=angles, rng=rng)


def _extra_base(kind: str, cfg: Config, bank, state, day: date, now: datetime,
                topic: dict[str, Any]) -> QueuePost | None:
    if kind == "poll":
        return _poll_post(cfg, bank, day, now)
    base_kind = BANK_KIND.get(kind, kind)
    if topic is None:
        topic = bank.pick(base_kind, state, day)
    if not topic:
        return None
    name = str(topic.get("name_fa") or topic.get("name_en") or "")
    if kind == "top5":
        source_title = "Lord of the Mysteries Wiki"
        source_url = _wiki_url(cfg, source_title)
        title = "پنج چهره‌ی به‌یادماندنی"
    elif kind == "this_day":
        source_title = "Lord of the Mysteries Wiki"
        source_url = _wiki_url(cfg, source_title)
        title = "مرور کوتاه یک نکته"
    elif kind == "mini_theory":
        source_title = "Lord of the Mysteries Wiki"
        source_url = _wiki_url(cfg, source_title)
        title = "یک حدس طرفدارانه"
    elif kind == "if_liked":
        source_title = str(topic.get("name_en") or name)
        source_url = _wiki_url(cfg, source_title)
        title = f"اگر {name} را دوست داشتی"
    elif kind == "versus":
        source_title = str(topic.get("name_en") or name)
        source_url = _wiki_url(cfg, source_title)
        title = f"{name} در برابر یک انتخاب دیگر"
    else:  # sequence_ladder
        source_title = str(topic.get("name_en") or name)
        source_url = _wiki_url(cfg, source_title)
        title = f"نردبان سکانس {name}"
    return _make_post(
        cfg=cfg, kind=kind, topic=topic, day=day, now=now,
        hook_title=title,
        body=str(topic.get("summary_fa") or topic.get("text_fa") or ""),
        tags=[],
        source_url=source_url,
        source_title=str(source_title),
        credit="ویکی لرد آو د میستریز",
        spoiler=topic.get("spoiler", "anime"),
    )


def _extra_post(
    kind: str,
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    topic: dict[str, Any] | None = None,
    *,
    tracker: Any = None,
    angles: AngleBank | None = None,
    rng: random.Random | None = None,
) -> QueuePost | None:
    if kind == "poll":
        post = _poll_post(cfg, bank, day, now)
        if not post:
            return None
        topic = topic or _find_topic(bank, post) or {}
        return _finish_local(cfg, post, bank, topic, day, tracker=tracker, angles=angles, rng=rng)
    base_kind = BANK_KIND.get(kind, kind)
    if topic is None:
        if tracker is not None:
            topic = tracker.pick_topic(bank, base_kind, day)
        else:
            topic = bank.pick(base_kind, state, day)
    if not topic:
        return None
    post = _extra_base(kind, cfg, bank, state, day, now, topic)
    if not post:
        return None
    return _finish_local(cfg, post, bank, topic, day, tracker=tracker, angles=angles, rng=rng)


def _poll_post(cfg: Config, bank, day: date, now: datetime) -> QueuePost | None:
    pathways = bank.entries("lore_pathway")
    if len(pathways) < 2:
        return None
    seed = int(short_hash(day.isoformat(), "poll", length=8), 16)
    selected = []
    for offset in range(min(4, len(pathways))):
        selected.append(pathways[(seed + offset * 3) % len(pathways)])
    options: list[str] = []
    for entry in selected:
        option = str(entry.get("name_fa") or entry.get("name_en") or "?")[:100]
        if option not in options:
            options.append(option)
    if len(options) < 2:
        return None
    topic = selected[0]
    poll = {
        "type": "regular",
        "question": "این هفته کدام مسیر را برای یک شروع تازه انتخاب می‌کنید؟",
        "options": options[:10],
    }
    return _make_post(
        cfg=cfg, kind="poll", topic=topic, day=day, now=now,
        hook_title="نظرسنجی هفته: کدام مسیر؟",
        body="بین مسیرهای این نظرسنجی کدام‌یک بیشتر دلت را می‌برد؟",
        tags=[],
        source_url="",
        source_title="نظرسنجی هفته",
        credit="",
        poll=poll,
        spoiler="none",
    )


# ---------------------------------------------------------------------------
# Template-driven local renderer
# ---------------------------------------------------------------------------
def _find_topic(bank, post: QueuePost) -> dict[str, Any]:
    source_id = str(post.source_id or "")
    topic_id = source_id.rsplit(":", 1)[-1] if ":" in source_id else ""
    if not topic_id or bank is None:
        return {}
    for kind in ("lore_pathway", "lore_character", "trivia", "quiz"):
        for entry in bank.entries(kind):
            if str(entry.get("id") or "") == topic_id:
                return entry
    return {}


def _topic_names(topic: dict[str, Any], post: QueuePost) -> tuple[str, str]:
    explicit = str(
        topic.get("name_fa") or topic.get("name_en") or topic.get("title") or ""
    ).strip()
    if explicit:
        name = explicit
    elif post.entity:
        name = post.entity
    elif post.kind == "quiz":
        name = "این سؤال"
    elif post.kind in ("trivia", "this_day", "mini_theory"):
        name = "این نکته"
    else:
        name = str(post.source_title or "این موضوع").strip()
    if not name or name in ("موضوع", "—"):
        name = "این موضوع"
    name_en = str(topic.get("name_en") or name).strip()
    return name, name_en


def _facts_for_topic(post: QueuePost, topic: dict[str, Any]) -> dict[str, str]:
    kind = post.kind
    name, _ = _topic_names(topic, post)
    summary = str(
        topic.get("summary_fa") or topic.get("text_fa") or topic.get("role_fa") or ""
    ).strip()
    role = str(topic.get("role_fa") or "").strip()
    seq9 = str(topic.get("seq9_fa") or topic.get("seq9_en") or "").strip()
    notable = str(topic.get("notable_fa") or "").strip()
    if kind == "lore_pathway":
        return {"name": name, "summary": summary or f"«{name}» یکی از مسیرهای جهان لرد آو د میستریز است.",
                "role": role, "seq9": seq9, "notable": notable}
    if kind == "lore_character":
        return {"name": name, "summary": summary or f"«{name}» یکی از چهره‌های جهان لرد آو د میستریز است.",
                "role": role, "seq9": seq9, "notable": notable}
    if kind in ("trivia", "quiz"):
        text = str(topic.get("text_fa") or summary or f"یک نکته‌ی کوچک درباره‌ی {name}.").strip()
        question = str(topic.get("question_fa") or "").strip()
        return {"name": name, "summary": text or question, "role": role, "seq9": seq9,
                "notable": notable, "question": question}
    return {"name": name, "summary": summary or f"یک نکته‌ی کوچک درباره‌ی {name}.",
            "role": role, "seq9": seq9, "notable": notable}


def _local_title(kind: str, template_id: str, name: str, angle_text: str, facts: dict[str, str]) -> str:
    angle_short = truncate(" ".join(angle_text.split()), 68, suffix="…") if angle_text else ""
    titles = {
        "story_first": f"یک لحظه در سایه‌ی {name}",
        "question_first": angle_short or f"درباره‌ی {name} چه فکری می‌کنی؟",
        "listicle": f"سه نکته‌ی کوتاه درباره‌ی {name}",
        "dialogue": f"گفت‌وگوی طرفدارانه درباره‌ی {name}",
        "quote_paraphrase": f"فکر کوتاه: {name}",
        "fact_hot_take": f"{name}؛ یک واقعیت و یک نظر",
        "myth_vs_truth": f"افسانه و واقعیت درباره‌ی {name}",
        "ranking": f"رتبه‌بندی سلیقه‌ای {name}",
        "mini_story": f"داستانک طرفدارانه: {name}",
        "letter": f"نامه‌ای طرفدارانه به {name}",
        "tarot_card": f"کارت تاروت امروز و {name}",
        "three_lines": angle_short or f"یک خط درباره‌ی {name}",
        "poll_prompt": angle_short or f"نظرت درباره‌ی {name} چیست؟",
        "fan_art_appreciation": f"فن‌آرت امروز: {name}",
    }
    if kind in ("quiz", "poll"):
        return titles.get(template_id) or angle_short or f"کوییز و نظرسنجی {name}"
    if template_id == "fan_art_appreciation":
        return f"فن‌آرت امروز: {name}"
    if kind in ("if_liked",):
        return truncate(f"اگر {name} را دوست داشتی: {angle_short}".strip(), 86, suffix="…")
    if kind in ("top5",):
        return truncate(f"پنج‌تای سلیقه‌ای: {name} | {angle_short}".strip(), 86, suffix="…")
    if kind == "sequence_ladder":
        return truncate(f"نردبان سکانس {name} | {angle_short}".strip(), 86, suffix="…")
    if kind == "versus":
        return truncate(f"روبه‌رو: {name} | {angle_short}".strip(), 86, suffix="…")
    if kind in ("this_day",):
        return truncate(f"این روز: {angle_short}".strip(), 86, suffix="…")
    if kind in ("mini_theory",):
        return truncate(f"نظریه‌ی کوچک: {angle_short}".strip(), 86, suffix="…")
    title = titles.get(template_id, angle_short or f"نکته‌ای درباره‌ی {name}")
    return truncate(" ".join(title.split()), 86, suffix="…")


def _reflection_lines(kind: str, name: str, angle_text: str) -> list[str]:
    lines = [
        f"راستش برای من جذابیت {name} فقط در قدرتش نیست؛ در همین فاصله‌ی بین ظاهر آرام و انتخاب‌های سنگینش است.",
        "اگر تازه وارد این جهان شده‌ای، لازم نیست همه‌ی نام‌ها را حفظ کنی؛ کافی است چند قانون ساده را بگیری و بقیه را آرام کشف کنی.",
        "نظر شخصی‌ام این است که بخش زیادی از لذت این داستان در همین حدس‌ها و گفت‌وگوهای طرفدارانه است، نه در حفظ‌کردن جزئیات.",
        "این‌ها برداشت و سلیقه‌ی کانال است؛ اگر با نظرت جور نبود، خوشحال می‌شویم در دلایلش با ما بحث کنی.",
    ]
    if angle_text:
        lines.append(f"پیام اصلی این پست همین زاویه بود: {angle_text}")
    return lines


def _closing_variants(kind: str, name: str, angle_text: str, template_id: str,
                      rng: random.Random) -> list[str]:
    """Different closing shapes so consecutive posts never end the same way."""
    statement = [
        f"به نظر من {name} هنوز جای حرف‌های زیادی دارد؛ همین حدس‌ها بخش قشنگ ماجراست.",
        f"این برداشت شخصی کانال است و می‌شود راحت با آن مخالفت کرد.",
        f"جزئیات کوچک {name} را باید آرام‌آرام کشف کرد، نه با عجله.",
        f"تا اینجا فقط لبه‌ی ماجرای {name} را دیدیم؛ بقیه‌اش با خودت.",
    ]
    question = [
        f"تو کدام برداشت را از {name} داری؟",
        f"اگر جای {name} بودی، چه انتخابی می‌کردی؟",
        f"کدام جزئیات {name} برایت تازه بود؟",
    ]
    closing_mode = get_template(template_id).get("closing", "open")
    if closing_mode == "statement" or template_id in ("dialogue", "letter"):
        return statement
    if closing_mode == "opinion":
        return statement + question[:1]
    if template_id in ("question_first", "poll_prompt"):
        return statement
    # Open endings alternate between a statement and a specific question.
    return statement + question


def _medium_filler_lines(kind: str, name: str, facts: dict[str, str], rng: random.Random) -> list[str]:
    options = [
        "نکته‌ی جالب اینکه قوانین این جهان همیشه آن‌قدر که فکر می‌کنی ساده نیستند؛ یک جزئیات کوچک می‌تواند مسیر کل ماجرا را عوض کند.",
        f"وقتی درباره‌ی {name} حرف می‌زنیم، بهتر است فقط به برچسب‌های سطحی بسنده نکنیم و به انتخاب‌های کوچکش هم دقت کنیم.",
        "بعضی از این نکته‌ها اول بی‌اهمیت به نظر می‌رسند، اما وقتی کنار هم می‌گذاریمشان تصویر کامل‌تری از داستان می‌سازند.",
        "برای کسی که تازه وارد دنیای مه شده، همین جزئیات کوچک بهترین راه برای فهمیدن حال‌وهوای داستان‌اند.",
    ]
    rng.shuffle(options)
    return options


def style_local_post(
    cfg: Config,
    post: QueuePost,
    bank,
    template_id: str,
    angle_text: str,
    length_class: str,
    rng: random.Random | None = None,
    *,
    topic: dict[str, Any] | None = None,
) -> QueuePost:
    """Render a local draft with the assigned structure/length/angle."""
    rng = rng or random.Random(short_hash(post.id, template_id, length_class, length=16))
    template_info = get_template(template_id)
    template_id = template_info.get("id", template_id or "fact_hot_take")
    topic = topic or _find_topic(bank, post)
    facts = _facts_for_topic(post, topic)
    name = facts["name"]
    summary = facts["summary"]
    role = facts.get("role") or ""
    seq9 = facts.get("seq9") or ""
    notable = facts.get("notable") or ""
    angle = (angle_text or "").strip()
    if not angle:
        angle = f"چه چیزی در {name} ارزش یک نگاه دوباره را دارد؟"
    angle_core = angle.rstrip("؟?!. ")

    if post.kind == "quiz":
        # The native Telegram quiz poll carries the question/options/answer;
        # the message body only introduces it and must never leak the answer.
        body = "\n".join([
            angle or "یک سؤال سریع از جهان لرد آو د میستریز.",
            "جواب را با حدس اولت انتخاب کن؛ بعد از رأی‌گیری توضیح کوتاه را می‌بینی.",
        ])
        _low, high = length_target(cfg, "short")
        if len(body) > max(60, high):
            body = truncate(body, max(60, high), suffix="…")
    elif length_class == "short":
        short_lines = {
            "three_lines": [angle, f"یک نکته: {truncate(summary, 120)}"],
            "poll_prompt": [angle, "رأی‌ات را بزن یا دلیلت را کوتاه بنویس."],
            "fan_art_appreciation": [
                f"فن‌آرت امروز درباره‌ی {name}.",
                "نگاهم را واقعاً گیر انداخت؛ دست هنرمندش درد نکند.",
            ],
            "question_first": [angle, f"برداشت من: {truncate(summary, 110)}"],
            "fact_hot_take": [f"یک واقعیت: {truncate(summary, 120)}", f"نظر من: {angle}"],
            "quote_paraphrase": [
                f"«{truncate(summary, 110)}»",
                f"و این دقیقاً همان جایی است که {name} جذاب می‌شود.",
            ],
            "tarot_card": [f"کارت امروز: {name}.", f"معنی نمادینش برای من: {angle}"],
        }
        lines = short_lines.get(template_id) or [angle, truncate(summary, 130)]
        body = "\n".join(line for line in lines if line.strip())
        _low, high = length_target(cfg, "short")
        if len(body) > max(60, high):
            body = truncate(body, max(60, high), suffix="…")
    else:
        if template_id == "story_first":
            parts = [
                f"مه روی خیابان‌های سنگ‌فرش‌شده نشسته و سکوت شهر انگار منتظر یک اتفاق کوچک است. "
                f"در همین حال‌وهوا سراغ «{name}» می‌رویم: {angle}",
                summary,
                "آنچه مرا در این بخش گیر می‌اندازد، همین ترکیب آرامش ظاهری و نشانه‌های ریز خطر است؛ "
                "انگار هر جزئیات کوچک قرار است بعداً به کار بیاید.",
            ]
        elif template_id == "question_first":
            parts = [
                angle if angle.endswith(("؟", "?")) else f"{angle}؟",
                summary,
                f"پاسخ کوتاه من این است که {name} را نباید فقط با یک برچسب ساده رد کرد؛ "
                "جزئیات همین موضوع کمک می‌کند تصویر کامل‌تری ببینیم.",
            ]
        elif template_id == "listicle":
            items = [summary]
            if seq9:
                items.append(f"سکانس ۹ این مسیر «{seq9}» است؛ همین نام اولین تصویر را از حال‌وهوای مسیر می‌سازد.")
            if notable:
                items.append(f"چهره‌های آشنای این مسیر: {notable}.")
            if role:
                items.append(f"نقش کوتاه: {role}.")
            while len(items) < 3:
                items.append("برای فهمیدن عمق ماجرا، بهتر است سراغ خود داستان بروی و با مه پیش بروی.")
            parts = [f"یک فهرست کوتاه از نکته‌هایی که درباره‌ی «{name}» برایم مهم‌اند:"]
            parts.extend(f"{index}. {item}" for index, item in enumerate(items[:4], 1))
            parts.append(f"نگاه من به این زاویه: {angle}")
        elif template_id == "dialogue":
            parts = [
                f"(گفت‌وگوی طرفدارانه و ساختگی — نه نقل‌قول رسمی داستان)\n"
                f"— تازه‌کار: واقعاً {name} چرا این‌قدر بحث‌برانگیز است؟\n"
                f"— طرفدار قدیمی: {summary}\n"
                f"— تازه‌کار: پس داستانش فقط درباره‌ی قدرت نیست؟\n"
                f"— طرفدار قدیمی: دقیقاً؛ به همین دلیل هم {angle}",
                "برای من جذابیت این گفت‌وگو در همین است که هیچ‌کدام لازم نیست ادعای قطعی کنیم؛ "
                "فقط از زاویه‌های مختلف نگاه می‌کنیم.",
            ]
        elif template_id == "quote_paraphrase":
            parts = [
                "یک فکر کوتاه: گاهی برای شناختن یک بخش از این داستان، کافی است یک جمله‌ی ساده را جدی بگیریم.",
                summary,
                f"اگر این فکر را به «{name}» وصل کنیم، سؤال اصلی دقیقاً همین می‌شود: {angle}",
            ]
        elif template_id == "myth_vs_truth":
            parts = [
                f"افسانه‌ی رایج: خیلی‌ها فکر می‌کنند «{name}» را می‌شود با یک برچسب کوتاه شناخت.",
                f"واقعیتِ داده‌ها: {summary}",
                f"نتیجه‌ی من: به همین دلیل هم {angle}",
            ]
        elif template_id == "ranking":
            parts = [
                f"یک رتبه‌بندی سلیقه‌ای و صادقانه درباره‌ی «{name}» (نه حکم رسمی داستان):",
                f"۱) فضاسازی و حس‌وحال: {truncate(summary, 140)}",
                f"۲) نکته‌ی ماندگار: {seq9 or role or notable or 'جزئیات کوچکی که ذهن را درگیر می‌کند.'}",
                f"۳) حال‌وهوای طرفدارانه: {angle}",
                "هر کسی می‌تواند این ترتیب را عوض کند؛ همین تفاوت سلیقه است که گفت‌وگو را شیرین می‌کند.",
            ]
        elif template_id == "mini_story":
            parts = [
                f"(داستانک طرفدارانه — ساخته‌ی ذهن یک طرفدار، نه رویداد رسمی)\n"
                f"چراغ‌های خیابان کم‌نور شده‌اند و بوی باران روی سنگ‌فرش مانده است. "
                f"کسی در دفترچه‌اش یک اسم را زیر خط می‌کشد: «{name}». {summary}",
                f"بیرون، مه کمی کنار می‌رود و یک پرسش تازه جا می‌ماند: {angle}",
            ]
        elif template_id == "letter":
            parts = [
                f"نامه‌ی طرفدارانه (ساختگی، نه متن رسمی داستان):\n"
                f"«{name} عزیز، می‌نویسم چون هنوز هم {angle} و هنوز هم درباره‌ات فکر می‌کنم. {summary}",
                "با احترام، یک خواننده‌ی کنجکاو که هنوز منتظر جواب بعضی سؤال‌هاست.»",
            ]
        elif template_id == "tarot_card":
            parts = [
                f"یک کارت تاروت طرفدارانه برای امروز: «{name}».\n"
                f"معنی نمادین این کارت برای من، ایستادن در نقطه‌ی میان دانستن و هنوز ندانستن است. {summary}",
                f"پیام کوتاه کارت: {angle}",
            ]
        elif template_id == "fan_art_appreciation":
            parts = [
                f"فن‌آرت امروز درباره‌ی «{name}»؛ {angle}",
                summary,
                "این دو خط فقط تحسین صادقانه‌ی یک طرفدار است؛ اگر هنرمند را می‌شناسی، اسمش را برایمان بنویس.",
            ]
        else:  # fact_hot_take fallback
            parts = [
                f"یک واقعیت کوتاه: {summary}",
                f"حالا نظر صادقانه‌ی من: {angle}. این یک برداشت شخصی است، نه حکم قطعی داستان.",
            ]
        if length_class == "long":
            parts.extend(_reflection_lines(post.kind, name, angle))
            extra_bits = []
            if seq9:
                extra_bits.append(f"سکانس ۹ این مسیر «{seq9}» است و اولین پله‌ی مسیر را معرفی می‌کند.")
            if role:
                extra_bits.append(f"نقش او در داستان: {role}.")
            if notable and notable != "—":
                extra_bits.append(f"چهره‌های آشنای مرتبط: {notable}.")
            if extra_bits:
                parts.append(" ".join(extra_bits))
            parts.append(
                "برای خواندن این پست عجله نکن؛ بیشتر از خود داستان، گفت‌وگو درباره‌ی انگیزه‌ها و انتخاب‌هاست که آدم را نگه می‌دارد."
            )
        else:
            parts.append(
                "این برداشت شخصی کانال است؛ اگر زاویه‌ی دیگری داری، خوشحال می‌شویم بشنویم."
            )
        # Ensure medium posts land in their configured 400-700 char target.
        _low, high = length_target(cfg, length_class)
        body = "\n\n".join(part.strip() for part in parts if part and part.strip())
        if length_class == "medium" and len(body) < _low:
            for line in _medium_filler_lines(post.kind, name, facts, rng):
                if len(body) >= _low:
                    break
                body += "\n\n" + line
        if length_class == "long" and len(body) < _low:
            for line in _reflection_lines(post.kind, name, angle):
                if len(body) >= _low:
                    break
                if line not in body:
                    body += "\n\n" + line
        closings = _closing_variants(post.kind, name, angle, template_id, rng)
        closing = rng.choice(closings)
        if closing and closing not in body:
            body += "\n\n" + closing
        max_chars = max(600, cfg.get_int("content.local_max_chars", 1400))
        cap = min(max_chars, max(high, int(_low * 1.15)) + 150)
        if len(body) > cap and length_class != "long":
            body = truncate(body, cap, suffix="…")

    post.hook_title = _local_title(post.kind, template_id, name, angle, facts)
    post.body = body
    # Vary hashtag usage: 0 is normal, never more than the configured max.
    max_tags = max(0, min(3, cfg.get_int("content.diversity.max_hashtags", 3)))
    existing = [tag for tag in (post.hashtags or []) if str(tag).startswith("#")]
    roll = rng.random()
    if length_class == "short":
        keep = 0 if roll < 0.70 else 1
    elif length_class == "long":
        keep = 1 if roll < 0.55 else 2
    else:
        keep = 0 if roll < 0.35 else (1 if roll < 0.85 else 2)
    post.hashtags = existing[: min(max_tags, keep)]
    post.length_class = length_class
    post.template = template_id
    post.format_label = KIND_LABELS_FA.get(post.kind, post.kind)
    return post


def _finish_local(
    cfg: Config,
    post: QueuePost,
    bank,
    topic: dict[str, Any],
    day: date,
    *,
    tracker: Any = None,
    angles: AngleBank | None = None,
    rng: random.Random | None = None,
) -> QueuePost:
    rng = rng or random.Random(short_hash(post.id, "local", length=20))
    angles = angles or _angles(cfg)
    if tracker is not None:
        entity = _local_entity(topic, post, bank)
        meta = tracker.plan_meta(post.kind, entity)
        post.entity = entity
        post.angle_id = str(meta.get("angle_id") or "")
        post.angle_text = str(meta.get("angle_text") or "")
        length_class = str(meta.get("length_class") or "medium")
        template_id = str(meta.get("template") or "")
    else:
        entity = _local_entity(topic, post, bank)
        post.entity = entity
        length_class = "medium" if post.kind not in ("quiz", "poll") else "short"
        template_id = choose_structure_for_kind(rng, post.kind, length_class)
        angle_id, angle_text = _direct_angle(cfg, angles, post.kind, entity, post.id)
        post.angle_id = angle_id
        post.angle_text = angle_text
    if not post.angle_text:
        post.angle_text = f"چه چیزی در {entity or 'این موضوع'} ارزش یک نگاه دوباره را دارد؟"
    post = style_local_post(
        cfg, post, bank, template_id, post.angle_text, length_class, rng=rng, topic=topic,
    )
    post.entity = entity or post.entity
    if post.kind == "poll" and post.poll:
        post.poll["question"] = truncate(
            str(post.poll.get("question") or post.angle_text or "کدام را انتخاب می‌کنی؟"), 300,
        )
    refresh_local_style(post)
    return post


def refresh_local_style(post: QueuePost) -> QueuePost:
    from bot.content.diversity import refresh_style_fields
    return refresh_style_fields(post)


def _local_entity(topic: dict[str, Any], post: QueuePost, bank) -> str:
    kind = post.kind
    if kind == "poll":
        return "نظرسنجی هفته"
    if kind in ("trivia", "this_day", "mini_theory", "quiz"):
        text = " ".join(
            str(topic.get(key) or "")
            for key in ("text_fa", "summary_fa", "question_fa", "explanation_fa")
        )
        text += " " + " ".join(str(opt) for opt in (topic.get("options_fa") or []))
        if bank is not None and hasattr(bank, "entries"):
            known = known_entities_from_lore(bank)
            found = best_entity(text, known)
            if found:
                return found
        return ""
    return topic_entity(topic).strip()


# ---------------------------------------------------------------------------
# Public planners used by collect.py
# ---------------------------------------------------------------------------
BUILDERS = {
    "lore_pathway": pathway_post,
    "lore_character": character_post,
    "trivia": trivia_post,
    "quiz": quiz_post,
}


def _build_one(
    kind: str,
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    *,
    tracker: Any = None,
    angles: AngleBank | None = None,
    rng: random.Random | None = None,
    topic: dict[str, Any] | None = None,
) -> QueuePost | None:
    if kind not in BUILDERS and kind != "poll" and topic is None:
        base_kind = BANK_KIND.get(kind, kind)
        if tracker is not None:
            topic = tracker.pick_topic(bank, base_kind, day)
        else:
            topic = bank.pick(base_kind, state, day)
        if not topic:
            return None
    elif kind in BUILDERS and topic is None:
        if tracker is not None:
            topic = tracker.pick_topic(bank, kind, day)
        else:
            topic = bank.pick(kind, state, day)
        if not topic:
            return None
    try:
        if kind in BUILDERS:
            builder = BUILDERS[kind]
            return builder(
                cfg, topic, day, now, bank=bank, tracker=tracker,
                angles=angles, rng=rng,
            )
        return _extra_post(
            kind, cfg, bank, state, day, now, topic=topic,
            tracker=tracker, angles=angles, rng=rng,
        )
    except Exception as exc:
        log.warning("[local] failed to build %s: %s", kind, exc)
        return None


def _similarity_corpus_for(tracker: Any, state: Any) -> list[dict[str, str]]:
    if tracker is None:
        return []
    try:
        from bot.content.diversity import similarity_corpus
        return similarity_corpus(tracker.cfg, state, tracker.queue)
    except Exception:
        return []


def build_local_posts(
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    mix: dict[str, int],
    *,
    tracker: Any = None,
    angles: AngleBank | None = None,
    rng: random.Random | None = None,
) -> list[QueuePost]:
    angles = angles or _angles(cfg)
    rng = rng or random.Random(short_hash(day.isoformat(), "local-build", length=20))
    posts: list[QueuePost] = []
    corpus = _similarity_corpus_for(tracker, state)
    for kind in list(BUILDERS.keys()) + list(EXTRA_KINDS):
        count = max(0, int(mix.get(kind, 0)))
        for _ in range(count):
            if tracker is not None and not tracker.can_add_kind(kind):
                log.info("[local] skip %s: cap reached", kind)
                break
            post = _build_one(
                kind, cfg, bank, state, day, now, tracker=tracker, angles=angles, rng=rng,
            )
            if not post:
                break
            if not _accept_local(cfg, post, tracker, state, corpus, posts):
                break
            posts.append(post)
    weekday = cfg.get_int("content.weekly_poll_weekday", 4)
    if day.weekday() == weekday and int(mix.get("poll", 0)) == 0:
        if tracker is None or tracker.can_add_kind("poll"):
            poll = _build_one("poll", cfg, bank, state, day, now, tracker=tracker, angles=angles, rng=rng)
            if poll and _accept_local(cfg, poll, tracker, state, corpus, posts):
                posts.append(poll)
    return posts


def build_local_fill(
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    wanted: int,
    existing: list[QueuePost],
    *,
    tracker: Any = None,
    angles: AngleBank | None = None,
    rng: random.Random | None = None,
) -> list[QueuePost]:
    """Fill leftover slots with varied local drafts without breaking hard rules."""
    if wanted <= 0:
        return []
    angles = angles or _angles(cfg)
    rng = rng or random.Random(short_hash(day.isoformat(), "local-fill", length=20))
    seen = {post.source_id for post in existing}
    posts: list[QueuePost] = []
    corpus = _similarity_corpus_for(tracker, state)
    order = list(BUILDERS.keys()) + [k for k in EXTRA_KINDS if k != "poll"]
    target_kind_cap = max(1, (wanted + len(existing)) // 2)
    attempts = 0
    while len(posts) < wanted and attempts < wanted * 4 + 8:
        progressed = False
        attempts += 1
        for kind in order:
            if len(posts) >= wanted:
                break
            if tracker is not None and not tracker.can_add_kind(kind):
                continue
            if sum(1 for p in posts + existing if p.kind == kind) >= max(1, target_kind_cap):
                continue
            post = _build_one(
                kind, cfg, bank, state, day, now, tracker=tracker, angles=angles, rng=rng,
            )
            if not post or post.source_id in seen:
                continue
            if not _accept_local(cfg, post, tracker, state, corpus, posts + existing):
                continue
            seen.add(post.source_id)
            posts.append(post)
            progressed = True
        if not progressed:
            break
    return posts


def _accept_local(
    cfg: Config,
    post: QueuePost,
    tracker: Any,
    state: Any,
    corpus: list[dict[str, str]],
    accepted_extra: list[QueuePost] | None = None,
) -> bool:
    """Quality + similarity + caps guard for local drafts."""
    from bot.content.diversity import score_quality
    from bot.content.similarity import find_most_similar, post_text

    # Hard cap/cooldown check (skip all-caps check when tracker already planned
    # metadata and post not yet registered).
    post.quality_score = score_quality(cfg, post)
    minimum = cfg.get_float("content.min_quality_score", 6.0)
    if post.quality_score < minimum:
        post.last_error = f"quality {post.quality_score:.1f} < {minimum:.1f}"
        log.info("[local] drop %s (%s)", post.id, post.last_error)
        return False
    threshold = cfg.get_float("content.diversity.similarity_threshold", 0.62)
    working = list(corpus)
    working.extend({"id": p.id, "text": post_text(p)} for p in (accepted_extra or []))
    score, other_id = find_most_similar(post_text(post), working, threshold=threshold)
    if score >= threshold:
        post.last_error = f"similar {score:.2f} to {other_id or 'history'}"
        log.info("[local] drop similar %s (%s)", post.id, post.last_error)
        return False
    if tracker is not None:
        ok, reason = tracker.can_add(post)
        if not ok:
            post.last_error = reason
            log.info("[local] drop %s (%s)", post.id, reason)
            return False
        tracker.register(post)
    return True
