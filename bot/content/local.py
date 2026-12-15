"""Build local (no-LLM) posts: lore, trivia, quiz and extra story formats.

Local bodies are intentionally richer now (~800-1400 Persian characters) and
story-like: hook, atmospheric intro, 3-4 key facts, a small detail, a
spoiler-safe teaser and a question for the audience. When an LLM key is
available, collect.py asks the LLM to expand these drafts using live wiki
content + data/lore.json (never copied verbatim).
"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any
from urllib.parse import quote

from bot.config import Config
from bot.llm.base import normalize_spoiler, sanitize_hashtags
from bot.models import QueuePost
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


def _finish_body(cfg: Config, parts: list[str]) -> str:
    body = "\n\n".join(p.strip() for p in parts if p and p.strip())
    limit = _body_limit(cfg)
    if len(body) > limit:
        body = truncate(body, limit, suffix="…")
    return body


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
    hashtags = sanitize_hashtags(tags, [str(h) for h in cfg.get_list("content.default_hashtags")])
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
    )


def pathway_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    name_fa = str(topic.get("name_fa") or topic.get("name_en") or "مسیر")
    summary = str(topic.get("summary_fa") or "")
    seq9 = str(topic.get("seq9_fa") or topic.get("seq9_en") or "—")
    notable = str(topic.get("notable_fa") or "—")
    depth = _depth(cfg)
    parts = [
        f"بعضی مسیرها فقط مجموعه‌ای از قدرت‌ها نیستند؛ بیشتر شبیه یک سبک زندگی‌اند. "
        f"امروز سراغ «{name_fa}» می‌رویم، یکی از ۲۲ مسیر شناخته‌شده‌ی جهان لرد آو د میستریز.",
        summary,
        f"🕰 روایت: سکانس ۹ این مسیر «{seq9}» است و مسیر از همین‌جا شروع به شکل‌دادن به ذهن و توانایی‌های صاحبش می‌کند.\n"
        f"🃏 نکته: چهره‌های آشنای این مسیر: {notable}\n"
        f"🔮 نگاه سریع: انتخاب مسیر در این جهان فقط به قدرت مربوط نیست؛ به تحمل، درک و روش بازیگری فرد هم بستگی دارد.",
        "اگر اهل حدس و گمان باشی، همین جزئیات کوچک‌اند که دنیای پشت مه را زنده می‌کنند؛ "
        "مثل کارت‌هایی که آرام‌آرام رو می‌شوند و هر کدام تعریف تازه‌ای از یک شخصیت می‌سازند.",
        "البته هر مسیر داستان‌های پنهان خودش را دارد و بعضی از آن‌ها را بهتر است آرام‌آرام کشف کرد؛ "
        "پس فعلاً به همین اشاره‌ی کوتاه بسنده می‌کنیم.",
    ]
    if depth >= 3:
        parts.append("پیشنهاد گفت‌وگو: اگر می‌خواستی یک بیدلیور تازه‌کار را با این مسیر آشنا کنی، اول از چه چیزی می‌گفتی؟")
    parts.append(f"نظر شما چیه؟ کدام بخش از مسیر «{name_fa}» برایتان مرموزتر است؟ 🃏")
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="lore_pathway",
        topic=topic,
        day=day,
        now=now,
        hook_title=f"مسیر روز: {name_fa}",
        body=_finish_body(cfg, parts),
        tags=tags,
        source_url=_wiki_url(cfg, str(topic.get("name_en") or name_fa)),
        source_title=str(topic.get("name_en") or name_fa),
        credit="ویکی لرد آو د میستریز",
    )


def character_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    name_fa = str(topic.get("name_fa") or topic.get("name_en") or "شخصیت")
    summary = str(topic.get("summary_fa") or "")
    role = str(topic.get("role_fa") or "چهره‌ای به‌یادماندنی")
    depth = _depth(cfg)
    parts = [
        "در شهرهای مه‌گرفته و خیابان‌های سنگ‌فرش‌شده، بعضی آدم‌ها با یک نگاه ساده لو می‌روند و بعضی‌ها "
        f"سال‌ها بعد هم رازشان تازه است. امروز سراغ «{name_fa}» می‌رویم.",
        summary,
        f"🕰 روایت: نقش او را می‌توان در یک جمله خلاصه کرد: {role}.\n"
        f"🃏 نکته: شخصیت‌های این جهان معمولاً یک‌رویه نیستند؛ همان چیزی که آن‌ها را جذاب و قابل بحث می‌کند "
        "فاصله‌ی میان ظاهر آرام و انتخاب‌های سنگین‌شان است.\n"
        "🔮 نگاه سریع: وقتی از یک چهره‌ی محبوب حرف می‌زنیم، بهتر است فقط به برچسب نقشش بسنده نکنیم و "
        "به تصمیم‌های کوچکش هم دقت کنیم.",
        "شاید جذاب‌ترین بخش ماجرا همین باشد که هر بار که دوباره از این شخصیت می‌خوانیم، "
        "جزئیات تازه‌ای از انگیزه‌ها و ترس‌هایش چشم‌مان را می‌گیرد؛ بدون اینکه لازم باشد چیزی خارج از داستان بسازیم.",
        "فعلاً از جزئیات سنگین‌تر رد می‌شویم تا کسی که تازه وارد مه شده هم بی‌اسپویلر همراه‌مان باشد.",
    ]
    if depth >= 3:
        parts.append("اگر دوست داشتید، فردا می‌توانیم سراغ یک چهره‌ی دیگر از همین دنیا برویم و مقایسه‌شان کنیم.")
    parts.append(f"نظر شما چیه؟ «{name_fa}» را بیشتر با کدام ویژگی‌اش به یاد می‌آورید؟ 🌙")
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="lore_character",
        topic=topic,
        day=day,
        now=now,
        hook_title=f"شخصیت روز: {name_fa}",
        body=_finish_body(cfg, parts),
        tags=tags,
        source_url=_wiki_url(cfg, str(topic.get("name_en") or name_fa)),
        source_title=str(topic.get("name_en") or name_fa),
        credit="ویکی لرد آو د میستریز",
    )


def trivia_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost:
    text = str(topic.get("text_fa") or "")
    depth = _depth(cfg)
    parts = [
        "گاهی یک کوچک‌ترین قاعده‌ی این جهان، کل نگاهت به داستان را عوض می‌کند. "
        "برای دانستنی امروز سراغ نکته‌ای می‌رویم که ارزش یک توقف کوتاه پشت میز مطالعه را دارد.",
        text,
        "🃏 نکته: این نوع جزئیات گرچه ساده به نظر می‌رسند، اما در عمل به ما کمک می‌کنند "
        "رفتار بیدلیورها و مرزهای دنیایشان را بهتر بفهمیم؛ بدون اینکه لازم باشد به اتفاقات بزرگ‌تر گره بخوریم.",
        "🔮 نگاه سریع: اگر تازه‌کار هستی، همین‌جا یک نشانه‌ی خوب است که دنیای این داستان قوانین خودش را دارد "
        "و بخشی از لذت آن، کشف آرام همین قوانین است.",
        "پس این نکته را جایی یادداشت کن؛ شاید بعداً سر یک بحث طولانی درباره‌ی مسیرها و پوتین‌ها به کارت بیاید.",
    ]
    if depth >= 3:
        parts.append("دوستان کتاب‌خوان‌ها معمولاً از این نکته‌ها برای حدس‌زدن‌های جالب استفاده می‌کنند؛ تو چطور؟")
    parts.append("نظر شما چیه؟ کدام دانستنی کوچک این دنیا را از همه جذاب‌تر می‌بینید؟ 🕰")
    tags = [str(t) for t in topic.get("tags", [])] + ["#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="trivia",
        topic=topic,
        day=day,
        now=now,
        hook_title="💡 دانستنی لرد آو د میستریز",
        body=_finish_body(cfg, parts),
        tags=tags,
        source_url=_wiki_url(cfg, "Lord of the Mysteries Wiki"),
        source_title="دانستنی",
        credit="ویکی لرد آو د میستریز",
    )


def quiz_post(cfg: Config, topic: dict[str, Any], day: date, now: datetime) -> QueuePost | None:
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
    tags = ["#کوییز", "#لرد_آو_د_میستریز"]
    return _make_post(
        cfg=cfg,
        kind="quiz",
        topic=topic,
        day=day,
        now=now,
        hook_title="🧠 کوییز لرد آو د میستریز",
        body="",
        tags=tags,
        source_url="",
        source_title=question,
        credit="",
        poll=poll,
    )


# ---------------------------------------------------------------------------
# Extra story formats (local templates; optionally expanded by the LLM)
# ---------------------------------------------------------------------------
def _from_other(topic: dict[str, Any]) -> str:
    name = str(topic.get("name_fa") or topic.get("name_en") or "این شخصیت")
    role = str(topic.get("role_fa") or "")
    summary = str(topic.get("summary_fa") or "")
    return f"{name} — {role}: {summary}".strip()


def _extra_post(
    kind: str,
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    topic: dict[str, Any] | None = None,
) -> QueuePost | None:
    base_kind = BANK_KIND.get(kind, kind)
    if kind == "poll":
        return _poll_post(cfg, bank, day, now)
    if topic is None:
        topic = bank.pick(base_kind, state, day)
    if not topic:
        return None
    depth = _depth(cfg)
    if kind == "if_liked":
        others = bank.entries(base_kind)
        other = None
        for entry in others:
            if entry.get("id") != topic.get("id"):
                other = entry
                break
        name = str(topic.get("name_fa") or topic.get("name_en") or "این موضوع")
        other_name = str((other or {}).get("name_fa") or (other or {}).get("name_en") or "یک مسیر دیگر")
        parts = [
            f"اگر از «{name}» خوشت می‌آید، این پست شاید بهانه‌ی خوبی باشد برای یک قدم زدن در دنیای موازی‌اش. "
            "قرار نیست چیزی را به زور به هم وصل کنیم؛ فقط یک پیشنهاد برای وقت‌گذرانی در میان مه است.",
            str(topic.get("summary_fa") or topic.get("text_fa") or ""),
            f"🕰 پیشنهاد امروز: «{other_name}» را هم کنار بگذار و ببین چه حسی به تو می‌دهد.\n"
            f"🃏 نکته: وقتی دو مسیر یا دو چهره را کنار هم می‌گذاریم، تفاوت لحن و انتخاب‌هایشان بهتر دیده می‌شود.\n"
            "🔮 نگاه سریع: این مقایسه یک پیشنهاد سلیقه‌ای است، نه حکم رسمی داستان؛ پس راحت نظر خودت را بگو.",
            "شاید بعد از خواندن صفحه‌ی ویکی هر دو، متوجه شوی کدام‌یک بیشتر شبیه روحیه‌ی این روزهایت است؛ "
            "گاهی همین مقایسه‌ی ساده باعث می‌شود جزئیاتی را ببینی که قبلاً از کنارشان رد شده بودی.",
            "🕰 یادآوری کوتاه: لرد آو د میستریز پر از مسیرها و چهره‌های گوناگون است و هر کدام دریچه‌ای تازه "
            "به همان دنیای مه‌گرفته باز می‌کنند؛ پس عجله نکن و از گشت‌وگذار در آن‌ها لذت ببر.",
        ]
        if depth >= 3:
            parts.append("اگر دوست داشتی، اسم پیشنهاد بعدی‌ات را در کامنت‌ها بنویس تا هفته‌ی آینده سراغش برویم.")
        parts.append("نظر شما چیه؟ بین این دو، کدام‌یک را انتخاب می‌کنید؟ 🃏")
        tags = [str(t) for t in topic.get("tags", [])] + ["#اگر_این_را_دوست_داشتی", "#لرد_آو_د_میستریز"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title=f"اگر «{name}» را دوست داشتی...",
            body=_finish_body(cfg, parts), tags=tags,
            source_url=_wiki_url(cfg, str(topic.get("name_en") or name)),
            source_title=str(topic.get("name_en") or name),
            credit="ویکی لرد آو د میستریز",
        )

    if kind == "top5":
        entries = bank.entries(base_kind)
        chosen = entries[:5]
        if not chosen:
            return None
        lines = ["امروز یک فهرست پنج‌تایی سبک از دنیای لرد آو د میستریز داریم؛ "
                 "قرار است سریع و بی‌اسپویلر با چند چهره آشنا کنیم."]
        for index, entry in enumerate(chosen, 1):
            name = str(entry.get("name_fa") or entry.get("name_en") or "?")
            note = str(entry.get("role_fa") or "") or truncate(str(entry.get("summary_fa") or ""), 100)
            lines.append(f"{index}. {name} — {note}")
        lines.append(
            "🃏 نکته: این پنج‌تایی یک رتبه‌بندی رسمی از داستان نیست؛ فقط یک فهرست پیشنهادی برای شروع "
            "گفت‌وگوست. هر کدام از این چهره‌ها دنیای خودش را دارد و می‌تواند پایه‌ی یک بحث خوب باشد.\n"
            "🔮 نگاه سریع: اگر تازه وارد شده‌ای، از هر کدام که خوشت آمد سراغ صفحه‌اش برو و بعد برگرد بگو کدام‌یک برنده شد."
        )
        if depth >= 3:
            lines.append("فهرست‌های بعدی را می‌توانیم بر اساس رأی شما ببندیم؛ پس بی‌تعارف بگویید چه کسی جا مانده.")
        lines.append(
            "🕰 روایت: اگر بخواهیم منصفانه نگاه کنیم، هر کدام از این چهره‌ها جایگاه خودش را دارد و انتخاب "
            "یک نفر به‌عنوان محبوب‌ترین، بیشتر به سلیقه و حس‌وحال مخاطب مربوط است تا یک قانون قطعی. "
            "همین آزادی انتخاب هم بخشی از جذابیت گفت‌وگو درباره‌ی این جهان است."
        )
        lines.append("نظر شما چیه؟ کدام‌یک از این پنج‌تا باید بالاتر می‌بود؟ 🌙")
        tags = ["#پنج_تای_برتر", "#لرد_آو_د_میستریز", "#LordOfTheMysteries"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title="🎩 پنج چهره‌ی به‌یادماندنی لرد آو د میستریز",
            body=_finish_body(cfg, lines), tags=tags,
            source_url=_wiki_url(cfg, "Lord of the Mysteries Wiki"),
            source_title="Lord of the Mysteries Wiki",
            credit="ویکی لرد آو د میستریز",
        )

    if kind == "this_day":
        text = str(topic.get("text_fa") or topic.get("summary_fa") or "")
        parts = [
            "امروز را بهانه کنیم برای یک مرور کوتاه از دنیای لرد آو د میستریز؛ "
            "قرار نیست تاریخ قطعی چیزی را جعل کنیم، فقط سراغ نکته‌ای می‌رویم که ارزش یادآوری دارد.",
            text,
            "🕰 روایت: بعضی نکته‌ها مثل پژواک‌های کوچک در مه هستند؛ اول کم‌رنگ به نظر می‌رسند، اما وقتی "
            "کنار بقیه‌ی قوانین این جهان می‌گذاریمشان، تصویر کامل‌تری می‌سازند.",
            "🃏 نکته: اگر دوست داری این مرور را عمیق‌تر کنی، سراغ صفحه‌ی ویکی همین موضوع برو و ببین چه جزئیات "
            "دیگری توجهت را جلب می‌کند.",
            "🔮 نگاه سریع: این نوع پست‌ها برای دم‌کردن و گفت‌وگوی سبک عالی‌اند؛ نه برای لو دادن اتفاق‌های بزرگ.",
            "🕰 یک پیشنهاد کوچک: اگر این نکته برایت جالب بود، آن را با یک دوست که تازه وارد این دنیا شده "
            "در میان بگذار و ببین او اول از همه چه سؤالی می‌پرسد؛ گاهی پرسش‌های تازه بهترین بهانه برای "
            "دوباره نگاه‌کردن به داستان‌اند.",
        ]
        if depth >= 3:
            parts.append("تو امروز کدام نکته را تازه فهمیدی یا دوباره به یاد آوردی؟")
        parts.append("نظر شما چیه؟ این نکته را قبلاً می‌دانستید یا تازه بود؟ 🌙")
        tags = [str(t) for t in topic.get("tags", [])] + ["#این_روز_در_داستان", "#لرد_آو_د_میستریز"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title="🕰 این روز در داستان: یک مرور کوتاه",
            body=_finish_body(cfg, parts), tags=tags,
            source_url=_wiki_url(cfg, "Lord of the Mysteries Wiki"),
            source_title="Lord of the Mysteries Wiki",
            credit="ویکی لرد آو د میستریز",
        )

    if kind == "mini_theory":
        text = str(topic.get("text_fa") or topic.get("summary_fa") or "")
        parts = [
            "🔮 نظریه‌ی کوچک امروز؛ قبل از هر چیز یک تذکر: این یک حدس و گمان طرفدارانه است، نه واقعیت قطعی داستان. "
            "پس با لبخند بخوانش و اگر جایی با canon نمی‌خواند، به ما حق بده.",
            text,
            "🃏 نکته: خیلی وقت‌ها نظریه‌های جذاب از یک پرسش ساده درباره‌ی انگیزه‌ها یا جزئیات کوچک شروع می‌شوند. "
            "این‌جا هم قرار نیست چیزی را ثابت کنیم؛ فقط می‌خواهیم سرگرم شویم و به زوایای تازه نگاه کنیم.",
            "🕰 روایت: اگر قرار باشد این حدس را جدی‌تر بررسی کنیم، باید دنبال شواهد متنی در داستان بگردیم و "
            "تا وقتی چنین شاهدی نداریم، آن را فقط یک احتمال باقی بگذاریم.",
            "🔮 نگاه سریع: نظریه‌ی خوب، نظریه‌ای است که به تو اجازه می‌دهد خلاقانه فکر کنی، نه اینکه واقعیت را "
            "به زور به نظرت تحمیل کند.",
        ]
        if depth >= 3:
            parts.append("شما چه شاهدی در ذهن دارید که می‌تواند این حدس را تقویت یا رد کند؟")
        parts.append("نظر شما چیه؟ این نظریه چقدر به دل‌تان نشست؟ 🃏")
        tags = ["#نظریه", "#لرد_آو_د_میستریز", "#LordOfTheMysteries"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title="🔮 نظریه‌ی کوچک روز: یک حدس طرفدارانه",
            body=_finish_body(cfg, parts), tags=tags,
            source_url=_wiki_url(cfg, "Lord of the Mysteries Wiki"),
            source_title="Lord of the Mysteries Wiki",
            credit="ویکی لرد آو د میستریز",
        )

    if kind == "versus":
        entries = bank.entries(base_kind)
        other = next((e for e in entries if e.get("id") != topic.get("id")), None)
        if not other:
            return None
        a_name = str(topic.get("name_fa") or topic.get("name_en") or "اولی")
        b_name = str(other.get("name_fa") or other.get("name_en") or "دومی")
        parts = [
            f"⚔️ روبه‌روی امروز: «{a_name}» در برابر «{b_name}». قرار است هر دو را کوتاه معرفی کنیم و بعد "
            "تصمیم را به سلیقه‌ی خودتان بسپاریم؛ چون این مقایسه یک سرگرمی است، نه داوری رسمی.",
            f"🃏 اولی — {a_name}:\n{str(topic.get('summary_fa') or topic.get('role_fa') or '')}",
            f"🕰 دومی — {b_name}:\n{str(other.get('summary_fa') or other.get('role_fa') or '')}",
            "🔮 نگاه سریع: مقایسه‌ی خوب یعنی این‌که به هر دو منصفانه نگاه کنیم و فقط به برچسب‌های سطحی بسنده نکنیم. "
            "این دو ممکن است از یک جهان باشند اما کاملاً متفاوت فکر کنند و تصمیم بگیرند.",
            "شاید جذاب‌ترین بخش ماجرا همین باشد که ببینیم سلیقه‌ی مخاطب‌ها چطور بین این دو تقسیم می‌شود.",
        ]
        if depth >= 3:
            parts.append("اگر دوست داشتید، در پست بعدی سراغ مقایسه‌ی دو مسیر یا دو چهره‌ی دیگر برویم.")
        parts.append(f"نظر شما چیه؟ «{a_name}» یا «{b_name}»؟ چرا؟ 🌙")
        tags = ["#روبه_رو", "#لرد_آو_د_میستریز", "#LordOfTheMysteries"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title=f"⚔️ {a_name} در برابر {b_name}",
            body=_finish_body(cfg, parts), tags=tags,
            source_url=_wiki_url(cfg, str(topic.get("name_en") or a_name)),
            source_title=str(topic.get("name_en") or a_name),
            credit="ویکی لرد آو د میستریز",
        )

    if kind == "sequence_ladder":
        name_fa = str(topic.get("name_fa") or topic.get("name_en") or "مسیر")
        summary = str(topic.get("summary_fa") or "")
        seq9 = str(topic.get("seq9_fa") or topic.get("seq9_en") or "—")
        parts = [
            f"🪜 نردبان سکانس امروز را با «{name_fa}» شروع می‌کنیم. اگر تازه وارد این جهان شده‌ای، "
            "یک تصویر ساده کمکت می‌کند: مسیرها مثل نردبانی از سکانس‌های مختلف‌اند و هر پله، نام و حال‌وهوای خودش را دارد.",
            summary,
            f"🕰 پله‌ی آغازین این مسیر در سکانس ۹ «{seq9}» است.\n"
            "🃏 نکته: در این جهان، بالا رفتن از نردبان فقط خوردن پوتین نیست؛ روش بازیگری و تسلط بر نقش هر سکانس "
            "هم بخش مهمی از ماجراست و همین است که مسیرها را از فهرست ساده‌ی قدرت‌ها جدا می‌کند.\n"
            "🔮 نگاه سریع: برای اینکه داستان را بهتر بفهمی، لازم نیست همه‌ی نام‌ها را حفظ کنی؛ فقط بدان هر پله "
            "می‌تواند رفتار و نگاه صاحب مسیر را تغییر بدهد.",
            "این نردبان در ادامه‌ی مسیر پر از نام‌ها و رازهای بیشتری است؛ اما ما فعلاً روی همان اولین پله "
            "توقف می‌کنیم تا کسی بی‌اسپویلر همراه‌مان بماند.",
        ]
        if depth >= 3:
            parts.append("اگر خواستی، دفعه‌ی بعد یک مسیر دیگر را با هم روی همین نردبان بگذاریم و مقایسه کنیم.")
        parts.append("نظر شما چیه؟ کدام نام سکانس برایتان جذاب‌ترین اسم بود؟ 🕰")
        tags = [str(t) for t in topic.get("tags", [])] + ["#نردبان_سکانس", "#لرد_آو_د_میستریز"]
        return _make_post(
            cfg=cfg, kind=kind, topic=topic, day=day, now=now,
            hook_title=f"🪜 نردبان سکانس: مسیر {name_fa}",
            body=_finish_body(cfg, parts), tags=tags,
            source_url=_wiki_url(cfg, str(topic.get("name_en") or name_fa)),
            source_title=str(topic.get("name_en") or name_fa),
            credit="ویکی لرد آو د میستریز",
        )

    return None


def _poll_post(cfg: Config, bank, day: date, now: datetime) -> QueuePost | None:
    pathways = bank.entries("lore_pathway")
    if len(pathways) < 2:
        return None
    seed = int(short_hash(day.isoformat(), "poll", length=8), 16)
    selected = []
    for offset in range(min(4, len(pathways))):
        selected.append(pathways[(seed + offset * 3) % len(pathways)])
    options = [str(p.get("name_fa") or p.get("name_en") or "?")[:100] for p in selected]
    # De-duplicate options defensively.
    unique: list[str] = []
    for option in options:
        if option not in unique:
            unique.append(option)
    if len(unique) < 2:
        return None
    topic = selected[0]
    poll = {
        "type": "regular",
        "question": "این هفته کدام مسیر را برای یک شروع تازه انتخاب می‌کنید؟",
        "options": unique[:10],
    }
    body = _finish_body(cfg, [
        "🗳 نظرسنجی هفته: وقتشه کمی هم شما تصمیم بگیرید! بین مسیرهای بالا کدام‌یک بیشتر دلتان را می‌برد؟ "
        "رأی بدهید و بعد در کامنت‌ها دلیلتان را برایمان بنویسید.",
        "🃏 یادتان باشد هر مسیر حال‌وهوای خودش را دارد؛ یکی مرموزتر است، یکی پرانرژی‌تر و یکی شاید عجیب‌تر. "
        "نتیجه‌ی نظرسنجی فقط یک بازی دوستانه است و قرار نیست چیزی را از داستان ثابت کند.",
        "نظر شما چیه؟ منتظر رأی و استدلال‌هایتان هستیم. 🌙",
    ])
    tags = ["#نظرسنجی_هفته", "#لرد_آو_د_میستریز", "#LordOfTheMysteries"]
    return _make_post(
        cfg=cfg, kind="poll", topic=topic, day=day, now=now,
        hook_title="🗳 نظرسنجی هفته: کدام مسیر؟",
        body=body, tags=tags, source_url="",
        source_title="نظرسنجی هفته", credit="", poll=poll,
        spoiler="none",
    )


BUILDERS = {
    "lore_pathway": pathway_post,
    "lore_character": character_post,
    "trivia": trivia_post,
    "quiz": quiz_post,
}


def build_local_posts(
    cfg: Config,
    bank,
    state,
    day: date,
    now: datetime,
    mix: dict[str, int],
) -> list[QueuePost]:
    posts: list[QueuePost] = []
    for kind in list(BUILDERS.keys()) + list(EXTRA_KINDS):
        count = max(0, int(mix.get(kind, 0)))
        for _ in range(count):
            if kind in BUILDERS:
                topic = bank.pick(kind, state, day)
                if not topic:
                    break
                post = BUILDERS[kind](cfg, topic, day, now)
            else:
                post = _extra_post(kind, cfg, bank, state, day, now)
            if post:
                posts.append(post)
    # Weekly native poll on the configured weekday (default Friday), even if its
    # mix count is zero. It replaces nothing; trim_posts handles the final cap.
    weekday = cfg.get_int("content.weekly_poll_weekday", 4)
    if day.weekday() == weekday and int(mix.get("poll", 0)) == 0:
        poll = _poll_post(cfg, bank, day, now)
        if poll:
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
) -> list[QueuePost]:
    """Fill leftover queue slots with local lore posts.

    External feeds and free LLM tiers are unreliable: on a quiet day they can
    return nothing. This keeps the channel full by rotating through the local
    lore bank without repeating a topic already queued today.
    """
    if wanted <= 0:
        return []
    seen = {post.source_id for post in existing}
    posts: list[QueuePost] = []
    order = list(BUILDERS.keys()) + [k for k in EXTRA_KINDS if k != "poll"]
    while len(posts) < wanted:
        progressed = False
        for kind in order:
            if len(posts) >= wanted:
                break
            if kind in BUILDERS:
                topic = bank.pick(kind, state, day)
                if not topic:
                    continue
                post = BUILDERS[kind](cfg, topic, day, now)
            else:
                post = _extra_post(kind, cfg, bank, state, day, now)
            if not post or post.source_id in seen:
                continue
            seen.add(post.source_id)
            posts.append(post)
            progressed = True
        if not progressed:
            break
    return posts
