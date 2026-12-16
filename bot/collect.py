"""Daily collection: plan, fetch sources, rank, generate Persian posts, fill queue.json."""

from __future__ import annotations

import json
import logging
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import date, datetime
from html import escape as html_escape
from typing import Any

from bot.config import Config
from bot.content.angles import AngleBank, save_proposed_angles
from bot.content.diversity import (
    DiversityTracker,
    apply_editor_decision,
    apply_quality_filter,
    compute_variety,
    count_adjacent_conflicts,
    entity_for_item,
    find_banned_phrases,
    known_entities_from_lore,
    load_banned_phrases,
    refresh_style_fields,
    reorder_posts,
    score_quality,
    similarity_corpus,
)
from bot.content.editorial import build_editorial_plan
from bot.content.local import EXTRA_KINDS, _extra_post, build_local_fill, build_local_posts
from bot.content.lore_bank import LoreBank
from bot.content.planner import (
    KIND_ORDER,
    LLM_KINDS,
    bucket_items,
    group_by_kind,
    interleave,
    normalize_kind,
    scale_mix,
    trim_posts,
)
from bot.content.similarity import filter_similar_posts
from bot.images import assign_images, fetch_wiki_page
from bot.llm.base import GeneratedPost
from bot.llm.chain import LLMChain
from bot.models import KIND_LABELS_FA, QueuePost, RawItem, SourceResult
from bot.scheduler import next_active_start, plan_slots, within_active_hours
from bot.scoring import Scorer, dedupe_items, filter_candidates
from bot.sources import build_sources
from bot.sources.trends import collect_trends
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.formatting import render_post
from bot.telegram.notify import notify_admin
from bot.trending import choose_breaking_item, detect_trending
from bot.utils import parse_iso, short_hash, strip_html, to_iso, truncate, utcnow

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fetching
# ---------------------------------------------------------------------------
def fetch_all(sources, state: StateStore) -> list[SourceResult]:
    if not sources:
        return []
    results: list[SourceResult] = []
    workers = min(6, len(sources))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source") as pool:
        futures = {pool.submit(source.safe_fetch, state): source for source in sources}
        for future in as_completed(futures):
            source = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = SourceResult(source.name, error=str(exc))
            results.append(result)
            if result.ok:
                log.info("[%s] %d items in %.1fs", result.source, len(result.items), result.elapsed_seconds)
            else:
                log.warning("[%s] failed in %.1fs: %s", result.source, result.elapsed_seconds, result.error)
    return results


# ---------------------------------------------------------------------------
# LLM posts
# ---------------------------------------------------------------------------
def _mini_discussion_poll(post: QueuePost) -> dict[str, Any]:
    """Native poll for mini-discussion: let the audience pick a side."""
    question = truncate(
        str(post.angle_text or "کدوم طرف این بحث را بیشتر قبول داری؟").strip(), 240,
    )
    return {
        "type": "regular",
        "question": question,
        "options": [
            "طرف اول: نظریه/برداشت اول درسته",
            "طرف دوم: هنوز زوده یا نظر دیگری دارم",
            "هنوز مطمئن نیستم",
        ][:10],
    }


def post_from_item(
    cfg: Config,
    chain: LLMChain,
    item: RawItem,
    day: date,
    now: datetime,
    *,
    notes: list[str] | None = None,
    plan_hint: str = "",
    breaking: bool = False,
    meta: dict[str, str] | None = None,
    entity: str = "",
) -> QueuePost | None:
    meta = meta or {}
    length_class = str(meta.get("length_class") or "medium")
    angle_text = str(meta.get("angle_text") or "")
    angle_id = str(meta.get("angle_id") or "")
    template = str(meta.get("template") or "")
    main_entity = str(entity or meta.get("entity") or "").strip()
    generated = chain.generate_post(
        item,
        notes=notes,
        plan_hint=plan_hint,
        breaking=breaking,
        angle_text=angle_text,
        template=template,
        length_class=length_class,
        entity=main_entity,
    )
    if not generated:
        return None
    kind = normalize_kind(item.kind)
    image = (
        item.image_url
        if cfg.get_bool("content.allow_photos", True)
        and generated.spoiler_level == "none"
        and item.spoiler_hint == "none"
        and not item.extra.get("nsfw")
        else None
    )
    credit = item.display_source()
    if kind == "meme_art" and item.author:
        credit = f"{credit} • {item.author}"
    if kind == "fan_art_spotlight":
        author = (item.author or "").strip()
        credit = (
            f"هنرمند: {author} • {credit}" if author else f"هنرمند ناشناس • {credit}"
        )
    poll = None
    if kind == "mini_discussion":
        poll = _mini_discussion_poll(
            QueuePost(
                id="tmp", day=day.isoformat(), kind=kind, source=item.source,
                source_id=item.source_id, source_url=item.url, source_title=item.title,
                credit=credit, hook_title=generated.hook_title, body=generated.body,
                spoiler_level=generated.spoiler_level, hashtags=generated.hashtags,
                scheduled_at="", created_at=to_iso(now), angle_text=angle_text,
            )
        )
    post = QueuePost(
        id=f"{day.isoformat()}-{kind}-{short_hash(item.source, item.source_id, length=8)}",
        day=day.isoformat(),
        kind=kind,
        source=item.source,
        source_id=item.source_id,
        source_url=item.url,
        source_title=item.title,
        credit=credit,
        hook_title=generated.hook_title,
        body=generated.body,
        spoiler_level=generated.spoiler_level,
        hashtags=generated.hashtags,
        scheduled_at="",
        created_at=to_iso(now),
        image_url=image,
        image_source="source" if image else "",
        poll=poll,
        llm_provider=f"{generated.provider}:{generated.model}",
        source_score=item.final_score,
        breaking=breaking,
        format_label=KIND_LABELS_FA.get(kind, kind),
        angle_id=angle_id,
        angle_text=angle_text,
        entity=main_entity,
        template=template,
        length_class=length_class,
    )
    refresh_style_fields(post)
    return post


def generate_llm_posts(
    cfg: Config,
    chain: LLMChain,
    ranked: list[RawItem],
    mix: dict[str, int],
    day: date,
    now: datetime,
    budget: int,
    *,
    notes: list[str] | None = None,
    plan_hint: str = "",
    avoid: list[str] | None = None,
    tracker: DiversityTracker | None = None,
    known_entities: list[str] | None = None,
    corpus: list[dict[str, str]] | None = None,
    rng: random.Random | None = None,
) -> tuple[list[QueuePost], list[tuple[QueuePost, RawItem]]]:
    if budget <= 0 or not chain.available:
        return [], []

    avoid_terms = [str(a).strip().lower() for a in (avoid or []) if str(a).strip()]
    if avoid_terms:
        filtered = [
            item for item in ranked
            if not any(term in f"{item.title} {item.summary}".lower() for term in avoid_terms)
        ]
        ranked = filtered if filtered else ranked

    buckets = bucket_items(ranked)
    known_entities = known_entities or []
    per_source_cap = max(2, min(6, budget))
    posts: list[QueuePost] = []
    pairs: list[tuple[QueuePost, RawItem]] = []
    used: set[int] = set()
    per_source: dict[str, int] = {}
    working_corpus = list(corpus or [])

    def candidates_for(kind: str) -> list[RawItem]:
        if kind == "mini_discussion":
            # Hot Reddit threads/theories: self discussions, prefer high engagement.
            pool = list(buckets.get("discussion", []))
            pool.extend(i for i in buckets.get("news", []) if i.source == "reddit")
            return sorted(pool, key=lambda i: (i.comments, i.final_score), reverse=True)
        if kind == "fan_art_spotlight":
            pool = [i for i in buckets.get("meme_art", []) if i.image_url]
            # Prefer credited art with an image; fall back to any image item.
            credited = [i for i in pool if i.author]
            return credited or pool
        return list(buckets.get(kind, []))

    def try_item(item: RawItem, kind: str) -> bool:
        if id(item) in used:
            return False
        if per_source.get(item.source, 0) >= per_source_cap:
            return False
        if kind == "fan_art_spotlight" and not item.image_url:
            return False
        entity = entity_for_item(item, known_entities)
        if kind == "fan_art_spotlight" and item.author:
            entity = entity or item.author
        if tracker is not None:
            if not tracker.can_add_kind(kind):
                return False
            if entity and tracker.entity_blocked(entity):
                log.info("[diversity] skip %s (%s): entity cooldown %s", item.source_id, kind, entity)
                return False
            meta = tracker.plan_meta(kind, entity)
        else:
            meta = {
                "angle_id": "", "angle_text": "",
                "length_class": "short" if kind in ("mini_discussion", "fan_art_spotlight") else "medium",
                "template": "", "entity": entity,
            }
        used.add(id(item))
        gen_item = item if normalize_kind(item.kind) == kind else replace(item, kind_hint=kind)
        post = post_from_item(
            cfg, chain, gen_item, day, now, notes=notes, plan_hint=plan_hint,
            breaking=bool(item.extra.get("breaking")),
            meta=meta, entity=entity,
        )
        if not post:
            return False
        if kind == "fan_art_spotlight" and not post.has_image:
            log.info("[diversity] skip fan art %s: no image", post.id)
            return False
        if tracker is not None:
            ok, reason = tracker.can_add(post)
            if not ok:
                log.info("[diversity] drop generated %s: %s", post.id, reason)
                return False
            quality_ok, score = tracker.quality_ok(post)
            if not quality_ok:
                log.info("[quality] drop generated %s: %.1f", post.id, score)
                return False
            similar, score, other_id = tracker.similar_to(post, working_corpus)
            if similar:
                post.last_error = f"similar {score:.2f} to {other_id or 'history'}"
                log.info("[similarity] drop generated %s: %s", post.id, post.last_error)
                return False
            tracker.register(post)
        working_corpus.append({
            "id": post.id,
            "text": f"{post.hook_title}\n{post.body}\n{post.angle_text or ''}".strip(),
        })
        posts.append(post)
        pairs.append((post, item))
        per_source[item.source] = per_source.get(item.source, 0) + 1
        return True

    ordered_kinds = [kind for kind in LLM_KINDS if int(mix.get(kind, 0)) > 0]
    ordered_kinds += [kind for kind in mix if kind in LLM_KINDS and kind not in ordered_kinds]
    for kind in ordered_kinds:
        quota = int(mix.get(kind, 0))
        got = 0
        if tracker is not None and not tracker.can_add_kind(kind):
            log.info("[diversity] skip kind %s: cap reached", kind)
            continue
        for item in candidates_for(kind):
            if got >= quota or len(posts) >= budget or not chain.available:
                break
            if tracker is not None and not tracker.can_add_kind(kind):
                break
            if try_item(item, kind):
                got += 1

    # Constrained backfill: only kinds that were requested in the mix and still
    # pass caps/cooldowns. We never invent arbitrary filler to hit a number.
    if len(posts) < budget and chain.available:
        for kind in ordered_kinds:
            if len(posts) >= budget or not chain.available:
                break
            if tracker is not None and not tracker.can_add_kind(kind):
                continue
            remaining = int(mix.get(kind, 0)) - sum(1 for p in posts if p.kind == kind)
            if remaining <= 0:
                continue
            got = 0
            for item in candidates_for(kind):
                if got >= remaining or len(posts) >= budget or not chain.available:
                    break
                if id(item) in used:
                    continue
                if tracker is not None and not tracker.can_add_kind(kind):
                    break
                if try_item(item, kind):
                    got += 1

    return posts, pairs


# ---------------------------------------------------------------------------
# QC / local expansion helpers
# ---------------------------------------------------------------------------
def apply_qc(cfg: Config, chain: LLMChain, posts: list[QueuePost]) -> list[QueuePost]:
    kept: list[QueuePost] = []
    for post in posts:
        if not post.llm_provider:
            kept.append(post)
            continue
        result = chain.qc_post(post)
        if not result.get("approved", True):
            log.warning(
                "QC rejected %s (score=%s, issues=%s)",
                post.id, result.get("score"), result.get("issues"),
            )
            continue
        rewritten = result.get("rewritten")
        if isinstance(rewritten, GeneratedPost):
            post.hook_title = rewritten.hook_title
            post.body = rewritten.body
            post.spoiler_level = rewritten.spoiler_level
            post.hashtags = rewritten.hashtags
            post.llm_provider = f"{rewritten.provider}:{rewritten.model}"
            refresh_style_fields(post)
        kept.append(post)
    return kept


def _lore_context(lore: LoreBank, post: QueuePost) -> str:
    topic_id = post.source_id.rsplit(":", 1)[-1] if post.source_id else ""
    for key in ("pathways", "characters", "trivia", "quizzes"):
        for entry in lore.entries({
            "pathways": "lore_pathway",
            "characters": "lore_character",
            "trivia": "trivia",
            "quizzes": "quiz",
        }.get(key, "")):
            if str(entry.get("id") or "") == topic_id:
                return json.dumps(entry, ensure_ascii=False)
    # Extra formats (top5/versus/etc.) may not map 1:1 to a single bank id.
    related = []
    for kind in ("lore_pathway", "lore_character", "trivia"):
        related.extend(lore.entries(kind)[:4])
    return json.dumps({"topic_id": topic_id, "source_title": post.source_title,
                       "sample_bank_entries": related}, ensure_ascii=False)[:2500]


def expand_local_posts(
    cfg: Config,
    chain: LLMChain,
    lore: LoreBank,
    state: StateStore,
    posts: list[QueuePost],
    *,
    notes: list[str] | None = None,
) -> list[QueuePost]:
    """Ask the LLM to expand local drafts using live wiki text + lore data."""
    if not cfg.get_bool("content.local_expand_with_llm", True):
        return posts
    limit = max(0, cfg.get_int("content.local_expand_limit", 6))
    if limit <= 0:
        return posts
    expanded = 0
    generic_titles = {
        "دانستنی", "نظرسنجی هفته", "Lord of the Mysteries Wiki", "",
        "این نکته", "این سؤال", "این موضوع",
    }
    for post in posts:
        if expanded >= limit:
            break
        if post.kind in ("quiz", "poll") or post.poll:
            continue
        if not chain.available_for("writing"):
            break
        wiki_text = ""
        if post.source_title and post.source_title not in generic_titles:
            try:
                wiki_text, _ = fetch_wiki_page(cfg, state, post.source_title)
            except Exception as exc:
                log.debug("[collect] wiki fetch failed for %s: %s", post.source_title, exc)
        generated = chain.expand_local_post(
            post, _lore_context(lore, post), wiki_text[:3500], notes=notes,
        )
        if not generated:
            continue
        post.hook_title = generated.hook_title
        post.body = generated.body
        post.spoiler_level = generated.spoiler_level
        post.hashtags = generated.hashtags
        post.llm_provider = f"{generated.provider}:{generated.model}"
        refresh_style_fields(post)
        expanded += 1
        log.info("[collect] expanded local draft %s with LLM", post.id)
    if expanded:
        log.info("[collect] LLM expanded %d local lore posts", expanded)
    return posts


# ---------------------------------------------------------------------------
# Spoiler / preview helpers
# ---------------------------------------------------------------------------
def apply_spoiler_cap(cfg: Config, posts: list[QueuePost]) -> list[QueuePost]:
    cap = max(0, cfg.get_int("content.max_novel_spoilers_per_day", 5))
    novel = [p for p in posts if p.spoiler_level == "novel"]
    if len(novel) <= cap:
        return posts
    novel.sort(key=lambda p: p.source_score, reverse=True)
    keep_ids = {id(p) for p in novel[:cap]}
    dropped = [p for p in novel if id(p) not in keep_ids]
    for post in dropped:
        log.info("Spoiler cap: dropping %s (%s)", post.id, post.kind)
    dropped_ids = {id(p) for p in dropped}
    return [p for p in posts if id(p) not in dropped_ids]


def write_preview(cfg: Config, posts: list[QueuePost], day: date) -> str:
    rows = []
    for post in posts:
        scheduled = parse_iso(post.scheduled_at)
        local = scheduled.astimezone(cfg.tz) if scheduled else None
        meta = (
            f"{local.strftime('%Y-%m-%d %H:%M') if local else '?'} | "
            f"{post.kind} ({KIND_LABELS_FA.get(post.kind, post.format_label or post.kind)}) | "
            f"entity={post.entity or '—'} | angle={post.angle_text or '—'} | "
            f"template={post.template or '—'} | length={post.length_class or '—'} | "
            f"quality={post.quality_score:.1f} | spoiler={post.spoiler_level} | {post.source} | "
            f"image={post.image_source or 'none'} | status={post.status}"
        )
        poll_html = ""
        if post.poll:
            poll_html = (
                "<p><strong>POLL:</strong> "
                + html_escape(str(post.poll.get("question")))
                + "<br>"
                + "<br>".join(
                    f"{index + 1}. {html_escape(str(option))}"
                    for index, option in enumerate(post.poll.get("options", []))
                )
                + (
                    f"<br><em>Answer: {int(post.poll.get('correct_option_id', 0)) + 1}</em>"
                    if str(post.poll.get("type") or "quiz") == "quiz" else ""
                )
                + "</p>"
            )
        rows.append(
            f'<section><div class="meta">{html_escape(meta)}</div>'
            f'<pre>{html_escape(render_post(post, cfg))}</pre>{poll_html}</section>'
        )
    document = (
        "<!doctype html><html lang=\"fa\" dir=\"rtl\"><meta charset=\"utf-8\">"
        f"<title>LotM preview {day.isoformat()}</title>"
        "<style>body{font-family:sans-serif;max-width:820px;margin:2rem auto;line-height:1.7;background:#111;color:#eee}"
        "section{border-bottom:1px solid #333;padding:1rem 0}pre{white-space:pre-wrap;direction:rtl;"
        "font-family:inherit;background:#1b1b1b;padding:1rem;border-radius:8px}.meta{color:#8ab4f8;font-size:.85rem}</style>"
        + "".join(rows)
        + "</html>"
    )
    path = cfg.root / "data" / f"preview_{day.isoformat()}.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return str(path)


def print_previews(cfg: Config, posts: list[QueuePost]) -> None:
    for index, post in enumerate(posts, 1):
        scheduled = parse_iso(post.scheduled_at)
        local = scheduled.astimezone(cfg.tz).strftime("%Y-%m-%d %H:%M") if scheduled else "?"
        print("=" * 80)
        print(
            f"[{index}/{len(posts)}] {local} | {post.kind} "
            f"({KIND_LABELS_FA.get(post.kind, post.format_label or post.kind)}) | "
            f"spoiler={post.spoiler_level} | {post.source} | "
            f"image={post.image_source or 'none'} | status={post.status}"
        )
        print(
            f"ENTITY: {post.entity or '—'} | ANGLE: {post.angle_text or '—'} | "
            f"TEMPLATE: {post.template or '—'} | LENGTH: {post.length_class or '—'} | "
            f"QUALITY: {post.quality_score:.1f}"
        )
        print(f"SOURCE: {post.source_title}")
        if post.poll:
            print(f"POLL: {post.poll.get('question')}")
            for option_index, option in enumerate(post.poll.get("options", [])):
                marker = "*" if option_index == post.poll.get("correct_option_id") else " "
                print(f"  {marker} {option_index + 1}. {option}")
        else:
            print(strip_html(render_post(post, cfg)))
    print("=" * 80)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def run_collect(cfg: Config, dry_run: bool = False, limit: int | None = None, force: bool = False) -> int:
    now = utcnow()
    now_local = now.astimezone(cfg.tz)
    day = now_local.date()
    target = max(1, min(50, int(limit or cfg.get_int("schedule.posts_per_day", 6))))

    state = StateStore.load(cfg.path("state"))
    queue = QueueStore.load(cfg.path("queue"))

    existing_today = [p for p in queue.posts if p.day == day.isoformat()]
    if existing_today and not force:
        pending_today = sum(1 for p in existing_today if p.status in ("pending", "needs_image"))
        log.info(
            "Queue already prepared for %s (%d posts, %d pending); use --force to rebuild.",
            day.isoformat(), len(existing_today), pending_today,
        )
        return 0

    telegram_client: TelegramClient | None = None
    if not dry_run and cfg.get_bool("telegram.validate_on_collect", True):
        try:
            telegram_client = TelegramClient(cfg, dry_run=False)
            info = telegram_client.validate_channel()
            if isinstance(info, dict) and info.get("channel_username"):
                state.data["channel_username"] = info.get("channel_username")
        except Exception as exc:
            log.error("Telegram validation failed: %s", exc)
            notify_admin(cfg, f"❌ اعتبارسنجی تلگرام شکست خورد:\n{exc}")

    signals = collect_trends(cfg, state)

    # Fetch and rank sources first so today's detected trends can feed the
    # editorial plan (alongside notes, recent topics, yesterday's report and
    # reaction/poll feedback).
    sources = build_sources(cfg)
    if not sources:
        log.warning("No sources are enabled in config.yaml")

    results = fetch_all(sources, state)
    # Persist source health for the daily admin report (even on dry-run only in memory).
    state.set_sources([
        {
            "name": r.source,
            "ok": r.ok,
            "items": len(r.items),
            "error": (r.error or "")[:300],
            "elapsed": round(r.elapsed_seconds, 2),
            "at": to_iso(now),
        }
        for r in results
    ])
    items: list[RawItem] = []
    for result in results:
        items.extend(result.items)
    items.extend(signals.items)

    fresh = [item for item in items if not state.is_seen(item.source, item.source_id, item.url)]
    log.info("Collected %d items, %d unseen", len(items), len(fresh))

    scorer = Scorer(cfg, signals.terms)
    ranked = dedupe_items(scorer.rank(fresh, now))
    ranked = filter_candidates(cfg, ranked, now)
    log.info("Ranked %d unique candidates", len(ranked))

    trending = detect_trending(cfg, fresh, signals.terms, now)
    if trending:
        state.data["trending_today"] = trending
        log.info(
            "[trending] %s",
            ", ".join(f"{t['topic']}={t['score']}" for t in trending[:4]),
        )
    breaking_trend, breaking_item = choose_breaking_item(cfg, trending, ranked, now)

    chain = LLMChain(cfg, state)
    base_mix = scale_mix(cfg.get("content.mix", {}), target)
    trend_topics = [str(t.get("topic")) for t in trending if t.get("topic")] or list(signals.terms)
    plan = build_editorial_plan(
        cfg, state, queue, day, target, base_mix, chain, trend_topics, ranked,
    )
    plan_mix = plan.get("mix") if isinstance(plan.get("mix"), dict) else base_mix
    mix = scale_mix(plan_mix or base_mix, target)
    notes = state.recent_notes(10)
    plan_hint = str(plan.get("theme") or "")
    avoid = plan.get("avoid") if isinstance(plan.get("avoid"), list) else []

    lore = LoreBank.load(cfg.path("lore"))
    angles = AngleBank.load(cfg.path("angles"))
    known_entities = known_entities_from_lore(lore)
    banned_phrases = load_banned_phrases(cfg)
    rng = random.Random(short_hash(day.isoformat(), "collect", length=20))
    tracker = DiversityTracker(
        cfg, state, queue, day, target=target, angles=angles, rng=rng,
    )
    # Similarity corpus before today's writes: last 30 published + all queued
    # posts (excluding the pending posts being rebuilt today).
    base_corpus = similarity_corpus(
        cfg, state, queue,
        exclude_ids=set(tracker.ignore_ids),
        published_limit=30,
    )

    local_posts = build_local_posts(
        cfg, lore, state, day, now, mix,
        tracker=tracker, angles=angles, rng=rng,
    )
    log.info("Built %d local lore/quiz posts", len(local_posts))
    if local_posts:
        local_posts = expand_local_posts(cfg, chain, lore, state, local_posts, notes=notes)

    old_pending = [p for p in queue.active() if p.day != day.isoformat()]
    carry = old_pending[:3]
    for overflow in old_pending[3:]:
        queue.mark_skipped(overflow.id, "carry-over limit")
        state.bump("skipped")
    # Validate carried-over posts against the new quality/variety rules too.
    valid_carry: list[QueuePost] = []
    for post in carry:
        tracker.ensure_metadata([post])
        refresh_style_fields(post)
        banned = find_banned_phrases(f"{post.hook_title}\n{post.body}", banned_phrases)
        post.quality_score = score_quality(cfg, post)
        if banned:
            post.last_error = "banned: " + ",".join(banned[:2])
            log.info("[carry] drop %s (%s)", post.id, post.last_error)
            continue
        if post.quality_score < tracker.min_quality_score():
            post.last_error = f"quality {post.quality_score:.1f}"
            log.info("[carry] drop %s (%s)", post.id, post.last_error)
            continue
        ok, reason = tracker.can_add(post)
        if not ok:
            post.last_error = reason
            log.info("[carry] drop %s (%s)", post.id, reason)
            continue
        tracker.register(post)
        valid_carry.append(post)
    if valid_carry:
        log.info("Carrying over %d unpublished posts", len(valid_carry))

    budget = max(0, target - len(local_posts) - len(valid_carry))
    llm_posts: list[QueuePost] = []
    pairs: list[tuple[QueuePost, RawItem]] = []
    if budget > 0:
        llm_corpus = list(base_corpus)
        for built in local_posts + valid_carry:
            llm_corpus.append({
                "id": built.id,
                "text": f"{built.hook_title}\n{built.body}\n{built.angle_text or ''}".strip(),
            })
        llm_posts, pairs = generate_llm_posts(
            cfg, chain, ranked, mix, day, now, budget,
            notes=notes, plan_hint=plan_hint, avoid=avoid,
            tracker=tracker, known_entities=known_entities,
            corpus=llm_corpus, rng=rng,
        )
        log.info(
            "Generated %d LLM posts (quota: %s)",
            len(llm_posts), os_safe_json(chain.snapshot()) if chain else "none",
        )
    else:
        log.info("LLM budget is zero; using local posts only")

    # Breaking/hot topic post: promoted with priority, still only published
    # inside active hours. Respect the daily cap.
    breaking_post: QueuePost | None = None
    max_breaking = max(0, cfg.get_int("trending.max_breaking_per_day", 2))
    if (
        breaking_item is not None and breaking_trend is not None
        and cfg.get_bool("trending.breaking_enabled", True)
        and max_breaking > 0 and chain.available
    ):
        existing_breaking = next(
            (p for p in llm_posts + local_posts + valid_carry if p.source_id == breaking_item.source_id),
            None,
        )
        if existing_breaking is not None:
            existing_breaking.breaking = True
            breaking_post = existing_breaking
            log.info(
                "[trending] promoted existing post %s to breaking (topic=%r score=%s)",
                existing_breaking.id, breaking_trend.get("topic"), breaking_trend.get("score"),
            )
        else:
            breaking_item.extra["breaking"] = True
            breaking_item.extra["trend_score"] = breaking_trend.get("score")
            breaking_entity = entity_for_item(breaking_item, known_entities)
            breaking_meta = tracker.plan_meta("news", breaking_entity)
            breaking_post = post_from_item(
                cfg, chain, replace(breaking_item, kind_hint="news"), day, now,
                notes=notes, plan_hint=plan_hint, breaking=True,
                meta=breaking_meta, entity=breaking_entity,
            )
            if breaking_post:
                breaking_post.breaking = True
                ok, reason = tracker.can_add(breaking_post)
                qok, qscore = tracker.quality_ok(breaking_post)
                if ok and qok:
                    tracker.register(breaking_post)
                    pairs.append((breaking_post, breaking_item))
                    log.info(
                        "[trending] breaking post queued: %s (topic=%r score=%s)",
                        breaking_post.id, breaking_trend.get("topic"), breaking_trend.get("score"),
                    )
                else:
                    log.info("[trending] breaking post rejected (%s/%s)", reason, qscore)
                    breaking_post = None

    # QC pass on LLM-authored posts (generated + expanded local drafts).
    local_posts = apply_qc(cfg, chain, local_posts)
    llm_posts = apply_qc(cfg, chain, llm_posts)
    if breaking_post is not None and breaking_post not in llm_posts:
        qc_kept = apply_qc(cfg, chain, [breaking_post])
        if qc_kept:
            breaking_post = qc_kept[0]
        else:
            breaking_post = None

    posts = valid_carry + local_posts + llm_posts
    if breaking_post is not None:
        posts.insert(0, breaking_post)
    # A forced rebuild must not queue the same topic twice.
    seen_posts: set[str] = set()
    unique_posts: list[QueuePost] = []
    for post in posts:
        if post.id in seen_posts:
            continue
        seen_posts.add(post.id)
        unique_posts.append(post)
    posts = unique_posts
    tracker.ensure_metadata(posts)

    # Hard final checks after QC rewrites: banned phrases, quality, similarity.
    clean_posts: list[QueuePost] = []
    dropped_reasons: dict[str, int] = {}
    for post in posts:
        refresh_style_fields(post)
        banned = find_banned_phrases(f"{post.hook_title}\n{post.body}", banned_phrases)
        if banned:
            post.last_error = "banned: " + ",".join(banned[:2])
            dropped_reasons["banned"] = dropped_reasons.get("banned", 0) + 1
            log.info("[quality] drop %s (%s)", post.id, post.last_error)
            continue
        score = score_quality(cfg, post)
        post.quality_score = score
        if score < tracker.min_quality_score():
            post.last_error = f"quality {score:.1f} < {tracker.min_quality_score():.1f}"
            dropped_reasons["quality"] = dropped_reasons.get("quality", 0) + 1
            log.info("[quality] drop %s (%s)", post.id, post.last_error)
            continue
        clean_posts.append(post)
    posts = clean_posts
    candidate_ids = {post.id for post in posts}
    corpus = similarity_corpus(
        cfg, state, queue,
        exclude_ids=set(tracker.ignore_ids) | candidate_ids,
        published_limit=30,
    )
    if not corpus:
        corpus = list(base_corpus)
    posts, sim_dropped = filter_similar_posts(cfg, posts, corpus)
    if sim_dropped:
        dropped_reasons["similar"] = len(sim_dropped)
    tracker.sync_accepted(posts)

    if len(posts) < target:
        produced = len(posts)
        fill = build_local_fill(
            cfg, lore, state, day, now, target - produced, posts,
            tracker=tracker, angles=angles, rng=rng,
        )
        if fill:
            log.info(
                "Backfilled %d local posts (sources/LLM produced %d of %d)",
                len(fill),
                produced,
                target,
            )
        posts += fill
    posts = apply_spoiler_cap(cfg, posts)
    posts = trim_posts(posts, target)
    tracker.ensure_metadata(posts)

    # ONE editorial pass per day over the final candidate pool.
    editor_decision = chain.editor_pass(posts, day.isoformat(), notes=notes)
    posts, editor_dropped = apply_editor_decision(posts, editor_decision)
    tracker.sync_accepted(posts)
    editor_log = {
        "applied": bool(editor_decision.get("applied")),
        "skipped": editor_decision.get("skipped", ""),
        "provider": editor_decision.get("provider", ""),
        "drops": list(editor_decision.get("drop") or []),
        "dropped": editor_dropped,
        "order": list(editor_decision.get("order") or []),
        "flags": list(editor_decision.get("flags") or []),
        "notes": list(editor_decision.get("notes") or []),
        "before": len(posts) + len(editor_dropped),
        "after": len(posts),
        "pre_filter_drops": dropped_reasons,
    }
    state.record_editor_log(day.isoformat(), editor_log)
    log.info(
        "[editor] applied=%s dropped=%d kept=%d flags=%d",
        editor_log["applied"], len(editor_dropped), len(posts), len(editor_log["flags"]),
    )

    # Persist quota/caches/cooldowns even if scheduling or queue writing fails
    # later; a crashed run must not hand out a fresh free-tier budget.
    if not dry_run:
        state.save()

    # Shuffle-and-validate reorder: no adjacent same type/template/entity/style.
    # Capture the previous post's fingerprints before finalize_metadata writes
    # today's values into state.json.
    previous_style = tracker.recent_state_styles()
    ordered = reorder_posts(
        posts, seed=day.isoformat() + "|editor", previous=previous_style,
    )
    conflicts = count_adjacent_conflicts(ordered, previous_style)
    if conflicts:
        log.warning("[diversity] %d adjacency conflicts remain after reorder", conflicts)

    slots = plan_slots(
        now,
        len(ordered),
        start_hour=cfg.get_int("schedule.active_hours.start", 9),
        end_hour=cfg.get_int("schedule.active_hours.end", 23),
        min_gap_minutes=cfg.get_int("schedule.min_gap_minutes", 30),
        jitter_minutes=cfg.get_int("schedule.jitter_minutes", 5),
        tz=cfg.tz,
    )
    if len(slots) < len(ordered):
        log.warning("Scheduler produced %d slots for %d posts; trimming", len(slots), len(ordered))
        ordered = ordered[: len(slots)]
    tracker.ensure_metadata(ordered)

    start_hour = cfg.get_int("schedule.active_hours.start", 9)
    end_hour = cfg.get_int("schedule.active_hours.end", 23)
    grace = cfg.get_int("schedule.grace_minutes", 60)
    breaking_enabled_slots = 0
    for post, slot in zip(ordered, slots):
        post.scheduled_at = to_iso(slot)
        post.day = day.isoformat()
    # Breaking post goes out at the next run inside active hours (not stale).
    for post in ordered:
        if post.breaking and breaking_enabled_slots < max(1, max_breaking):
            if within_active_hours(now_local, start_hour, end_hour, grace):
                post.scheduled_at = to_iso(now)
            else:
                post.scheduled_at = to_iso(next_active_start(now, start_hour, end_hour, cfg.tz))
            breaking_enabled_slots += 1
    # Refresh final style fields and record openings/closings/emoji/template,
    # angle + entity cooldowns for tomorrow's planner.
    tracker.finalize_metadata(ordered)

    # Trend-based angle proposals are saved for human review only; they are
    # never picked automatically by the angle bank.
    if cfg.get_bool("editorial.propose_angles", True):
        recent_topics = [p.angle_text for p in ordered if p.angle_text][:8]
        proposals = chain.propose_angles(
            trend_topics, recent_topics,
            limit=cfg.get_int("editorial.propose_angles_limit", 6),
        )
        added = save_proposed_angles(state, proposals, limit=60)
        if added:
            log.info("[angles] saved %d proposed angles for review", len(added))

    variety = compute_variety(cfg, state, queue, day, target=target, posts=ordered)
    variety_log = state.data.setdefault("variety_log", {})
    if isinstance(variety_log, dict):
        variety_log[day.isoformat()] = variety
        for old_day in sorted(variety_log)[:-30]:
            variety_log.pop(old_day, None)
    if isinstance(state.data.get("content_plan"), dict):
        state.data["content_plan"]["variety"] = variety
    log.info(
        "[variety] score=%.1f types=%s wiki=%.1f%% conflicts=%d",
        variety.get("score", 0.0), variety.get("types"), variety.get("wiki_share", 0.0),
        variety.get("adjacency_conflicts", 0),
    )

    for post, item in pairs:
        if any(p.id == post.id for p in ordered):
            state.mark_seen(item.source, item.source_id, item.url, now)

    # Image pipeline + needs_image admin notifications.
    notify_cb = None
    if not dry_run:
        if telegram_client is None:
            telegram_client = TelegramClient(cfg, dry_run=False)
        from bot.admin import notify_image_needed

        def notify_cb(done_post: QueuePost) -> None:  # type: ignore[misc]
            notify_image_needed(cfg, state, telegram_client, done_post)  # type: ignore[arg-type]

    image_counts = assign_images(
        cfg, state, queue, ordered, dry_run=dry_run, notify_callback=notify_cb,
    )
    log.info("[images] image sources: %s", image_counts)

    queue.replace_pending(ordered)
    state.data["last_collect"] = to_iso(now)
    if isinstance(state.data.get("content_plan"), dict):
        state.data["content_plan"]["image_sources"] = image_counts
    state.bump("collected", len(ordered))
    state.prune()

    if not dry_run:
        queue.prune()
        queue.save()
        state.save()

    if dry_run:
        path = write_preview(cfg, ordered, day)
        print_previews(cfg, ordered)
        print(f"\nPreview written to {path}")
    else:
        log.info("Queue prepared: %d posts for %s", len(ordered), day.isoformat())

    if not ordered:
        log.error("No posts were prepared")
        notify_admin(cfg, "⚠️ امروز هیچ پستی آماده نشد. لاگ‌های GitHub Actions را بررسی کنید.", dry_run=dry_run)
        return 1

    if cfg.get_bool("telegram.notify_on_success", False):
        kinds: dict[str, int] = {}
        for post in ordered:
            kinds[post.kind] = kinds.get(post.kind, 0) + 1
        novel = sum(1 for p in ordered if p.spoiler_level == "novel")
        needs = sum(1 for p in ordered if p.status == "needs_image")
        summary = "، ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
        notify_admin(
            cfg,
            "✅ صف امروز آماده شد\n"
            f"📅 {day.isoformat()}\n"
            f"📝 {len(ordered)} پست\n"
            f"🎭 {summary}\n"
            f"⚠️ اسپویلر رمان: {novel}\n"
            f"🖼 نیازمند عکس: {needs}",
            dry_run=dry_run,
        )

    return 0


def os_safe_json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)
