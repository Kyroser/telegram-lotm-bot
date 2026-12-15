"""Daily collection: plan, fetch sources, rank, generate Persian posts, fill queue.json."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from html import escape as html_escape
from typing import Any

from bot.config import Config
from bot.content.editorial import build_editorial_plan
from bot.content.local import EXTRA_KINDS, _extra_post, build_local_fill, build_local_posts
from bot.content.lore_bank import LoreBank
from bot.content.planner import (
    KIND_ORDER,
    bucket_items,
    group_by_kind,
    interleave,
    normalize_kind,
    scale_mix,
    trim_posts,
)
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
) -> QueuePost | None:
    generated = chain.generate_post(item, notes=notes, plan_hint=plan_hint, breaking=breaking)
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
        poll=None,
        llm_provider=f"{generated.provider}:{generated.model}",
        source_score=item.final_score,
        breaking=breaking,
        format_label=KIND_LABELS_FA.get(kind, kind),
    )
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
    per_source_cap = max(2, min(6, budget))
    posts: list[QueuePost] = []
    pairs: list[tuple[QueuePost, RawItem]] = []
    used: set[int] = set()
    per_source: dict[str, int] = {}

    def try_item(item: RawItem) -> bool:
        if id(item) in used:
            return False
        if per_source.get(item.source, 0) >= per_source_cap:
            return False
        used.add(id(item))
        post = post_from_item(
            cfg, chain, item, day, now, notes=notes, plan_hint=plan_hint,
            breaking=bool(item.extra.get("breaking")),
        )
        if not post:
            return False
        posts.append(post)
        pairs.append((post, item))
        per_source[item.source] = per_source.get(item.source, 0) + 1
        return True

    for kind in ("news", "discussion", "video", "meme_art", "wiki"):
        quota = int(mix.get(kind, 0))
        got = 0
        for item in buckets.get(kind, []):
            if got >= quota or len(posts) >= budget or not chain.available:
                break
            if try_item(item):
                got += 1

    # Backfill if local posts were missing or some generations failed.
    if len(posts) < budget and chain.available:
        for item in ranked:
            if len(posts) >= budget or not chain.available:
                break
            if per_source.get(item.source, 0) >= per_source_cap:
                continue
            try_item(item)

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
    generic_titles = {"دانستنی", "نظرسنجی هفته", "Lord of the Mysteries Wiki", ""}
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
            f"{post.kind} | spoiler={post.spoiler_level} | {post.source} | "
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
            f"[{index}/{len(posts)}] {local} | {post.kind} | spoiler={post.spoiler_level} | "
            f"{post.source} | image={post.image_source or 'none'} | status={post.status}"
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
    target = max(1, min(50, int(limit or cfg.get_int("schedule.posts_per_day", 20))))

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
    local_posts = build_local_posts(cfg, lore, state, day, now, mix)
    log.info("Built %d local lore/quiz posts", len(local_posts))
    local_posts = expand_local_posts(cfg, chain, lore, state, local_posts, notes=notes)

    old_pending = [p for p in queue.active() if p.day != day.isoformat()]
    carry = old_pending[:3]
    for overflow in old_pending[3:]:
        queue.mark_skipped(overflow.id, "carry-over limit")
        state.bump("skipped")
    if carry:
        log.info("Carrying over %d unpublished posts", len(carry))

    budget = max(0, target - len(local_posts) - len(carry))
    llm_posts: list[QueuePost] = []
    pairs: list[tuple[QueuePost, RawItem]] = []
    if budget > 0:
        llm_posts, pairs = generate_llm_posts(
            cfg, chain, ranked, mix, day, now, budget,
            notes=notes, plan_hint=plan_hint, avoid=avoid,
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
        # If the trending item was already generated as a normal LLM post,
        # promote that exact post instead of generating a duplicate/extra one.
        existing_breaking = next(
            (p for p in llm_posts + local_posts + carry if p.source_id == breaking_item.source_id),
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
            breaking_post = post_from_item(
                cfg, chain, breaking_item, day, now,
                notes=notes, plan_hint=plan_hint, breaking=True,
            )
            if breaking_post:
                breaking_post.breaking = True
                pairs.append((breaking_post, breaking_item))
                log.info(
                    "[trending] breaking post queued: %s (topic=%r score=%s)",
                    breaking_post.id, breaking_trend.get("topic"), breaking_trend.get("score"),
                )

    # QC pass on LLM-authored posts (generated + expanded local drafts).
    local_posts = apply_qc(cfg, chain, local_posts)
    llm_posts = apply_qc(cfg, chain, llm_posts)
    if breaking_post is not None and breaking_post not in llm_posts:
        qc_kept = apply_qc(cfg, chain, [breaking_post])
        breaking_post = qc_kept[0] if qc_kept else None

    posts = carry + local_posts + llm_posts
    if breaking_post is not None:
        posts.insert(0, breaking_post)
    if len(posts) < target:
        produced = len(posts)
        fill = build_local_fill(cfg, lore, state, day, now, target - produced, posts)
        if fill:
            log.info(
                "Backfilled %d local posts (sources/LLM produced %d of %d)",
                len(fill),
                produced,
                target,
            )
        posts += fill
    # A forced rebuild must not queue the same topic twice.
    seen_posts: set[str] = set()
    unique_posts: list[QueuePost] = []
    for post in posts:
        if post.id in seen_posts:
            continue
        seen_posts.add(post.id)
        unique_posts.append(post)
    posts = unique_posts
    posts = apply_spoiler_cap(cfg, posts)
    posts = trim_posts(posts, target)

    # Persist quota/caches/cooldowns even if scheduling or queue writing fails
    # later; a crashed run must not hand out a fresh free-tier budget.
    if not dry_run:
        state.save()

    offset = day.toordinal() % max(1, len(KIND_ORDER))
    ordered = interleave(group_by_kind(posts), KIND_ORDER, offset)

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
    for post in ordered:
        state.record_opening(post.hook_title, cfg.get_int("editorial.recent_openings", 10))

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
