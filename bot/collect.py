"""Daily collection: fetch sources, rank, generate Persian posts, fill queue.json."""

from __future__ import annotations

import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime
from html import escape as html_escape

from bot.config import Config
from bot.content.local import build_local_fill, build_local_posts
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
from bot.llm.chain import LLMChain
from bot.models import QueuePost, RawItem, SourceResult
from bot.scheduler import plan_slots
from bot.scoring import Scorer, dedupe_items
from bot.sources import build_sources
from bot.sources.trends import collect_trends
from bot.state import QueueStore, StateStore
from bot.telegram.client import TelegramClient
from bot.telegram.formatting import render_post
from bot.telegram.notify import notify_admin
from bot.utils import parse_iso, short_hash, strip_html, to_iso, utcnow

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
def post_from_item(cfg: Config, chain: LLMChain, item: RawItem, day: date, now: datetime) -> QueuePost | None:
    generated = chain.generate_post(item)
    if not generated:
        return None
    kind = normalize_kind(item.kind)
    image = item.image_url if cfg.get_bool("content.allow_photos", True) and generated.spoiler_level == "none" else None
    credit = item.display_source()
    if kind == "meme_art" and item.author:
        credit = f"{credit} • {item.author}"
    return QueuePost(
        id=f"{day.isoformat()}-{kind}-{short_hash(item.source, item.source_id, length=8)}",
        day=day.isoformat(),
        kind=kind,
        source=item.source,
        source_id=item.source_id,
        source_url=item.url,
        source_title=item.title,
        credit=item.display_source(),
        hook_title=generated.hook_title,
        body=generated.body,
        spoiler_level=generated.spoiler_level,
        hashtags=generated.hashtags,
        scheduled_at="",
        created_at=to_iso(now),
        image_url=image,
        poll=None,
        llm_provider=f"{generated.provider}:{generated.model}",
        source_score=item.final_score,
    )


def generate_llm_posts(
    cfg: Config,
    chain: LLMChain,
    ranked: list[RawItem],
    mix: dict[str, int],
    day: date,
    now: datetime,
    budget: int,
) -> tuple[list[QueuePost], list[tuple[QueuePost, RawItem]]]:
    if budget <= 0 or not chain.available:
        return [], []

    buckets = bucket_items(ranked)
    # Keep a single source from monopolising the queue, but allow it to fill a
    # small daily budget when it is the only source that returned items.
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
        post = post_from_item(cfg, chain, item, day, now)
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
            f"{post.kind} | spoiler={post.spoiler_level} | {post.source}"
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
                + f"<br><em>Answer: {int(post.poll.get('correct_option_id', 0)) + 1}</em></p>"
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
        print(f"[{index}/{len(posts)}] {local} | {post.kind} | spoiler={post.spoiler_level} | {post.source}")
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
        pending_today = sum(1 for p in existing_today if p.status == "pending")
        log.info(
            "Queue already prepared for %s (%d posts, %d pending); use --force to rebuild.",
            day.isoformat(), len(existing_today), pending_today,
        )
        return 0

    if not dry_run and cfg.get_bool("telegram.validate_on_collect", True):
        try:
            TelegramClient(cfg, dry_run=False).validate_channel()
        except Exception as exc:
            log.error("Telegram validation failed: %s", exc)
            notify_admin(cfg, f"❌ اعتبارسنجی تلگرام شکست خورد:\n{exc}")

    signals = collect_trends(cfg, state)

    sources = build_sources(cfg)
    if not sources:
        log.warning("No sources are enabled in config.yaml")

    results = fetch_all(sources, state)
    items: list[RawItem] = []
    for result in results:
        items.extend(result.items)
    items.extend(signals.items)

    fresh = [item for item in items if not state.is_seen(item.source, item.source_id, item.url)]
    log.info("Collected %d items, %d unseen", len(items), len(fresh))

    scorer = Scorer(cfg, signals.terms)
    ranked = dedupe_items(scorer.rank(fresh, now))
    log.info("Ranked %d unique candidates", len(ranked))

    mix = scale_mix(cfg.get("content.mix", {}), target)
    lore = LoreBank.load(cfg.path("lore"))
    local_posts = build_local_posts(cfg, lore, state, day, now, mix)
    log.info("Built %d local lore/quiz posts", len(local_posts))

    old_pending = [p for p in queue.pending() if p.day != day.isoformat()]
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
        chain = LLMChain(cfg, state)
        llm_posts, pairs = generate_llm_posts(cfg, chain, ranked, mix, day, now, budget)
        log.info(
            "Generated %d LLM posts (quota: %s)",
            len(llm_posts), os_safe_json(chain.snapshot()) if chain else "none",
        )
    else:
        log.info("LLM budget is zero; using local posts only")

    posts = carry + local_posts + llm_posts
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

    for post, slot in zip(ordered, slots):
        post.scheduled_at = to_iso(slot)
        post.day = day.isoformat()

    for post, item in pairs:
        if any(p.id == post.id for p in ordered):
            state.mark_seen(item.source, item.source_id, item.url, now)

    queue.replace_pending(ordered)
    state.data["last_collect"] = to_iso(now)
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
        summary = "، ".join(f"{k}={v}" for k, v in sorted(kinds.items()))
        notify_admin(
            cfg,
            "✅ صف امروز آماده شد\n"
            f"📅 {day.isoformat()}\n"
            f"📝 {len(ordered)} پست\n"
            f"🎭 {summary}\n"
            f"⚠️ اسپویلر رمان: {novel}",
            dry_run=dry_run,
        )

    return 0


def os_safe_json(value) -> str:
    try:
        return json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        return str(value)
