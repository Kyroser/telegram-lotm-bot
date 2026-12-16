"""Daily mix scaling and round-robin interleaving for content variety."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Iterable

from bot.models import QueuePost, RawItem

LLM_KINDS = (
    "news", "discussion", "mini_discussion", "video", "meme_art",
    "fan_art_spotlight", "wiki",
)
LOCAL_KINDS = (
    "lore_pathway", "lore_character", "trivia", "quiz",
    "if_liked", "top5", "this_day", "mini_theory", "versus", "sequence_ladder", "poll",
)
ALL_KINDS = LLM_KINDS + LOCAL_KINDS
KIND_ORDER = (
    "poll",
    "lore_pathway",
    "news",
    "mini_discussion",
    "if_liked",
    "discussion",
    "trivia",
    "fan_art_spotlight",
    "top5",
    "video",
    "mini_theory",
    "meme_art",
    "lore_character",
    "this_day",
    "wiki",
    "versus",
    "sequence_ladder",
    "quiz",
)


def normalize_kind(kind: str) -> str:
    if kind in LLM_KINDS:
        return kind
    if kind == "trend":
        return "news"
    return "discussion"


def bucket_items(items: Iterable[RawItem]) -> dict[str, list[RawItem]]:
    buckets: dict[str, list[RawItem]] = defaultdict(list)
    for item in items:
        buckets[normalize_kind(item.kind)].append(item)
    for bucket in buckets.values():
        bucket.sort(key=lambda i: i.final_score, reverse=True)
    return dict(buckets)


def scale_mix(mix: dict[str, Any], target: int) -> dict[str, int]:
    """Make the configured mix fit exactly *target* posts."""
    if target <= 0:
        return {}
    if not isinstance(mix, dict):
        return {"news": target}
    result: dict[str, int] = {}
    for key, value in mix.items():
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            result[str(key)] = count
    total = sum(result.values())
    if total == 0:
        return {"news": target}

    while total > target:
        pool = [k for k in result if result[k] > 0 and k != "quiz"]
        if not pool:
            pool = [k for k in result if result[k] > 0]
        if not pool:
            break
        key = max(pool, key=lambda k: (result[k], k))
        result[key] -= 1
        total -= 1

    while total < target:
        result["news"] = result.get("news", 0) + 1
        total += 1

    return {k: v for k, v in result.items() if v > 0}


def group_by_kind(posts: Iterable[QueuePost]) -> dict[str, list[QueuePost]]:
    groups: dict[str, list[QueuePost]] = defaultdict(list)
    for post in posts:
        groups[post.kind].append(post)
    return dict(groups)


def interleave(
    groups: dict[str, list[QueuePost]],
    order: tuple[str, ...] = KIND_ORDER,
    offset: int = 0,
) -> list[QueuePost]:
    queues = {kind: list(posts) for kind, posts in groups.items()}
    sequence = [kind for kind in order if kind in queues]
    sequence += [kind for kind in queues if kind not in sequence]
    if not sequence:
        return []
    if offset:
        shift = offset % len(sequence)
        sequence = sequence[shift:] + sequence[:shift]

    result: list[QueuePost] = []
    while any(queues[kind] for kind in sequence):
        for kind in sequence:
            if queues[kind]:
                result.append(queues[kind].pop(0))
    return result


def trim_posts(posts: list[QueuePost], target: int) -> list[QueuePost]:
    if len(posts) <= target:
        return posts
    result = list(posts)

    def protected(post: QueuePost) -> bool:
        return post.kind in ("quiz", "poll") or bool(getattr(post, "breaking", False))

    while len(result) > target:
        for index in range(len(result) - 1, -1, -1):
            if not protected(result[index]):
                result.pop(index)
                break
        else:
            break
    return result
