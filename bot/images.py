"""Image pipeline for posts.

Order of preference:
  1. Source image (Reddit preview, news og:image, YouTube thumbnail, wiki infobox)
  2. Local image library (data/images + images.json keyword mapping)
  3. Optional free AI mood image (Pollinations, disabled by default)
  4. Mark the post `needs_image` and ask the admin in private chat.

All network/file checks are wrapped so a broken image never stops a run.
"""

from __future__ import annotations

import html
import logging
import re
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urljoin, urlsplit

import requests

from bot.config import Config
from bot.models import QueuePost
from bot.sources.fandom import page_content, wikitext_to_text
from bot.state import StateStore
from bot.utils import DEFAULT_UA, http_get, is_http_url, load_json, short_hash, to_iso, utcnow

log = logging.getLogger(__name__)

IMAGE_MAGIC = {
    b"\xff\xd8\xff": "jpg",
    b"\x89PNG\r\n\x1a\n": "png",
    b"GIF87a": "gif",
    b"GIF89a": "gif",
}
INFOBOX_IMAGE_RE = re.compile(r"\|\s*image(?:1|2)?\s*=\s*([^\n|]+)", re.IGNORECASE)
META_IMAGE_RE = re.compile(
    r'<meta[^>]+(?:property|name|itemprop)\s*=\s*["\'](?:og:image(?::url)?|twitter:image(?::src)?|image)["\']'
    r'[^>]*content\s*=\s*["\']([^"\']+)["\']',
    re.IGNORECASE,
)
META_IMAGE_RE_ALT = re.compile(
    r'<meta[^>]+content\s*=\s*["\']([^"\']+)["\'][^>]+(?:property|name|itemprop)\s*=\s*["\'](?:og:image(?::url)?|twitter:image(?::src)?|image)["\']',
    re.IGNORECASE,
)


def _max_bytes(cfg: Config) -> int:
    try:
        mb = float(cfg.get("images.max_size_mb", 8))
    except (TypeError, ValueError):
        mb = 8.0
    return int(max(0.1, mb) * 1024 * 1024)


def _looks_like_image_bytes(data: bytes) -> bool:
    if not data:
        return False
    if any(data.startswith(magic) for magic in IMAGE_MAGIC):
        return True
    # WebP: RIFF....WEBP
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return True
    return False


def validate_local_image(path: Path, cfg: Config) -> bool:
    try:
        if not path.exists() or not path.is_file():
            return False
        size = path.stat().st_size
        if size <= 0 or size > _max_bytes(cfg):
            return False
        with path.open("rb") as handle:
            head = handle.read(32)
        if not _looks_like_image_bytes(head):
            log.debug("[images] local file is not a valid image: %s", path)
            return False
        suffix = path.suffix.lower()
        if suffix and suffix not in (".jpg", ".jpeg", ".png", ".webp", ".gif"):
            log.debug("[images] unsupported local image extension: %s", path)
            return False
        return True
    except OSError as exc:
        log.debug("[images] local check failed %s: %s", path, exc)
        return False


def validate_image_url(url: str | None, cfg: Config, *, timeout: float | None = None) -> bool:
    if not is_http_url(url or ""):
        return False
    if not cfg.get_bool("images.validate_urls", True):
        return True
    timeout = timeout or cfg.get_float("images.timeout", 12)
    max_bytes = _max_bytes(cfg)
    try:
        response = requests.get(
            url,
            stream=True,
            timeout=timeout,
            headers={"User-Agent": DEFAULT_UA, "Accept": "image/*,*/*;q=0.8", "Referer": ""},
        )
        try:
            if response.status_code >= 400:
                return False
            content_type = str(response.headers.get("Content-Type") or "").lower()
            if content_type and not content_type.startswith("image/"):
                return False
            length = response.headers.get("Content-Length")
            if length:
                try:
                    if int(length) > max_bytes:
                        return False
                except ValueError:
                    pass
            chunk = b""
            for piece in response.iter_content(chunk_size=256):
                chunk += piece
                if len(chunk) >= 32:
                    break
            if _looks_like_image_bytes(chunk):
                return True
            if content_type.startswith("image/"):
                # Some CDNs do not allow ranges/streaming; accept a declared
                # image type only when we could not read bytes at all.
                return not chunk
            return False
        finally:
            response.close()
    except Exception as exc:
        log.debug("[images] URL validation failed %s: %s", ("%.100s" % url), exc)
        return False


def fetch_og_image(article_url: str, cfg: Config) -> str | None:
    """Best-effort og:image / twitter:image extraction from an article page."""
    if not is_http_url(article_url):
        return None
    try:
        response = http_get(
            article_url,
            timeout=cfg.get_float("images.timeout", 12),
            headers={"Accept": "text/html,application/xhtml+xml"},
        )
        ctype = str(response.headers.get("Content-Type") or "").lower()
        if ctype and "html" not in ctype and "xml" not in ctype:
            return None
        text = response.text[:400000]
        match = META_IMAGE_RE.search(text) or META_IMAGE_RE_ALT.search(text)
        if not match:
            return None
        candidate = html.unescape(match.group(1)).strip()
        if candidate.startswith("//"):
            candidate = "https:" + candidate
        candidate = urljoin(str(response.url), candidate)
        if not is_http_url(candidate):
            return None
        if validate_image_url(candidate, cfg):
            return candidate
    except Exception as exc:
        log.debug("[images] og:image failed for %.80s: %s", article_url, exc)
    return None


def _wiki_bases(cfg: Config, state: StateStore) -> list[str]:
    candidates: list[str] = []
    for value in [state.get_fandom_base(), cfg.get("sources.fandom.base_url")] + cfg.get_list(
        "sources.fandom.fallback_base_urls"
    ):
        text = str(value or "").strip().rstrip("/")
        if text and text not in candidates:
            candidates.append(text)
    return candidates


def _infobox_image_url(base: str, raw_wikitext: str) -> str | None:
    match = INFOBOX_IMAGE_RE.search(raw_wikitext or "")
    if not match:
        return None
    value = match.group(1).strip()
    value = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", value)
    value = value.replace("{{", "").replace("}}", "").strip()
    if not value:
        return None
    if value.startswith("//"):
        return "https:" + value
    if value.startswith("http://") or value.startswith("https://"):
        return value
    filename = value.removeprefix("File:").removeprefix("Image:").replace(" ", "_").strip()
    if not filename:
        return None
    return f"{base}/wiki/Special:FilePath/{quote(filename)}?width=900"


def fetch_wiki_page(
    cfg: Config,
    state: StateStore,
    title: str,
    *,
    timeout: float | None = None,
) -> tuple[str, str | None]:
    """Return (plain wikitext text, infobox/page image URL) for a wiki title.

    The result is cached in state.wiki_cache for a few days. On any error this
    simply returns ("", None).
    """
    title = (title or "").strip()
    if not title:
        return "", None
    cache = state.data.setdefault("wiki_cache", {})
    cached = cache.get(title) if isinstance(cache, dict) else None
    if isinstance(cached, dict):
        return str(cached.get("text") or ""), cached.get("image_url")

    timeout = timeout or cfg.get_float("images.timeout", 12)
    for base in _wiki_bases(cfg, state):
        try:
            response = http_get(
                f"{base}/api.php",
                params={
                    "action": "query",
                    "prop": "revisions|info|pageimages",
                    "rvprop": "content",
                    "rvslots": "main",
                    "inprop": "url",
                    "piprop": "original|thumbnail",
                    "pithumbsize": 900,
                    "redirects": 1,
                    "titles": title,
                    "format": "json",
                    "formatversion": 2,
                },
                timeout=timeout,
                headers={"Accept": "application/json"},
            )
            payload = response.json()
            if not isinstance(payload, dict) or payload.get("error"):
                continue
            pages = (payload.get("query") or {}).get("pages") or []
            if isinstance(pages, dict):
                pages = list(pages.values())
            if not pages:
                continue
            page = pages[0]
            raw = page_content(page)
            text = wikitext_to_text(raw)
            image_url = None
            for key in ("original", "thumbnail"):
                node = page.get(key)
                if isinstance(node, dict) and node.get("source"):
                    image_url = str(node["source"])
                    break
            if not image_url:
                image_url = _infobox_image_url(base, raw)
            if image_url and not validate_image_url(image_url, cfg):
                image_url = None
            result = {
                "fetched_at": to_iso(utcnow()),
                "text": text[:12000],
                "image_url": image_url,
            }
            try:
                cache[title] = result
                state.set_fandom_base(base)
            except Exception:
                pass
            return result["text"], image_url
        except Exception as exc:
            log.debug("[images] wiki page %r failed on %s: %s", title, base, exc)
            continue
    return "", None


def find_local_image(cfg: Config, text: str) -> str | None:
    """Pick the best local image from data/images/images.json by keywords."""
    try:
        local_dir = Path(str(cfg.get("images.local_dir", "data/images")))
        map_path = Path(str(cfg.get("images.local_map", "data/images/images.json")))
        if not local_dir.is_absolute():
            local_dir = cfg.root / local_dir
        if not map_path.is_absolute():
            map_path = cfg.root / map_path
        data = load_json(map_path, {}) or {}
    except Exception as exc:
        log.debug("[images] local map unreadable: %s", exc)
        return None

    entries: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if isinstance(data.get("images"), list):
            entries = [e for e in data["images"] if isinstance(e, dict)]
        elif isinstance(data.get("mappings"), list):
            entries = [e for e in data["mappings"] if isinstance(e, dict)]
        else:
            # Also allow simple {"keyword": "file.png"} maps.
            for key, value in data.items():
                if key in ("version", "_comment"):
                    continue
                if isinstance(value, str):
                    entries.append({"file": value, "keywords": [key]})
                elif isinstance(value, list):
                    entries.append({"file": str(value[0]) if value else "", "keywords": [key]})
    if not entries:
        return None

    haystack = (text or "").lower()
    best: tuple[int, str] | None = None
    for index, entry in enumerate(entries):
        filename = str(entry.get("file") or entry.get("path") or "").strip()
        if not filename:
            continue
        keywords = entry.get("keywords") or entry.get("match") or []
        if isinstance(keywords, str):
            keywords = [keywords]
        if not isinstance(keywords, list):
            continue
        score = 0
        for keyword in keywords:
            kw = str(keyword).strip().lower()
            if kw and kw in haystack:
                # Longer/more specific keywords score higher.
                score += max(1, len(kw))
        if score <= 0:
            continue
        candidate = Path(filename)
        if not candidate.is_absolute():
            candidate = local_dir / candidate
        if not validate_local_image(candidate, cfg):
            continue
        # Preserve the relative path when inside the project root for portability.
        try:
            stored = str(candidate.resolve().relative_to(cfg.root.resolve()))
        except ValueError:
            stored = str(candidate)
        if best is None or score > best[0]:
            best = (score, stored)
    return best[1] if best else None


def build_ai_prompt(post: QueuePost) -> str:
    kind = post.kind
    title = re.sub(r"[^\w\s\u0600-\u06FF-]", " ", post.hook_title or "")[:120]
    base = {
        "news": "dramatic atmospheric news illustration",
        "meme_art": "playful mysterious fan-art mood illustration",
        "video": "cinematic video thumbnail mood",
        "wiki": "antique book and mysterious archive mood",
        "lore_pathway": "mystical pathway symbol, glowing sequence ladder, tarot motif",
        "lore_character": "mysterious silhouetted Victorian figure in foggy street",
        "if_liked": "open tarot cards and old books on a wooden desk",
        "top5": "five glowing tarot cards arranged in a row",
        "this_day": "old pocket watch and candle in a foggy Victorian room",
        "mini_theory": "crimson moon over a mysterious Victorian city, detective notes",
        "versus": "two contrasting tarot cards facing each other, fog and candlelight",
        "sequence_ladder": "mystical ascending ladder of symbols in gray fog",
        "poll": "simple elegant poll background, tarot card and ink",
    }.get(kind, "mysterious Victorian steampunk atmosphere, gray fog, crimson moon, tarot cards, candles")
    return (
        f"{base}; symbolic mood only, no specific copyrighted characters, no text, no watermark, "
        f"no logos, painterly cinematic lighting, inspired by {title}"
    )


def generate_ai_image(post: QueuePost, cfg: Config) -> str | None:
    if not cfg.get_bool("images.ai_enabled", False):
        return None
    if cfg.get("images.ai_service", "pollinations") != "pollinations":
        return None
    try:
        width = cfg.get_int("images.ai_width", 1024)
        height = cfg.get_int("images.ai_height", 1024)
        prompt = build_ai_prompt(post)
        seed = int(short_hash("ai", post.id, length=8), 16) % 1_000_000
        url = (
            "https://image.pollinations.ai/prompt/"
            f"{quote(prompt, safe='')}?width={width}&height={height}&nologo=true&seed={seed}"
        )
        if validate_image_url(url, cfg, timeout=cfg.get_float("images.ai_timeout", 25)):
            return url
    except Exception as exc:
        log.warning("[images] AI image failed for %s: %s", post.id, exc)
    return None


def should_require_image(cfg: Config, post: QueuePost) -> bool:
    if not cfg.get_bool("content.allow_photos", True):
        return False
    if post.poll or post.kind in ("quiz", "poll"):
        return False
    if post.spoiler_level != "none":
        # Image posts are never sent with spoiler bodies anyway (safety).
        return False
    required = [str(k) for k in cfg.get_list("images.required_kinds")]
    return post.kind in required


def _clear_image(post: QueuePost) -> None:
    post.image_url = None
    post.image_path = None
    post.image_file_id = None
    post.image_source = ""
    post.image_note = ""


def assign_post_image(
    cfg: Config,
    state: StateStore,
    post: QueuePost,
    *,
    dry_run: bool = False,
) -> str:
    """Resolve one image for a post. Returns the image_source or 'needs_image'."""
    if post.poll or post.kind in ("quiz", "poll"):
        return ""
    if post.image_source == "admin" and post.image_file_id:
        return "admin"
    if post.spoiler_level != "none" and cfg.get_bool("images.skip_spoiler_images", True):
        # Never attach a potentially spoiler image to a spoiler-labelled post;
        # publishing only sends photos for spoiler_level == "none" anyway.
        _clear_image(post)
        return ""

    # Already has a valid local/AI/admin image from a previous attempt?
    if post.image_path:
        path = Path(post.image_path)
        if not path.is_absolute():
            path = cfg.root / path
        if validate_local_image(path, cfg):
            return post.image_source or "local"
        post.image_path = None
    if post.image_url and post.image_source in ("source", "ai", "local") and validate_image_url(post.image_url, cfg):
        return post.image_source

    # 1) Source's own image
    candidate = post.image_url if post.image_url and post.image_source in ("", "source") else None
    if candidate and not validate_image_url(candidate, cfg):
        candidate = None
    if not candidate and post.source == "news" and post.source_url:
        candidate = fetch_og_image(post.source_url, cfg)
        if candidate:
            post.image_url = candidate
    if not candidate and post.source in ("fandom", "local") and post.source_title:
        # Lore posts: use wiki infobox image, credited to the wiki (post.credit).
        _, wiki_image = fetch_wiki_page(cfg, state, post.source_title)
        if wiki_image:
            candidate = wiki_image
    if candidate:
        post.image_url = candidate
        post.image_path = None
        post.image_file_id = None
        post.image_source = "source"
        post.image_note = ""
        return "source"

    # 2) Local library
    haystack = " ".join([
        post.hook_title, post.body[:600], post.source_title,
        " ".join(post.hashtags), post.source_id,
    ])
    local = find_local_image(cfg, haystack)
    if local:
        post.image_path = local
        post.image_url = None
        post.image_file_id = None
        post.image_source = "local"
        post.image_note = ""
        return "local"

    # 3) Optional AI atmospheric image
    ai_url = generate_ai_image(post, cfg)
    if ai_url:
        post.image_url = ai_url
        post.image_path = None
        post.image_file_id = None
        post.image_source = "ai"
        post.image_note = "🖼 تصویر با هوش مصنوعی ساخته شده است."
        return "ai"

    # 4) needs_image flow
    if should_require_image(cfg, post):
        post.status = "needs_image"
        post.needs_image_since = to_iso(utcnow())
        post.image_source = ""
        post.image_note = ""
        return "needs_image"
    _clear_image(post)
    return "none"


def assign_images(
    cfg: Config,
    state: StateStore,
    queue,
    posts: list[QueuePost],
    *,
    dry_run: bool = False,
    notify_callback: Callable[[QueuePost], None] | None = None,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for post in posts:
        if post.status != "pending":
            counts[post.status] = counts.get(post.status, 0) + 1
            continue
        source = assign_post_image(cfg, state, post, dry_run=dry_run)
        counts[source or "none"] = counts.get(source or "none", 0) + 1
        if source == "needs_image":
            log.info("[images] %s needs an image (status=needs_image)", post.id)
            if not dry_run and notify_callback:
                try:
                    notify_callback(post)
                except Exception as exc:
                    log.warning("[images] could not notify admin for %s: %s", post.id, exc)
    return counts
