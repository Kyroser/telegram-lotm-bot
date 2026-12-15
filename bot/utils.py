"""Shared helpers: time, text, HTTP, JSON, retries.

No Telegram / LLM / source specific logic lives here.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import os
import random
import re
import tempfile
import threading
import time
import unicodedata
from datetime import datetime, timezone
from difflib import SequenceMatcher
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable, Iterable, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import requests
from dateutil import parser as date_parser

from bot.errors import RetryableError, SourceError

log = logging.getLogger(__name__)

UTC = timezone.utc
T = TypeVar("T")

DEFAULT_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 LotMBot/1.0"
)

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "utm_id", "fbclid", "gclid", "dclid", "msclkid", "igshid", "mc_cid",
    "mc_eid", "ref", "ref_src", "ref_url", "source", "cmpid", "ocid",
    "yclid", "s_kwcid", "_hsenc", "_hsmi", "spm", "share_id",
}

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "at", "by", "from", "as",
    "new", "video", "official", "watch", "news",
}


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------
def utcnow() -> datetime:
    return datetime.now(UTC)


def ensure_aware(dt: datetime) -> datetime:
    """Attach UTC to naive datetimes (all internal times are UTC)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def parse_iso(value: Any) -> datetime | None:
    """Parse ISO-8601 / RFC-822-ish strings into an aware UTC datetime."""
    if not value:
        return None
    if isinstance(value, datetime):
        return ensure_aware(value)
    text = str(value).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return ensure_aware(datetime.fromisoformat(text))
    except ValueError:
        pass
    try:
        return ensure_aware(date_parser.parse(text))
    except (ValueError, OverflowError, TypeError):
        return None


def to_iso(dt: datetime) -> str:
    return ensure_aware(dt).isoformat(timespec="seconds")


def hours_since(then: datetime, now: datetime | None = None) -> float:
    now = now or utcnow()
    return max(0.0, (ensure_aware(now) - ensure_aware(then)).total_seconds() / 3600.0)


# ---------------------------------------------------------------------------
# URLs and titles
# ---------------------------------------------------------------------------
def is_http_url(value: str | None) -> bool:
    if not value:
        return False
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return parts.scheme in ("http", "https") and bool(parts.netloc)


def canonical_url(url: str) -> str:
    """Normalise a URL for dedupe: drop tracking params, fragments, trailing /."""
    if not is_http_url(url):
        return (url or "").strip()
    parts = urlsplit(url.strip())
    host = parts.netloc.lower()
    if host.startswith("www."):
        host = host[4:]
    query = [
        (k, v) for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_PARAMS and not k.lower().startswith("utm_")
    ]
    # YouTube needs the video id; keep only meaningful params.
    if "youtube.com" in host or host == "youtu.be":
        query = [(k, v) for k, v in query if k in ("v", "list")]
    query.sort(key=lambda pair: (pair[0], pair[1]))
    path = re.sub(r"/+$", "", parts.path) or "/"
    return urlunsplit((parts.scheme.lower(), host, path, urlencode(query), ""))


def domain_of(url: str) -> str:
    try:
        host = urlsplit(url).netloc.lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def normalize_title(title: str) -> str:
    """Lowercase, strip punctuation/emoji, drop stopwords. Used for similarity."""
    text = unicodedata.normalize("NFKC", title or "").lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^\w\s\u0600-\u06FF]+", " ", text)
    words = [w for w in text.split() if w and w not in _STOPWORDS]
    return " ".join(words)


def title_similarity(a: str, b: str) -> float:
    """0..1 blend of edit-ratio and token Jaccard. Good enough for dedupe."""
    na, nb = normalize_title(a), normalize_title(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ratio = SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jaccard = len(ta & tb) / max(1, len(ta | tb))
    return round(0.6 * ratio + 0.4 * jaccard, 4)


def stable_hash(*parts: Any) -> str:
    raw = "\x1f".join(str(p) for p in parts)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def short_hash(*parts: Any, length: int = 10) -> str:
    return stable_hash(*parts)[:length]


# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("br", "p", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("p", "div", "li", "h1", "h2", "h3", "h4", "tr"):
            self.parts.append("\n")


def strip_html(text: str | None) -> str:
    """HTML -> readable plain text, preserving rough paragraph breaks."""
    if not text:
        return ""
    parser = _TextExtractor()
    try:
        parser.feed(str(text))
        parser.close()
        raw = "".join(parser.parts)
    except Exception:  # malformed markup must never crash a run
        raw = re.sub(r"<[^>]+>", " ", str(text))
    raw = html.unescape(raw).replace("\r\n", "\n").replace("\r", "\n")
    raw = re.sub(r"[ \t\f\v]+", " ", raw)
    raw = re.sub(r"\n\s*\n\s*\n+", "\n\n", raw)
    return raw.strip()


def clean_summary(text: str | None, limit: int = 1200) -> str:
    return truncate(strip_html(text), limit)


def truncate(text: str, limit: int, suffix: str = "…") -> str:
    """Truncate at a sentence/word boundary, never mid-word."""
    text = text or ""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    if len(suffix) >= limit:
        return text[:limit]
    cut = text[: limit - len(suffix)]
    for sep in ("\n\n", "\n", ". ", "! ", "? ", "؟ ", "، ", " "):
        idx = cut.rfind(sep)
        if idx >= int(limit * 0.55):
            return cut[: idx + len(sep)].rstrip() + suffix
    return cut.rstrip() + suffix


def escape_html(text: str | None) -> str:
    return html.escape(text or "", quote=False)


def escape_attr(text: str | None) -> str:
    return html.escape(text or "", quote=True)


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ---------------------------------------------------------------------------
# JSON / files
# ---------------------------------------------------------------------------
def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON atomically so a killed runner never leaves a broken file."""
    ensure_parent(path)
    tmp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", dir=str(path.parent),
            prefix=path.name + ".", suffix=".tmp", delete=False,
        ) as fh:
            tmp_name = fh.name
            json.dump(data, fh, ensure_ascii=False, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    finally:
        if tmp_name and os.path.exists(tmp_name):
            try:
                os.unlink(tmp_name)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Retries
# ---------------------------------------------------------------------------
def retry_call(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 1.5,
    max_delay: float = 25.0,
    retry_on: tuple[type[BaseException], ...] = (RetryableError,),
    label: str = "request",
) -> T:
    last_exc: BaseException | None = None
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return fn()
        except retry_on as exc:  # type: ignore[misc]
            last_exc = exc
            if attempt >= attempts:
                break
            wait = min(max_delay, base_delay * (2 ** (attempt - 1)))
            retry_after = getattr(exc, "retry_after", None)
            if retry_after is not None:
                wait = min(max_delay, max(wait, float(retry_after)))
            wait += random.uniform(0, 0.8)
            log.warning("%s failed (%s), retrying in %.1fs [%d/%d]", label, exc, wait, attempt, attempts)
            time.sleep(wait)
    assert last_exc is not None
    raise last_exc


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
_local = threading.local()


def _session() -> requests.Session:
    session = getattr(_local, "session", None)
    if session is None:
        session = requests.Session()
        _local.session = session
    return session


def _retry_after(response: requests.Response) -> float | None:
    header = response.headers.get("Retry-After")
    if header:
        try:
            return float(header)
        except ValueError:
            pass
    try:
        payload = response.json()
        value = payload.get("parameters", {}).get("retry_after") or payload.get("retry_after")
        if value is not None:
            return float(value)
    except (ValueError, AttributeError):
        pass
    return None


def http_get(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 25.0,
    cookies: dict[str, str] | None = None,
    allow_redirects: bool = True,
) -> requests.Response:
    merged = {"User-Agent": DEFAULT_UA, "Accept-Language": "en-US,en;q=0.9"}
    if headers:
        merged.update(headers)
    try:
        response = _session().get(
            url, params=params, headers=merged, timeout=timeout,
            cookies=cookies, allow_redirects=allow_redirects,
        )
    except requests.RequestException as exc:
        raise RetryableError(f"GET {url} failed: {exc}") from exc

    if response.status_code == 429:
        raise RetryableError(f"429 rate limit from {url}", retry_after=_retry_after(response))
    if 500 <= response.status_code < 600:
        raise RetryableError(f"{response.status_code} from {url}")
    if response.status_code >= 400:
        raise SourceError(f"{response.status_code} from {url}: {response.text[:180]}")
    return response


def http_post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> requests.Response:
    merged = {"User-Agent": DEFAULT_UA, "Content-Type": "application/json"}
    if headers:
        merged.update(headers)
    try:
        response = _session().post(url, json=payload, headers=merged, timeout=timeout)
    except requests.RequestException as exc:
        raise RetryableError(f"POST {url} failed: {exc}") from exc
    if response.status_code == 429:
        raise RetryableError(f"429 rate limit from {url}", retry_after=_retry_after(response))
    if 500 <= response.status_code < 600:
        raise RetryableError(f"{response.status_code} from {url}")
    return response


def http_post_raw(
    url: str,
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 30.0,
) -> requests.Response:
    """POST JSON and return every HTTP status; only network errors raise."""
    merged = {"User-Agent": DEFAULT_UA, "Content-Type": "application/json"}
    if headers:
        merged.update(headers)
    try:
        return _session().post(url, json=body, headers=merged, timeout=timeout)
    except requests.RequestException as exc:
        raise RetryableError(f"POST {url} failed: {exc}") from exc



def fetch_feed(url: str, *, timeout: float = 25.0, headers: dict[str, str] | None = None):
    """Fetch and parse an RSS/Atom feed. Returns a feedparser result object."""
    import feedparser  # imported lazily so unit tests of pure helpers stay light

    response = http_get(url, timeout=timeout, headers=headers)
    parsed = feedparser.parse(response.content)
    if parsed.bozo and not parsed.entries:
        raise SourceError(f"Unparsable feed {url}: {parsed.get('bozo_exception')}")
    return parsed


def feed_time(entry: Any) -> datetime | None:
    """Best-effort published time from a feedparser entry."""
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        value = entry.get(key)
        if value:
            try:
                return datetime(*value[:6], tzinfo=UTC)
            except (TypeError, ValueError):
                continue
    for key in ("published", "updated", "created", "pubDate"):
        parsed = parse_iso(entry.get(key))
        if parsed:
            return parsed
    return None


def entry_link(entry: Any) -> str:
    link = entry.get("link") or ""
    if not link:
        for candidate in entry.get("links", []) or []:
            if candidate.get("href"):
                link = candidate["href"]
                break
    return link


def chunked(items: Iterable[T], size: int) -> Iterable[list[T]]:
    bucket: list[T] = []
    for item in items:
        bucket.append(item)
        if len(bucket) >= size:
            yield bucket
            bucket = []
    if bucket:
        yield bucket
