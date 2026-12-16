"""Embedding-free near-duplicate detection (TF-IDF + word/char n-grams).

No network, no model, no extra dependency. The goal is not semantic perfection;
it is to stop the bot from publishing the same post twice with different words.
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Iterable

from bot.config import Config
from bot.models import QueuePost

log = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[A-Za-z0-9\u0600-\u06FF\u200c]+")
_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+")

_STOPWORDS = {
    # English
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "is",
    "are", "was", "were", "be", "at", "by", "from", "as", "this", "that", "it",
    "its", "you", "your", "we", "they", "he", "she", "but", "not", "have", "has",
    "lord", "mysteries", "mystery", "lotm", "post", "today", "new",
    # Persian high-frequency function words
    "و", "در", "به", "از", "که", "این", "آن", "را", "با", "برای", "یک", "یه",
    "است", "هست", "شد", "شده", "می", "نمی", "تا", "هم", "یا", "اما", "اگر",
    "اگه", "چه", "چی", "کدام", "کدوم", "چرا", "چطور", "او", "ما", "شما", "من",
    "های", "ها", "ترین", "همین", "همان", "خیلی", "بیشتر", "کمتر", "همه", "هر",
    "لرد", "میستریز", "پست", "امروز",
}


def _clean(text: str) -> str:
    value = str(text or "")
    value = _HTML_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = value.replace("\u200c", " ")
    return re.sub(r"\s+", " ", value).strip()


def tokens(text: str, *, keep_stopwords: bool = False) -> list[str]:
    raw = [token.lower() for token in _TOKEN_RE.findall(_clean(text))]
    if keep_stopwords:
        return raw
    return [token for token in raw if len(token) >= 2 and token not in _STOPWORDS]


def word_ngrams(text: str, n: int = 2) -> list[str]:
    words = tokens(text)
    if len(words) < n:
        return [" ".join(words)] if words else []
    return [" ".join(words[index:index + n]) for index in range(len(words) - n + 1)]


def char_ngrams(text: str, n: int = 4) -> set[str]:
    words = tokens(text, keep_stopwords=True)
    compact = "".join(words)
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[index:index + n] for index in range(len(compact) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def post_text(post: QueuePost) -> str:
    return f"{post.hook_title}\n{post.body}\n{post.angle_text or ''}".strip()


def _terms(text: str) -> list[str]:
    return tokens(text) + word_ngrams(text, 2) + word_ngrams(text, 3)


def _tfidf_vectors(documents: list[str]) -> list[dict[str, float]]:
    tokenized = [_terms(doc) for doc in documents]
    df: Counter[str] = Counter()
    for terms in tokenized:
        df.update(set(terms))
    total = max(1, len(documents))
    vectors: list[dict[str, float]] = []
    for terms in tokenized:
        tf = Counter(terms)
        length = max(1, sum(tf.values()))
        vector: dict[str, float] = {}
        for term, count in tf.items():
            idf = math.log((total + 1) / (df.get(term, 0) + 1)) + 1.0
            vector[term] = (count / length) * idf
        vectors.append(vector)
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(value * b.get(term, 0.0) for term, value in a.items())
    norm_a = math.sqrt(sum(value * value for value in a.values()))
    norm_b = math.sqrt(sum(value * value for value in b.values()))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot / (norm_a * norm_b)


def similarity_score(a: str, b: str, corpus: Iterable[str] = ()) -> float:
    """A conservative 0..1 similarity combining lexical and n-gram signals."""
    if not str(a).strip() or not str(b).strip():
        return 0.0
    docs = [str(item) for item in corpus if str(item).strip()]
    docs = docs + [a, b]
    vectors = _tfidf_vectors(docs)
    tfidf = _cosine(vectors[-2], vectors[-1])
    word_bigram = jaccard(set(word_ngrams(a, 2)), set(word_ngrams(b, 2)))
    char_four = jaccard(char_ngrams(a, 4), char_ngrams(b, 4))
    combined = 0.62 * tfidf + 0.23 * word_bigram + 0.15 * char_four
    return round(max(0.0, min(1.0, combined)), 4)


def _compare_vectors(
    query_vector: dict[str, float],
    query_bigram: set[str],
    query_char: set[str],
    other_vector: dict[str, float],
    other_bigram: set[str],
    other_char: set[str],
) -> float:
    tfidf = _cosine(query_vector, other_vector)
    word_bigram = jaccard(query_bigram, other_bigram)
    char_four = jaccard(query_char, other_char)
    combined = 0.62 * tfidf + 0.23 * word_bigram + 0.15 * char_four
    return round(max(0.0, min(1.0, combined)), 4)


def find_most_similar(
    text: str,
    corpus: list[dict[str, str]],
    *,
    threshold: float = 0.62,
) -> tuple[float, str]:
    """Return (highest_score, id_of_closest_post).

    The TF-IDF vectors of the whole corpus are built once; scoring each pair by
    rebuilding the corpus would be quadratic in the number of history posts and
    made day planning noticeably slow.
    """
    if not corpus:
        return 0.0, ""
    corpus_texts = [str(item.get("text") or "") for item in corpus]
    documents = corpus_texts + [str(text)]
    vectors = _tfidf_vectors(documents)
    query_vector = vectors[-1]
    query_bigram = set(word_ngrams(text, 2))
    query_char = char_ngrams(text, 4)
    best_score = 0.0
    best_id = ""
    for index, entry in enumerate(corpus):
        other = corpus_texts[index]
        if not other.strip():
            continue
        score = _compare_vectors(
            query_vector, query_bigram, query_char,
            vectors[index],
            set(word_ngrams(other, 2)),
            char_ngrams(other, 4),
        )
        if score > best_score:
            best_score = score
            best_id = str(entry.get("id") or "")
    return best_score, best_id if best_score >= threshold else ""


def corpus_from_posts(posts: Iterable[QueuePost], *, limit: int | None = None) -> list[dict[str, str]]:
    result = [
        {"id": post.id, "text": post_text(post)}
        for post in posts
        if str(post.body or post.hook_title or "").strip()
    ]
    if limit is not None:
        result = result[:max(0, limit)]
    return result


def filter_similar_posts(
    cfg: Config,
    posts: list[QueuePost],
    corpus: list[dict[str, str]],
    *,
    threshold: float | None = None,
) -> tuple[list[QueuePost], list[tuple[QueuePost, float, str]]]:
    """Drop candidates too similar to history or to an earlier accepted post.

    This is the code-level guard. LLM generation also receives the similarity
    threshold as context, but prompts are never trusted to enforce it.
    """
    if threshold is None:
        threshold = cfg.get_float("content.diversity.similarity_threshold", 0.0)
    if not threshold:
        threshold = cfg.get_float("quality.similarity_threshold", 0.62)
    threshold = float(threshold)
    accepted: list[QueuePost] = []
    dropped: list[tuple[QueuePost, float, str]] = []
    working = list(corpus)
    for post in posts:
        text = post_text(post)
        score, other_id = find_most_similar(text, working, threshold=threshold)
        if score >= threshold:
            post.last_error = f"similar {score:.2f} to {other_id or 'history'}"
            dropped.append((post, score, other_id))
            log.info(
                "[similarity] dropped %s (%.2f vs %s)",
                post.id, score, other_id or "corpus",
            )
            continue
        accepted.append(post)
        working.append({"id": post.id, "text": text})
    return accepted, dropped
