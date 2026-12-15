"""Unit tests: utils, scoring, scheduling, planner."""

from __future__ import annotations

import random
import unittest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from bot.content.planner import interleave, scale_mix
from bot.models import QueuePost, RawItem
from bot.scheduler import plan_slots, within_active_hours
from bot.scoring import Scorer, dedupe_items
from bot.utils import (
    canonical_url,
    parse_iso,
    strip_html,
    title_similarity,
    truncate,
)

UTC = timezone.utc
TEHRAN = ZoneInfo("Asia/Tehran")


def item(title: str, score: float = 10, comments: int = 5, source: str = "reddit") -> RawItem:
    return RawItem(
        source=source,
        source_id=title,
        title=title,
        url="https://example.com/" + title.replace(" ", "-"),
        published_at=datetime(2026, 12, 15, 6, 0, tzinfo=UTC),
        summary="Klein Moretti and the Fool pathway",
        score=score,
        comments=comments,
        kind_hint="discussion",
    )


def post(kind: str, index: int) -> QueuePost:
    return QueuePost(
        id=f"{kind}-{index}",
        day="2026-12-15",
        kind=kind,
        source="test",
        source_id=str(index),
        source_url="https://example.com",
        source_title="t",
        credit="c",
        hook_title="h",
        body="b",
        spoiler_level="none",
        hashtags=["#a"],
        scheduled_at="",
        created_at="2026-12-15T00:00:00+00:00",
    )


class UtilsTest(unittest.TestCase):
    def test_strip_html(self) -> None:
        self.assertEqual(strip_html("<p>Hello <b>world</b></p>"), "Hello world")
        self.assertEqual(strip_html("a<br>b"), "a\nb")
        self.assertEqual(strip_html(None), "")

    def test_truncate_respects_words(self) -> None:
        text = "one two three four five six seven"
        result = truncate(text, 20)
        self.assertLessEqual(len(result), 20)
        self.assertTrue(result.endswith("…"))

    def test_canonical_url_drops_tracking(self) -> None:
        url = "https://www.Example.com/path/?utm_source=x&b=2&a=1#frag"
        self.assertEqual(canonical_url(url), "https://example.com/path?a=1&b=2")

    def test_title_similarity(self) -> None:
        a = "New Lord of the Mysteries donghua trailer released"
        b = "New Lord of the Mysteries donghua trailer is released"
        c = "Circle of Inevitability chapter discussion"
        self.assertGreater(title_similarity(a, b), 0.85)
        self.assertLess(title_similarity(a, c), 0.5)

    def test_parse_iso(self) -> None:
        self.assertEqual(parse_iso("2026-12-15T10:00:00Z").hour, 10)
        self.assertIsNone(parse_iso("not a date"))


class ScoringTest(unittest.TestCase):
    def setUp(self) -> None:
        self.now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
        self.cfg = type("Cfg", (), {
            "get_list": lambda self, key, default=None: {
                "keywords.strong": ["lord of the mysteries", "klein moretti"],
                "keywords.weak": ["beyonder"],
                "keywords.negative": ["crypto"],
            }.get(key, default or []),
            "get_float": lambda self, key, default=0.0: default,
        })()

    def test_relevance_rewards_keywords(self) -> None:
        scorer = Scorer(self.cfg)
        good = item("Lord of the Mysteries new art")
        bad = item("Unrelated cooking recipe")
        self.assertGreater(scorer.relevance(good), scorer.relevance(bad))
        self.assertGreater(scorer.score(good, self.now), scorer.score(bad, self.now))

    def test_dedupe_keeps_best(self) -> None:
        scorer = Scorer(self.cfg)
        a = item("Lord of the Mysteries donghua trailer released", score=100)
        b = item("Lord of the Mysteries donghua trailer is released", score=10)
        for entry in (a, b):
            scorer.score(entry, self.now)
        kept = dedupe_items([a, b])
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0].score, 100)

    def test_negative_keyword_suppresses(self) -> None:
        scorer = Scorer(self.cfg)
        bad = item("Lord of the Mysteries crypto giveaway")
        self.assertLess(scorer.score(bad, self.now), 20)


class SchedulerTest(unittest.TestCase):
    def test_within_active_hours(self) -> None:
        self.assertTrue(within_active_hours(datetime(2026, 12, 15, 9, 0, tzinfo=TEHRAN), 9, 23))
        self.assertFalse(within_active_hours(datetime(2026, 12, 15, 23, 0, tzinfo=TEHRAN), 9, 23))
        self.assertTrue(within_active_hours(datetime(2026, 12, 15, 23, 30, tzinfo=TEHRAN), 9, 23, 60))

    def test_plan_slots_spread_and_sorted(self) -> None:
        now = datetime(2026, 12, 15, 3, 50, tzinfo=TEHRAN)
        slots = plan_slots(
            now, 20, start_hour=9, end_hour=23, min_gap_minutes=30,
            jitter_minutes=0, tz=TEHRAN, rng=random.Random(1),
        )
        self.assertEqual(len(slots), 20)
        local = [slot.astimezone(TEHRAN) for slot in slots]
        self.assertGreaterEqual(local[0].hour, 9)
        self.assertLess(local[-1].hour, 23)
        for earlier, later in zip(local, local[1:]):
            self.assertGreater(later, earlier)

    def test_plan_slots_never_in_past(self) -> None:
        now = datetime(2026, 12, 15, 15, 0, tzinfo=TEHRAN)
        slots = plan_slots(
            now, 6, start_hour=9, end_hour=23, min_gap_minutes=30,
            jitter_minutes=0, tz=TEHRAN, rng=random.Random(2),
        )
        self.assertGreaterEqual(slots[0], now.astimezone(UTC))
        self.assertEqual(len(slots), 6)

    def test_spills_to_next_day_when_window_is_short(self) -> None:
        now = datetime(2026, 12, 15, 22, 0, tzinfo=TEHRAN)
        slots = plan_slots(
            now, 5, start_hour=9, end_hour=23, min_gap_minutes=30,
            jitter_minutes=0, tz=TEHRAN, rng=random.Random(3),
        )
        self.assertEqual(len(slots), 5)
        self.assertGreater(slots[-1].astimezone(TEHRAN).day, 15)


class PlannerTest(unittest.TestCase):
    def test_scale_mix_exact_target(self) -> None:
        mix = {"news": 4, "discussion": 3, "quiz": 1, "trivia": 2}
        scaled = scale_mix(mix, 6)
        self.assertEqual(sum(scaled.values()), 6)
        self.assertGreaterEqual(scaled.get("quiz", 0), 1)

    def test_interleave_round_robin(self) -> None:
        groups = {
            "news": [post("news", 1), post("news", 2), post("news", 3)],
            "trivia": [post("trivia", 1), post("trivia", 2)],
            "quiz": [post("quiz", 1)],
        }
        ordered = interleave(groups, offset=0)
        self.assertEqual(len(ordered), 6)
        self.assertEqual(ordered[0].kind, "news")
        self.assertEqual(ordered[1].kind, "trivia")
        self.assertEqual(ordered[2].kind, "quiz")


if __name__ == "__main__":
    unittest.main()
