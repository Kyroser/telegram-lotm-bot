"""Tests for the quality upgrade: angles, templates, similarity, diversity,
editor pass, persona rotation, new kinds and report/admin surfaces."""

from __future__ import annotations

import copy
import json
import random
import tempfile
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from bot.config import DEFAULTS, Config
from bot.content.angles import AngleBank, save_proposed_angles
from bot.content.diversity import (
    DiversityTracker,
    apply_editor_decision,
    apply_quality_filter,
    compute_variety,
    count_adjacent_conflicts,
    emoji_only_count,
    find_banned_phrases,
    pair_conflicts,
    reorder_posts,
    score_quality,
)
from bot.content.editorial import apply_note_directives, parse_note_directives
from bot.content.local import build_local_fill, build_local_posts
from bot.content.lore_bank import LoreBank
from bot.content.similarity import (
    filter_similar_posts,
    find_most_similar,
    similarity_score,
)
from bot.content.structures import (
    allowed_templates_for_kind,
    choose_structure_for_kind,
    template_fits_length,
    template_ids,
)
from bot.llm.base import GeneratedPost
from bot.llm.prompts import build_system_prompt, load_persona_parts, select_persona_examples
from bot.models import KIND_LABELS_FA, QueuePost, RawItem
from bot.report import build_report
from bot.state import SCHEMA_VERSION, QueueStore, StateStore

ROOT = Path.cwd()
UTC = timezone.utc
DAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 15, 4, tzinfo=UTC)


def make_cfg(root: Path = ROOT, **overrides) -> Config:
    data = copy.deepcopy(DEFAULTS)
    data["paths"]["lore"] = str(ROOT / "data/lore.json")
    data["paths"]["persona"] = str(ROOT / "data/persona.md")
    data["paths"]["angles"] = str(ROOT / "data/angles.json")
    for dotted, value in overrides.items():
        node = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data, root)


def make_post(post_id: str = "p1", **overrides) -> QueuePost:
    base = dict(
        id=post_id,
        day=DAY.isoformat(),
        kind="news",
        source="reddit",
        source_id=f"src-{post_id}",
        source_url="https://example.com/a",
        source_title="title",
        credit="r/LordofTheMysteries",
        hook_title="عنوان کوتاه",
        body="متن تستی کوتاه برای پست.",
        spoiler_level="none",
        hashtags=[],
        scheduled_at="2026-12-15T09:00:00+00:00",
        created_at="2026-12-15T03:00:00+00:00",
    )
    base.update(overrides)
    return QueuePost(**base)


class SimilarityTest(unittest.TestCase):
    def test_identical_text_is_high_and_distinct_is_low(self) -> None:
        text = "کلاین مورتی در شهر تینگن زندگی می‌کند و مسیر احمق را انتخاب می‌کند."
        self.assertGreaterEqual(similarity_score(text, text), 0.99)
        other = "آدری هال در باکلند با خانواده‌ی اشرافی خود زندگی می‌کند."
        self.assertLess(similarity_score(text, other), 0.35)

    def test_find_most_similar_and_filter(self) -> None:
        text = "یک داستانک طرفدارانه درباره‌ی مه خاکستری و رازهای شهر تینگن."
        corpus = [{"id": "old", "text": text}, {"id": "other", "text": "خبر تازه درباره‌ی انیمه"}]
        score, closest = find_most_similar(text, corpus, threshold=0.62)
        self.assertGreaterEqual(score, 0.62)
        self.assertEqual(closest, "old")
        duplicate = make_post("dup", hook_title="یک داستانک طرفدارانه", body=text)
        kept, dropped = filter_similar_posts(make_cfg(), [duplicate], corpus, threshold=0.62)
        self.assertEqual(kept, [])
        self.assertEqual(len(dropped), 1)
        self.assertIn("similar", duplicate.last_error or "")


class AngleBankTest(unittest.TestCase):
    def test_data_bank_has_enough_angles_and_unique_ids(self) -> None:
        bank = AngleBank.load(ROOT / "data/angles.json")
        all_entries = bank.all_entries()
        self.assertGreaterEqual(len(all_entries), 80)
        ids = [entry["id"] for entry in all_entries]
        self.assertEqual(len(ids), len(set(ids)))
        for group in (
            "lore_pathway", "lore_character", "trivia", "news", "discussion",
            "mini_discussion", "meme_art", "fan_art", "video", "wiki", "extra",
            "quiz", "poll",
        ):
            self.assertTrue(bank.entries(group), group)
        for entry in all_entries:
            self.assertGreaterEqual(len(entry["text"].strip()), 8)

    def test_cooldown_placeholder_and_proposals(self) -> None:
        bank = AngleBank({
            "groups": {
                "news": [
                    {"id": "n1", "text": "سؤال اول درباره‌ی {entity}"},
                    {"id": "n2", "text": "سؤال دوم بدون جای خالی"},
                    {"id": "n3", "text": "سؤال سوم بدون جای خالی"},
                ]
            }
        })
        tmp = Path(tempfile.mkdtemp())
        state = StateStore(tmp / "state.json")
        first = bank.pick("news", state, DAY, rng=random.Random(1), cooldown_days=30)
        self.assertIsNotNone(first)
        state.mark_angle_used(first["id"], DAY)
        self.assertTrue(state.angle_used_within(first["id"], 30, DAY))
        self.assertFalse(state.angle_used_within(first["id"], 30, DAY + timedelta(days=31)))
        second = bank.pick(
            "news", state, DAY, rng=random.Random(1), cooldown_days=30,
            exclude_ids={first["id"]},
        )
        self.assertNotEqual(first["id"], second["id"])
        safe = bank.pick(
            "news", state, DAY, rng=random.Random(1), cooldown_days=30,
            exclude_ids={first["id"]}, avoid_placeholder=True,
        )
        self.assertNotIn("{entity}", safe["text"])

        proposals = [
            {"type": "news", "text": "یک زاویه‌ی تازه درباره‌ی خبر انیمه"},
            {"type": "news", "text": "یک زاویه‌ی تازه درباره‌ی خبر انیمه"},
            {"type": "trivia", "text": "کوتاه"},
            "یک ایده‌ی خام طولانی برای بررسی انسانی",
        ]
        added = save_proposed_angles(state, proposals, limit=10)
        self.assertEqual(len(added), 2)
        self.assertEqual(len(save_proposed_angles(state, proposals, limit=10)), 0)


class StructuresTest(unittest.TestCase):
    def test_twelve_plus_templates_and_kind_allowlists(self) -> None:
        self.assertGreaterEqual(len(template_ids()), 12)
        self.assertEqual(len(template_ids()), len(set(template_ids())))
        fan_art = allowed_templates_for_kind("fan_art_spotlight", "short")
        self.assertIn("fan_art_appreciation", fan_art)
        self.assertNotIn("listicle", fan_art)
        quiz = allowed_templates_for_kind("quiz", "short")
        self.assertIn("poll_prompt", quiz)
        self.assertFalse(template_fits_length("three_lines", "medium"))
        self.assertFalse(template_fits_length("poll_prompt", "medium"))
        for kind in ("news", "discussion", "mini_discussion", "wiki", "lore_pathway"):
            for length in ("short", "medium", "long"):
                self.assertTrue(choose_structure_for_kind(random.Random(3), kind, length))

    def test_template_selection_avoids_recent_and_excluded(self) -> None:
        allowed = allowed_templates_for_kind("news", "medium")
        chosen = choose_structure_for_kind(
            random.Random(2), "news", "medium",
            exclude={allowed[0]}, recent=allowed[1:3],
        )
        self.assertIn(chosen, allowed)
        self.assertNotEqual(chosen, allowed[0])


class DiversityRulesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.state = StateStore(self.tmp / "state.json")
        self.queue = QueueStore(self.tmp / "queue.json", [])

    def _tracker(self, cfg: Config | None = None, target: int = 5) -> DiversityTracker:
        return DiversityTracker(cfg or make_cfg(), self.state, self.queue, DAY, target=target)

    def test_daily_and_weekly_caps(self) -> None:
        cfg = make_cfg(**{
            "content.diversity.daily_caps": {"news": 1},
            "content.diversity.weekly_caps": {"news": 7},
        })
        tracker = self._tracker(cfg)
        self.assertTrue(tracker.can_add_kind("news"))
        tracker.register(make_post("n1", kind="news", entity="کلاین"))
        self.assertFalse(tracker.can_add_kind("news"))
        ok, reason = tracker.can_add(make_post("n2", kind="news", entity="آدری"))
        self.assertFalse(ok)
        self.assertEqual(reason, "daily_cap:news")

        cfg_week = make_cfg(**{
            "content.diversity.daily_caps": {},
            "content.diversity.weekly_caps": {"trivia": 1},
        })
        history = make_post("old", kind="trivia", day=(DAY - timedelta(days=2)).isoformat())
        self.state.record_published_history(history, DAY - timedelta(days=2))
        weekly = self._tracker(cfg_week)
        self.assertFalse(weekly.can_add_kind("trivia"))

    def test_entity_cooldown_and_wiki_ratio(self) -> None:
        self.state.mark_entity_used("کلاین مورتی", DAY - timedelta(days=3))
        tracker = self._tracker()
        self.assertTrue(tracker.entity_blocked("کلاین مورتی"))
        ok, reason = tracker.can_add(make_post("a", kind="news", entity="کلاین مورتی"))
        self.assertFalse(ok)
        self.assertEqual(reason, "entity_cooldown")
        self.assertFalse(self.state.entity_used_within("کلاین مورتی", 10, DAY + timedelta(days=11)))

        wiki_cfg = make_cfg(**{"content.diversity.daily_caps": {}, "content.diversity.wiki_max_day_ratio": 0.2})
        wiki_tracker = self._tracker(wiki_cfg, target=5)
        self.assertTrue(wiki_tracker.can_add_kind("wiki"))
        wiki_tracker.register(make_post("w1", kind="wiki", entity="مه"))
        self.assertFalse(wiki_tracker.can_add_kind("wiki"))

    def test_quality_score_and_filter_reject_banned_phrases(self) -> None:
        bad = make_post(
            "bad", kind="trivia", length_class="medium", template="story_first",
            angle_id="a1", body="در دنیای مه همه‌چیز آرام است. " * 30,
        )
        self.assertEqual(score_quality(make_cfg(), bad), 0.0)
        self.assertEqual(apply_quality_filter(make_cfg(), [bad]), [])

        good = make_post(
            "good", kind="trivia", length_class="medium", template="story_first",
            angle_id="a1", body="این یک متن کافی و طبیعی برای پست است. " * 25,
        )
        self.assertGreater(score_quality(make_cfg(), good), 6.0)
        self.assertEqual([p.id for p in apply_quality_filter(make_cfg(), [good])], ["good"])
        self.assertEqual(find_banned_phrases("بیایید با هم شروع کنیم"), ["بیایید با هم"])

    def test_finalize_trims_hashtags_emojis_and_flags_banned(self) -> None:
        posts = [
            make_post("p1", body="خط اول 😀😀😀\nمتن\nپایان", hashtags=["#a", "#b", "#c", "#d", "#e"]),
            make_post("p2", body="در دنیای مه یک خط\nمتن\nپایان", hashtags=["#x"]),
            make_post("p3", body="شروع دیگر\nمتن\nپایان", hashtags=["#y"]),
        ]
        for post in posts:
            post.length_class = "medium"
            post.template = "story_first"
        tracker = DiversityTracker(make_cfg(), self.state, self.queue, DAY, target=6)
        tracker.finalize_metadata(posts)
        self.assertLessEqual(emoji_only_count(posts[0].body), 2)
        self.assertTrue(any(not post.hashtags for post in posts))
        self.assertTrue(all(len(post.hashtags) <= 3 for post in posts))
        self.assertTrue(any("banned:" in flag for flag in posts[1].editor_flags))

    def test_adjacency_reasons_and_reorder(self) -> None:
        first = make_post(
            "a", kind="news", entity="کلاین", template="story_first",
            opening_sig="o1", closing_sig="c1", emoji_set="🌫",
        )
        same = make_post(
            "b", kind="news", entity="کلاین", template="story_first",
            opening_sig="o1", closing_sig="c1", emoji_set="🌫",
        )
        reasons = pair_conflicts(first, same)
        for expected in ("type", "template", "entity", "opening", "closing", "emoji"):
            self.assertIn(expected, reasons)

        kinds = ["news", "trivia", "discussion", "wiki", "meme_art", "video"]
        posts = []
        for index, kind in enumerate(kinds):
            posts.append(make_post(
                f"ok{index}", kind=kind, entity=f"entity-{index}",
                template=f"tpl-{index}", opening_sig=f"open-{index}",
                closing_sig=f"close-{index}", emoji_set=f"e{index}",
            ))
        shuffled = [posts[3], posts[0], posts[5], posts[1], posts[4], posts[2]]
        ordered = reorder_posts(shuffled, seed="test")
        self.assertEqual(len(ordered), 6)
        self.assertEqual(count_adjacent_conflicts(ordered), 0)

    def test_variety_score_penalizes_repeated_entities(self) -> None:
        kinds = ["news", "trivia", "discussion", "wiki", "meme_art", "video"]
        lengths = ["short", "short", "medium", "medium", "long", "long"]
        posts = []
        for index, kind in enumerate(kinds):
            posts.append(make_post(
                f"v{index}", kind=kind, entity=f"entity-{index}",
                template=f"tpl-{index}", opening_sig=f"open-{index}",
                closing_sig=f"close-{index}", emoji_set=f"e{index}",
                length_class=lengths[index],
                scheduled_at=f"2026-12-15T{8 + index:02d}:00:00+00:00",
            ))
        queue = QueueStore(self.tmp / "vq.json", posts)
        variety = compute_variety(make_cfg(), self.state, queue, DAY, target=6, posts=posts)
        self.assertEqual(variety["score"], 100.0)
        self.assertEqual(variety["adjacency_conflicts"], 0)

        for post in posts:
            post.entity = "کلاین مورتی"
        repeated = compute_variety(make_cfg(), self.state, queue, DAY, target=6, posts=posts)
        self.assertLess(repeated["score"], 90.0)
        self.assertIn("کلاین مورتی", repeated["repeated_entities"])


class EditorTest(unittest.TestCase):
    def test_apply_drops_flags_and_order(self) -> None:
        posts = [make_post("p1"), make_post("p2"), make_post("p3")]
        kept, dropped = apply_editor_decision(posts, {
            "applied": True,
            "drop": [{"id": "p2", "reason": "weak"}],
            "flags": [{"id": "p1", "flags": ["generic opening"], "reason": "needs work"}],
            "order": ["p3", "p1"],
        })
        self.assertEqual([post.id for post in kept], ["p3", "p1"])
        self.assertEqual(dropped, [{"id": "p2", "reason": "weak"}])
        self.assertIn("editor:generic opening", posts[0].editor_flags)
        self.assertIn("editor:needs work", posts[0].editor_flags)
        self.assertIn("editor_drop:weak", posts[1].editor_flags)

        ignored, dropped_none = apply_editor_decision(posts, {"applied": False, "drop": [{"id": "p3"}]})
        self.assertEqual([post.id for post in ignored], ["p1", "p2", "p3"])
        self.assertEqual(dropped_none, [])

    def test_editor_log_roundtrip_and_report_sections(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        cfg = make_cfg(tmp, **{
            "paths.reports": str(tmp / "reports"),
            "llm.provider": "none",
            "llm.fallback": [],
        })
        state = StateStore(tmp / "state.json")
        queue = QueueStore(tmp / "q.json", [])
        state.record_editor_log(DAY.isoformat(), {
            "applied": True, "dropped": [{"id": "p2", "reason": "weak"}],
            "order": ["p3", "p1"], "flags": [{"id": "p1", "flags": ["a", "b"]}],
            "pre_filter_drops": {"quality": 1}, "notes": ["less wiki"],
        })
        self.assertEqual(state.editor_log_for(DAY.isoformat())["dropped"][0]["id"], "p2")
        state.data["variety_log"][DAY.isoformat()] = {
            "score": 87.5, "total": 6, "type_distribution": {"news": 50.0},
            "repeated_entities": {}, "repeated_entities_week": {},
            "wiki_share": 16.7, "wiki_ratio_limit": 20.0,
            "lengths": {"short": 2, "medium": 3, "long": 1}, "adjacency_conflicts": 0,
        }
        md, html, summary = build_report(
            cfg, state, queue, now=datetime(2026, 12, 15, 20, 15, tzinfo=UTC),
        )
        self.assertIn("تنوع محتوا", md)
        self.assertIn("87.5", md)
        self.assertIn("ویراستار نهایی", md)
        self.assertIn("less wiki", md)
        self.assertIn("87.5", summary)
        self.assertIn("تنوع", html)

    def test_note_directives_reduce_wiki_and_refill(self) -> None:
        directives = parse_note_directives(["کمتر ویکی، بیشتر بحث"])
        self.assertIn("wiki", directives["less"])
        self.assertIn("discussion", directives["more"])
        self.assertEqual(parse_note_directives(["درباره‌ی آمون ننویس"])["avoid"], ["آمون"])
        self.assertEqual(parse_note_directives(["پرهیز از آدری"])["avoid"], ["آدری"])

        mix = {"news": 1, "discussion": 1, "mini_discussion": 1, "meme_art": 1, "wiki": 2}
        adjusted, _ = apply_note_directives(make_cfg(), mix, ["کمتر ویکی"], 6)
        self.assertEqual(sum(adjusted.values()), 6)
        self.assertNotIn("wiki", adjusted)
        more, _ = apply_note_directives(make_cfg(), {"news": 1}, ["بیشتر ویکی"], 6)
        self.assertEqual(sum(more.values()), 6)
        self.assertEqual(more.get("wiki"), 1)


class PersonaTest(unittest.TestCase):
    def test_persona_has_examples_and_rotates_two_to_three(self) -> None:
        cfg = make_cfg()
        core, examples = load_persona_parts(cfg)
        self.assertIn("نکن", core)
        self.assertGreaterEqual(len(examples), 4)

        tmp = Path(tempfile.mkdtemp())
        persona = tmp / "persona.md"
        persona.write_text(
            "هسته‌ی شخصیت کانال\n- بنویس: طبیعی و کوتاه.\n<!-- EXAMPLES_START -->\n"
            + "\n\n### نمونه\n".join(f"EX-{index} متن نمونه" for index in range(1, 5)),
            encoding="utf-8",
        )
        custom = make_cfg(tmp, **{"paths.persona": str(persona)})
        selected = select_persona_examples(custom, count=2, rng=random.Random(1))
        self.assertEqual(len(selected), 2)
        prompt = build_system_prompt(
            custom, StateStore(tmp / "state.json"), example_count=3, rng=random.Random(1),
        )
        self.assertIn("هسته‌ی شخصیت کانال", prompt)
        self.assertEqual(prompt.count("EX-"), 3)
        self.assertIn("STYLE EXAMPLES", prompt)


class NewKindsTest(unittest.TestCase):
    class FakeChain:
        available = True

        def __init__(self) -> None:
            self.calls = []

        def generate_post(self, item, **kwargs):
            self.calls.append((item, kwargs))
            return GeneratedPost(
                hook_title="یک عنوان تازه",
                body="متن پست کافی و طبیعی برای تست این نوع محتوای تازه. " * 4,
                spoiler_level="none",
                hashtags=["#تست"],
                provider="fake",
                model="test",
            )

    def _item(self, kind: str, **extra) -> RawItem:
        return RawItem(
            source="reddit",
            source_id=f"id-{kind}",
            title="Lord of the Mysteries discussion",
            url="https://example.com/x",
            published_at=NOW - timedelta(hours=2),
            summary="خلاصه",
            author=extra.pop("author", ""),
            comments=extra.pop("comments", 10),
            image_url=extra.pop("image_url", None),
            kind_hint=kind,
            extra={"subreddit": "LordofTheMysteries", **extra},
        )

    def test_mini_discussion_gets_native_two_sided_poll(self) -> None:
        from bot.collect import post_from_item

        cfg = make_cfg()
        chain = self.FakeChain()
        post = post_from_item(
            cfg, chain, self._item("mini_discussion"), DAY, NOW,
            meta={"angle_text": "نظریه‌ی آمون درست است یا فقط یک حدس؟", "entity": "آمون"},
        )
        self.assertIsNotNone(post)
        self.assertEqual(post.kind, "mini_discussion")
        self.assertEqual(post.format_label, KIND_LABELS_FA["mini_discussion"])
        self.assertEqual(post.entity, "آمون")
        self.assertIsNotNone(post.poll)
        self.assertGreaterEqual(len(post.poll["options"]), 3)
        self.assertIn("نظریه", post.poll["question"])

    def test_fan_art_spotlight_requires_image_and_credits_artist(self) -> None:
        from bot.collect import post_from_item

        post = post_from_item(
            make_cfg(), self.FakeChain(),
            self._item("fan_art_spotlight", author="Mina", image_url="https://example.com/art.jpg"),
            DAY, NOW, meta={"angle_text": "این فن‌آرت چه حسی دارد؟"},
        )
        self.assertIsNotNone(post)
        self.assertEqual(post.kind, "fan_art_spotlight")
        self.assertEqual(post.image_url, "https://example.com/art.jpg")
        self.assertIn("هنرمند: Mina", post.credit)
        self.assertIn("r/LordofTheMysteries", post.credit)

        no_image = post_from_item(
            make_cfg(), self.FakeChain(),
            self._item("fan_art_spotlight", author="Mina"), DAY, NOW,
            meta={"angle_text": "بدون عکس"},
        )
        self.assertIsNotNone(no_image)
        self.assertFalse(no_image.has_image)


class LocalTrackerTest(unittest.TestCase):
    def test_six_local_posts_obey_variety_rules(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        cfg = make_cfg()
        bank = LoreBank.load(ROOT / "data/lore.json")
        angles = AngleBank.load(ROOT / "data/angles.json")
        state = StateStore(tmp / "state.json")
        queue = QueueStore(tmp / "queue.json", [])
        tracker = DiversityTracker(
            cfg, state, queue, DAY, target=6, angles=angles, rng=random.Random(7),
        )
        posts = build_local_posts(
            cfg, bank, state, DAY, NOW, {"lore_pathway": 1, "lore_character": 1},
            tracker=tracker, angles=angles, rng=random.Random(7),
        )
        posts.extend(build_local_fill(
            cfg, bank, state, DAY, NOW, 6 - len(posts), posts,
            tracker=tracker, angles=angles, rng=random.Random(7),
        ))
        self.assertEqual(len(posts), 6)
        self.assertGreaterEqual(len({post.kind for post in posts}), 4)
        entities = [post.entity for post in posts if post.entity]
        self.assertEqual(len(entities), len(set(entities)))
        angle_ids = [post.angle_id for post in posts if post.angle_id]
        self.assertEqual(len(angle_ids), len(set(angle_ids)))
        ordered = reorder_posts(posts, seed="local-tracker")
        self.assertEqual(count_adjacent_conflicts(ordered), 0)
        for post in posts:
            self.assertGreaterEqual(post.quality_score, cfg.get_float("content.min_quality_score", 6.0))
            self.assertLessEqual(len(post.hashtags), 3)
            self.assertTrue(post.template)
            self.assertTrue(post.angle_text)
            self.assertIn(post.length_class, ("short", "medium", "long"))


class AdminSurfaceTest(unittest.TestCase):
    class FakeClient:
        last_poll_id = None

        def __init__(self) -> None:
            self.messages: list[tuple[int, str, dict]] = []

        def send_message(self, chat_id, text, **kwargs):
            self.messages.append((chat_id, text, kwargs))
            return 1

        def send_photo(self, *args, **kwargs):
            return 1

        def send_poll(self, *args, **kwargs):
            return 1

    def test_queue_shows_kind_entity_angle_and_note_reports_effect(self) -> None:
        from unittest import mock
        import os

        from bot.admin import handle_update

        tmp = Path(tempfile.mkdtemp())
        cfg = make_cfg(tmp, **{"admin.enabled": True})
        state = StateStore(tmp / "state.json")
        queue = QueueStore(tmp / "queue.json", [
            make_post(
                "p1", kind="mini_discussion", entity="آمون",
                angle_text="نظریه‌ی آمون درست است یا فقط یک حدس؟",
                scheduled_at="2026-12-15T09:00:00+00:00",
            )
        ])
        client = self.FakeClient()
        now = datetime(2026, 12, 15, 12, tzinfo=UTC)

        def update(text: str) -> dict:
            return {"update_id": 1, "message": {"message_id": 5, "chat": {"id": 123}, "text": text}}

        with mock.patch.dict(os.environ, {"TELEGRAM_ADMIN_CHAT_ID": "123"}, clear=False):
            handle_update(cfg, state, queue, client, update("/queue"), now=now)
            handle_update(cfg, state, queue, client, update("/note کمتر ویکی"), now=now)

        combined = "\n".join(text for _, text, _ in client.messages)
        self.assertIn("۱۰ پست بعدی صف", combined)
        self.assertIn("بحث کوچک", combined)
        self.assertIn("آمون", combined)
        self.assertIn("نظریه‌ی آمون", combined)
        self.assertIn("کمتر: دانش‌نامه", combined)
        self.assertIn("کمتر ویکی", state.recent_notes(1)[0])


class CollectEditorWiringTest(unittest.TestCase):
    def test_collect_applies_single_editor_pass_and_logs_it(self) -> None:
        from unittest import mock

        from bot.collect import run_collect
        from bot.llm.chain import LLMChain

        tmp = Path(tempfile.mkdtemp())
        mix = {
            "lore_pathway": 1, "lore_character": 1, "trivia": 1,
            "if_liked": 1, "top5": 1, "this_day": 1,
        }
        cfg = make_cfg(tmp, **{
            "paths.state": str(tmp / "state.json"),
            "paths.queue": str(tmp / "queue.json"),
            "paths.reports": str(tmp / "reports"),
            "content.mix": mix,
            "content.local_expand_with_llm": False,
            "llm.provider": "none",
            "llm.fallback": [],
            "trending.enabled": False,
            "telegram.validate_on_collect": False,
            "telegram.notify_on_success": False,
        })
        cfg.data["sources"] = {
            name: {"enabled": False}
            for name in ("reddit", "fandom", "youtube", "news", "twitter", "trends")
        }

        calls: list[list[str]] = []

        def fake_editor(self, posts, day, *, notes=None):
            calls.append([post.id for post in posts])
            return {
                "applied": True,
                "drop": [{"id": posts[-1].id, "reason": "test drop"}],
                "order": [post.id for post in reversed(posts[:-1])],
                "flags": [{"id": posts[0].id, "flags": ["test flag"]}],
                "notes": ["less wiki"],
                "provider": "fake:test",
            }

        with mock.patch.object(LLMChain, "editor_pass", fake_editor), \
                mock.patch.object(LLMChain, "propose_angles", return_value=[]), \
                mock.patch("bot.collect.assign_images", return_value={"none": 0}):
            code = run_collect(cfg, dry_run=False, limit=6, force=True)

        self.assertEqual(code, 0)
        self.assertEqual(len(calls), 1)
        queue = QueueStore.load(tmp / "queue.json")
        self.assertEqual(len(queue.posts), 5)
        dropped_id = calls[0][-1]
        self.assertIsNone(queue.find(dropped_id))
        state = StateStore.load(tmp / "state.json")
        editor_logs = state.data.get("editor_log") or {}
        self.assertEqual(len(editor_logs), 1)
        log = next(iter(editor_logs.values()))
        self.assertTrue(log.get("applied"))
        self.assertEqual(log.get("dropped")[0]["id"], dropped_id)
        self.assertEqual(log.get("notes"), ["less wiki"])
        self.assertEqual(log.get("provider"), "fake:test")


class SchemaV4Test(unittest.TestCase):
    def test_old_state_gets_v4_fields(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        path = tmp / "state.json"
        path.write_text(
            json.dumps({"version": 2, "seen": {"a": "2026-12-15T00:00:00+00:00"}}),
            encoding="utf-8",
        )
        state = StateStore.load(path)
        self.assertEqual(state.data["schema_version"], SCHEMA_VERSION)
        for key in ("angle_usage", "entity_cooldowns", "editor_log", "variety_log",
                    "content_plan"):
            self.assertIsInstance(state.data[key], dict, key)
        for key in ("published_history", "proposed_angles", "recent_templates"):
            self.assertIsInstance(state.data[key], list, key)

    def test_prune_removes_old_variety_and_editor_logs(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        state = StateStore(tmp / "state.json")
        state.data["variety_log"] = {
            "2026-01-01": {"score": 10.0},
            datetime.now(UTC).date().isoformat(): {"score": 90.0},
        }
        state.data["editor_log"] = {
            "2026-01-01": {"applied": True},
            datetime.now(UTC).date().isoformat(): {"applied": True},
        }
        state.data["angle_usage"] = {"old": "2026-01-01", "fresh": datetime.now(UTC).date().isoformat()}
        state.prune()
        self.assertNotIn("2026-01-01", state.data["variety_log"])
        self.assertNotIn("2026-01-01", state.data["editor_log"])
        self.assertNotIn("old", state.data["angle_usage"])
        self.assertIn("fresh", state.data["angle_usage"])

    def test_old_queue_post_gets_new_defaults(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        path = tmp / "queue.json"
        path.write_text(json.dumps({"version": 1, "posts": [{
            "id": "old1", "day": DAY.isoformat(), "kind": "news", "source": "news",
            "source_id": "s", "source_url": "https://example.com", "source_title": "t",
            "credit": "c", "hook_title": "h", "body": "b", "spoiler_level": "none",
            "hashtags": ["#a"], "scheduled_at": "2026-12-15T09:00:00+00:00",
            "created_at": "2026-12-15T03:00:00+00:00",
        }]}), encoding="utf-8")
        post = QueueStore.load(path).posts[0]
        self.assertEqual(post.entity, "")
        self.assertEqual(post.angle_id, "")
        self.assertEqual(post.angle_text, "")
        self.assertEqual(post.template, "")
        self.assertEqual(post.length_class, "")
        self.assertEqual(post.editor_flags, [])


if __name__ == "__main__":
    unittest.main()
