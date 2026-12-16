"""Unit tests: formatting, LLM validation, local content, state/queue."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from bot.config import DEFAULTS, Config
from bot.content.local import pathway_post, quiz_post
from bot.content.lore_bank import LoreBank
from bot.llm.base import (
    build_generated,
    extract_json_object,
    normalize_spoiler,
    sanitize_body,
    sanitize_hashtags,
)
from bot.models import QueuePost
from bot.publish import send_post
from bot.sources.fandom import page_content, wikitext_to_text
from bot.state import QueueStore, StateStore
from bot.telegram.formatting import render_post, split_html


def make_cfg(root: Path) -> Config:
    data = copy.deepcopy(DEFAULTS)
    data["paths"]["lore"] = "data/lore.json"
    return Config(data, root)


def make_post(**overrides) -> QueuePost:
    base = dict(
        id="p1",
        day="2026-12-15",
        kind="news",
        source="reddit",
        source_id="t3_x",
        source_url="https://example.com/a?x=1&y=2",
        source_title="title",
        credit="r/LordofTheMysteries",
        hook_title="عنوان تستی",
        body="این یک متن تستی است.\n\nپاراگراف دوم.",
        spoiler_level="none",
        hashtags=["#تست", "#لرد_آو_د_میستریز"],
        scheduled_at="2026-12-15T09:00:00+00:00",
        created_at="2026-12-15T03:00:00+00:00",
    )
    base.update(overrides)
    return QueuePost(**base)


class FormattingTest(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path.cwd()
        self.cfg = make_cfg(self.root)

    def test_html_is_escaped(self) -> None:
        post = make_post(hook_title="<script>alert(1)</script>", body="a < b & c > d")
        rendered = render_post(post, self.cfg)
        self.assertNotIn("<script>", rendered)
        self.assertIn("&lt;script&gt;", rendered)
        self.assertIn("a &lt; b &amp; c &gt; d", rendered)

    def test_novel_spoiler_wrapped_and_labelled(self) -> None:
        post = make_post(spoiler_level="novel")
        rendered = render_post(post, self.cfg)
        self.assertIn("⚠️ اسپویلر رمان", rendered)
        self.assertIn("<tg-spoiler>", rendered)
        self.assertIn("</tg-spoiler>", rendered)

    def test_none_has_no_warning(self) -> None:
        rendered = render_post(make_post(), self.cfg)
        self.assertNotIn("اسپویلر", rendered)

    def test_split_html_keeps_tags_balanced(self) -> None:
        html = "<b>" + ("کلمه " * 900) + "</b><tg-spoiler>" + ("راز " * 600) + "</tg-spoiler>"
        chunks = split_html(html, limit=600)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 650)
            self.assertEqual(chunk.count("<b>"), chunk.count("</b>"))
            self.assertEqual(chunk.count("<tg-spoiler>"), chunk.count("</tg-spoiler>"))

    def test_split_html_short_text(self) -> None:
        self.assertEqual(split_html("hello"), ["hello"])
        self.assertEqual(split_html("   "), [])

    def test_quiz_poll_gets_spoiler_warning(self) -> None:
        class FakeClient:
            poll: dict | None = None

            def send_poll(self, chat_id, poll):
                self.poll = poll
                return 1

        post = make_post(
            kind="quiz",
            body="",
            spoiler_level="novel",
            source_url="",
            hashtags=[],
            poll={
                "question": "آمون به کدام مسیر تعلق دارد؟",
                "options": ["احمق", "خطا"],
                "correct_option_id": 1,
                "explanation": "پاسخ: خطا",
            },
        )
        client = FakeClient()
        send_post(self.cfg, client, post)
        self.assertIsNotNone(client.poll)
        self.assertIn("اسپویلر رمان", client.poll["question"])
        self.assertEqual(client.poll["correct_option_id"], 1)


class LLMValidationTest(unittest.TestCase):
    def test_extract_json_from_fence(self) -> None:
        raw = '```json\n{"hook_title": "x", "body": "y"}\n```'
        self.assertEqual(extract_json_object(raw)["hook_title"], "x")

    def test_rejects_garbage(self) -> None:
        with self.assertRaises(Exception):
            extract_json_object("no json here")

    def test_normalize_spoiler(self) -> None:
        self.assertEqual(normalize_spoiler("NO SPOILERS"), "none")
        self.assertEqual(normalize_spoiler("donghua level"), "anime")
        self.assertEqual(normalize_spoiler("book spoiler"), "novel")
        self.assertEqual(normalize_spoiler("???"), "novel")

    def test_hashtags(self) -> None:
        tags = sanitize_hashtags(["#کلاین مورتی", "bad!", "#کلاین_مورتی"], ["#پیش‌فرض"])
        self.assertGreaterEqual(len(tags), 2)
        self.assertLessEqual(len(tags), 5)
        self.assertTrue(all(tag.startswith("#") for tag in tags))
        self.assertIn("#کلاین", " ".join(tags))

    def test_body_strips_html_and_urls(self) -> None:
        cleaned = sanitize_body("<b>سلام</b> https://evil.test ادمین", max_chars=500)
        self.assertNotIn("<b>", cleaned)
        self.assertNotIn("https://", cleaned)
        self.assertIn("سلام", cleaned)

    def test_build_generated_upgrades_spoiler_hint(self) -> None:
        data = {
            "hook_title": "عنوان",
            "body": "متن کافی برای یک پست تلگرامی. " * 8,
            "spoiler_level": "none",
            "hashtags": ["#تست"],
        }
        result = build_generated(
            data, defaults=["#لرد"], max_chars=900,
            provider="test", model="m", spoiler_hint="novel",
        )
        self.assertEqual(result.spoiler_level, "novel")
        # Hashtags are optional (0-3): a single supplied tag is valid and defaults
        # are no longer forced in.
        self.assertLessEqual(len(result.hashtags), 3)
        self.assertTrue(all(tag.startswith("#") for tag in result.hashtags))

    def test_short_body_rejected(self) -> None:
        with self.assertRaises(Exception):
            build_generated(
                {"hook_title": "x", "body": "short", "spoiler_level": "none"},
                defaults=[], max_chars=900, provider="t", model="m",
            )


class LocalContentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = make_cfg(Path.cwd())
        self.bank = LoreBank.load(Path.cwd() / "data/lore.json")
        self.now = datetime(2026, 12, 15, 4, 0, tzinfo=timezone.utc)
        self.state = StateStore(Path(tempfile.mkdtemp()) / "state.json")
        self.day = self.now.date()

    def test_pathway_post(self) -> None:
        topic = self.bank.pick("lore_pathway", self.state, self.day)
        self.assertIsNotNone(topic)
        post = pathway_post(self.cfg, topic, self.day, self.now)
        self.assertEqual(post.kind, "lore_pathway")
        self.assertTrue(post.hook_title)
        self.assertGreater(len(post.body), 120)
        self.assertLessEqual(len(post.hashtags), 3)
        self.assertIn(post.length_class, ("short", "medium", "long"))
        self.assertTrue(post.template)
        self.assertTrue(post.angle_text)
        name = str(topic.get("name_fa") or topic.get("name_en") or "")
        self.assertIn(name, f"{post.hook_title}\n{post.body}")

    def test_quiz_poll(self) -> None:
        topic = self.bank.pick("quiz", self.state, self.day)
        self.assertIsNotNone(topic)
        post = quiz_post(self.cfg, topic, self.day, self.now)
        self.assertIsNotNone(post)
        self.assertIsNotNone(post.poll)
        self.assertGreaterEqual(len(post.poll["options"]), 2)
        self.assertLess(post.poll["correct_option_id"], len(post.poll["options"]))

    def test_pick_uses_cooldown(self) -> None:
        first = self.bank.pick("trivia", self.state, self.day)
        second = self.bank.pick("trivia", self.state, self.day)
        self.assertNotEqual(first["id"], second["id"])


class StateQueueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_state_roundtrip_and_seen(self) -> None:
        path = self.tmp / "state.json"
        state = StateStore.load(path)
        state.mark_seen("reddit", "t3_abc", "https://reddit.com/r/x/comments/abc")
        self.assertTrue(state.is_seen("reddit", "t3_abc", ""))
        state.save()
        reloaded = StateStore.load(path)
        self.assertTrue(reloaded.is_seen("reddit", "t3_abc", ""))

    def test_quota(self) -> None:
        state = StateStore.load(self.tmp / "state.json")
        self.assertEqual(state.quota_used("gemini", "2026-12-15"), 0)
        state.quota_consume("gemini", "2026-12-15")
        self.assertEqual(state.quota_used("gemini", "2026-12-15"), 1)

    def test_queue_due_and_publish(self) -> None:
        path = self.tmp / "queue.json"
        saved = make_post(scheduled_at="2026-12-15T09:00:00+00:00")
        store = QueueStore(path, [saved])
        store.save()

        loaded = QueueStore.load(path)
        self.assertEqual(len(loaded.pending()), 1)
        due = loaded.due(datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(len(due), 1)
        not_due = loaded.due(datetime(2026, 12, 15, 8, 0, tzinfo=timezone.utc))
        self.assertEqual(len(not_due), 0)

        loaded.mark_published(saved.id, 42)
        loaded.save()
        again = QueueStore.load(path)
        self.assertEqual(again.posts[0].status, "published")
        self.assertEqual(again.posts[0].message_id, 42)

    def test_corrupt_state_recovers(self) -> None:
        path = self.tmp / "state.json"
        path.write_text("{broken", encoding="utf-8")
        state = StateStore.load(path)
        self.assertEqual(state.data["version"], 2)

    def test_corrupt_queue_recovers(self) -> None:
        path = self.tmp / "queue.json"
        path.write_text("[]", encoding="utf-8")
        store = QueueStore.load(path)
        self.assertEqual(store.posts, [])
        store.save()
        self.assertEqual(QueueStore.load(path).posts, [])


class FandomWikitextTest(unittest.TestCase):
    def test_markup_is_cleaned(self) -> None:
        raw = (
            "{{Infobox|name=Klein}}{{Quote|text=hello}}\n"
            "'''Klein Moretti''' is the [[Fool Pathway|Fool]].<ref name=\"a\">cite</ref>\n"
            "== History ==\n[[File:icon.png|thumb|Caption]] more."
        )
        text = wikitext_to_text(raw)
        self.assertNotIn("{{", text)
        self.assertNotIn("<ref", text)
        self.assertIn("Klein Moretti is the Fool", text)
        self.assertIn("History", text)
        self.assertNotIn("[[", text)
        self.assertNotIn("File:", text)

    def test_page_content_reads_main_slot(self) -> None:
        page = {"revisions": [{"slots": {"main": {"content": "hello"}}}]}
        self.assertEqual(page_content(page), "hello")
        self.assertEqual(page_content({"revisions": [{"content": "old"}]}), "old")
        self.assertEqual(page_content({}), "")


if __name__ == "__main__":
    unittest.main()
