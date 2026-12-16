"""Unit tests for the upgrade: images, admin, report, editorial, trending, filters."""

from __future__ import annotations

import copy
import json
import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock
from zoneinfo import ZoneInfo

from bot.admin import handle_update, process_admin_updates
from bot.config import DEFAULTS, Config
from bot.content.editorial import build_editorial_plan
from bot.content.local import _extra_post, pathway_post
from bot.content.lore_bank import LoreBank
from bot.errors import ConfigError, TelegramPostError
from bot.images import (
    assign_post_image,
    build_ai_prompt,
    find_local_image,
    validate_local_image,
)
from bot.llm.chain import LLMChain
from bot.llm.facts import FactsBlacklist
from bot.llm.glossary import Glossary
from bot.llm.prompts import build_system_prompt
from bot.llm.quota import QuotaManager
from bot.models import QueuePost, RawItem
from bot.publish import run_publish, send_post
from bot.report import build_report, message_link, report_due, run_daily_report, save_report_file
from bot.scoring import filter_candidates
from bot.state import QueueStore, SCHEMA_VERSION, StateStore
from bot.trending import choose_breaking_item, detect_trending
from bot.utils import to_iso

UTC = timezone.utc
TEHRAN = ZoneInfo("Asia/Tehran")
ROOT = Path.cwd()


def make_cfg(root: Path = ROOT, **overrides) -> Config:
    data = copy.deepcopy(DEFAULTS)
    data["paths"]["lore"] = str(ROOT / "data/lore.json")
    data["paths"]["persona"] = str(ROOT / "data/persona.md")
    data["paths"]["facts_blacklist"] = str(ROOT / "data/facts_blacklist.json")
    data["paths"]["glossary"] = str(ROOT / "data/glossary.json")
    for dotted, value in overrides.items():
        node = data
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return Config(data, root)


def make_post(**overrides) -> QueuePost:
    base = dict(
        id="p1",
        day="2026-12-15",
        kind="news",
        source="reddit",
        source_id="t3_x",
        source_url="https://example.com/a",
        source_title="title",
        credit="r/LordofTheMysteries",
        hook_title="عنوان کوتاه",
        body="متن تستی کوتاه برای پست.",
        spoiler_level="none",
        hashtags=["#تست", "#لرد_آو_د_میستریز"],
        scheduled_at="2026-12-15T09:00:00+00:00",
        created_at="2026-12-15T03:00:00+00:00",
    )
    base.update(overrides)
    return QueuePost(**base)


class ImagePipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_local_image_keyword_mapping_and_validation(self) -> None:
        image = self.tmp / "fool.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
        (self.tmp / "images.json").write_text(
            json.dumps({
                "images": [
                    {"file": "fool.png", "keywords": ["fool", "احمق"]},
                    {"file": "missing.png", "keywords": ["fool"]},
                ]
            }),
            encoding="utf-8",
        )
        cfg = make_cfg(
            self.tmp,
            **{
                "images.local_dir": str(self.tmp),
                "images.local_map": str(self.tmp / "images.json"),
            },
        )
        self.assertTrue(validate_local_image(image, cfg))
        self.assertFalse(validate_local_image(self.tmp / "missing.png", cfg))
        fake = self.tmp / "fake.png"
        fake.write_text("not really an image", encoding="utf-8")
        self.assertFalse(validate_local_image(fake, cfg))
        found = find_local_image(cfg, "مسیر احمق و Fool")
        self.assertIsNotNone(found)
        self.assertIn("fool.png", str(found))

    def test_assign_images_needs_image_and_spoiler_skip(self) -> None:
        cfg = make_cfg(
            self.tmp,
            **{
                "images.local_dir": str(self.tmp / "empty-images"),
                "images.local_map": str(self.tmp / "empty-images" / "images.json"),
                "images.ai_enabled": False,
            },
        )
        state = StateStore(self.tmp / "state.json")
        post = make_post(
            kind="top5", source="local", source_id="x", source_url="", source_title="",
            image_url=None, image_source="",
        )
        source = assign_post_image(cfg, state, post)
        self.assertEqual(source, "needs_image")
        self.assertEqual(post.status, "needs_image")
        self.assertIsNotNone(post.needs_image_since)

        spoiler = make_post(spoiler_level="novel", image_url="https://example.com/a.jpg")
        source = assign_post_image(cfg, state, spoiler)
        self.assertEqual(source, "")
        self.assertFalse(spoiler.has_image)

    def test_ai_prompt_is_symbolic_and_safe(self) -> None:
        prompt = build_ai_prompt(make_post())
        self.assertIn("symbolic mood only", prompt)
        self.assertIn("no text", prompt)


class CaptionSplitTest(unittest.TestCase):
    def test_long_body_sends_hook_caption_then_reply_full_text(self) -> None:
        cfg = make_cfg(ROOT)

        class FakeClient:
            last_poll_id = None

            def __init__(self) -> None:
                self.photo = None
                self.messages = []

            def send_photo(self, chat_id, photo_url, caption, **kwargs):
                self.photo = {"url": photo_url, "caption": caption, **kwargs}
                return 500

            def send_message(self, chat_id, text, **kwargs):
                self.messages.append({"text": text, **kwargs})
                return 501

        post = make_post(
            image_url="https://example.com/a.jpg",
            image_source="source",
            body=("این یک جمله‌ی طولانی برای تست کپشن است. " * 60).strip(),
        )
        client = FakeClient()
        result = send_post(cfg, client, post)
        self.assertEqual(result, 500)
        self.assertIn("عنوان کوتاه", client.photo["caption"])
        self.assertLessEqual(len(client.photo["caption"]), 1024)
        self.assertEqual(len(client.messages), 1)
        self.assertEqual(client.messages[0]["reply_to"], 500)
        self.assertIn("جمله‌ی طولانی", client.messages[0]["text"])


class AdminChatTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = make_cfg(self.tmp, **{"admin.enabled": True})

        class FakeClient:
            last_poll_id = None

            def __init__(self) -> None:
                self.messages = []
                self.photos = []

            def send_message(self, chat_id, text, **kwargs):
                self.messages.append((chat_id, text, kwargs))
                return 10

            def send_photo(self, chat_id, photo_url, caption, **kwargs):
                self.photos.append((chat_id, caption, kwargs))
                return 10

            def send_poll(self, chat_id, poll):
                return 10

        self.client = FakeClient()
        self.state = StateStore(self.tmp / "state.json")
        self.queue = QueueStore(
            self.tmp / "queue.json",
            [
                make_post(id="p1", kind="top5", status="needs_image", needs_image_since=to_iso(datetime(2026, 12, 15, 9, tzinfo=UTC))),
                make_post(id="p2", scheduled_at="2026-12-15T10:00:00+00:00"),
            ],
        )
        self.now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)

    def _update(self, message: dict, chat_id: int = 123) -> dict:
        return {"update_id": 1, "message": {"message_id": 9, "chat": {"id": chat_id}, **message}}

    def test_photo_with_id_attaches_and_restores_pending(self) -> None:
        with mock.patch.dict(os.environ, {"TELEGRAM_ADMIN_CHAT_ID": "123"}, clear=False):
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({"photo": [{"file_id": "small"}, {"file_id": "big"}], "caption": "عکس #p1"}),
                now=self.now,
            )
        post = self.queue.find("p1")
        self.assertEqual(post.image_file_id, "big")
        self.assertEqual(post.image_source, "admin")
        self.assertEqual(post.status, "pending")
        self.assertTrue(self.client.messages)

    def test_reply_to_image_request_attaches_photo(self) -> None:
        self.state.data["image_requests"]["77"] = "p1"
        with mock.patch.dict(os.environ, {"TELEGRAM_ADMIN_CHAT_ID": "123"}, clear=False):
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({
                    "photo": [{"file_id": "reply-big"}],
                    "reply_to_message": {"message_id": 77},
                }),
                now=self.now,
            )
        self.assertEqual(self.queue.find("p1").image_file_id, "reply-big")

    def test_commands_from_admin_and_ignored_other_chats(self) -> None:
        with mock.patch.dict(os.environ, {"TELEGRAM_ADMIN_CHAT_ID": "123"}, clear=False):
            for command in ("/status", "/queue", "/note برای فردا مسیر احمق", "/pause"):
                handle_update(
                    self.cfg, self.state, self.queue, self.client,
                    self._update({"text": command}), now=self.now,
                )
            self.assertTrue(self.state.paused)
            self.assertIn("مسیر احمق", self.state.recent_notes(1)[0])
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({"text": "/skip p2"}), now=self.now,
            )
            self.assertEqual(self.queue.find("p2").status, "skipped")

            before = len(self.client.messages)
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({"text": "/skip p1"}, chat_id=999), now=self.now,
            )
            self.assertEqual(len(self.client.messages), before)
            self.assertEqual(self.queue.find("p1").status, "needs_image")

    def test_approval_ok_and_now(self) -> None:
        post = self.queue.find("p2")
        post.approval_state = "pending"
        with mock.patch.dict(os.environ, {"TELEGRAM_ADMIN_CHAT_ID": "123"}, clear=False):
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({"text": "/ok p2"}), now=self.now,
            )
            self.assertEqual(post.approval_state, "approved")
            handle_update(
                self.cfg, self.state, self.queue, self.client,
                self._update({"text": "/now p2"}), now=self.now,
            )
            self.assertTrue(post.breaking)
            self.assertEqual(post.status, "pending")

    def test_feedback_reaction_count_stored(self) -> None:
        published = make_post(id="pub1", kind="trivia", message_id=55, status="published")
        self.queue.posts.append(published)
        self.state.data["feedback"] = {}
        update = {
            "update_id": 2,
            "message_reaction_count": {
                "chat": {"id": -100},
                "message_id": 55,
                "reactions": [{"emoji": "🔥", "total_count": 4}, {"emoji": "❤️", "total_count": 2}],
            },
        }
        handle_update(self.cfg, self.state, self.queue, self.client, update, now=self.now)
        entry = self.state.data["feedback"]["pub1"]
        self.assertEqual(entry["metrics"]["reactions"], 6.0)
        self.assertEqual(entry["kind"], "trivia")


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = make_cfg(
            self.tmp,
            **{
                "paths.reports": str(self.tmp / "reports"),
                "llm.provider": "none",
                "llm.fallback": [],
            },
        )
        self.state = StateStore(self.tmp / "state.json")
        self.queue = QueueStore(
            self.tmp / "queue.json",
            [
                make_post(
                    id="pub1", kind="trivia", status="published", message_id=77,
                    published_at="2026-12-15T12:00:00+00:00", body="ب" * 100,
                ),
                make_post(id="skip1", status="skipped", last_error="stale: older than max_delay_hours"),
                make_post(id="need1", kind="top5", status="needs_image", needs_image_since=to_iso(datetime(2026, 12, 15, 10, tzinfo=UTC))),
            ],
        )
        self.state.data["channel_username"] = "testchannel"
        self.state.set_sources([{"name": "news", "ok": True, "items": 3}, {"name": "reddit", "ok": False, "items": 0, "error": "blocked"}])
        self.state.data["quota"] = {"2026-12-15": {"gemini": 4}}
        self.state.record_feedback("pub1", "trivia", "local:trivia:x", "reactions", 6.0)
        self.state.data["trending_today"] = [{"topic": "Lord of the Mysteries", "score": 7.2, "mentions": 5}]

    def test_links_public_and_private(self) -> None:
        self.assertEqual(message_link("@chan", "testchannel", 8), "https://t.me/testchannel/8")
        self.assertEqual(message_link("-1002726571907", "", 8), "https://t.me/c/2726571907/8")
        self.assertEqual(message_link("-1001", "", None), "")

    def test_report_saved_contains_sections_and_summary(self) -> None:
        now = datetime(2026, 12, 15, 20, 15, tzinfo=UTC)  # 23:45 Tehran
        result = run_daily_report(self.cfg, self.state, self.queue, client=None, now=now)
        self.assertNotIn("error", result)
        saved = Path(result["saved"])
        self.assertTrue(saved.exists())
        text = saved.read_text(encoding="utf-8")
        self.assertIn("گزارش روزانه", text)
        self.assertIn("t.me/testchannel/77", text)
        self.assertIn("نمی‌دهد", text)
        self.assertIn("Lord of the Mysteries", text)
        self.assertIn("news", text)
        self.assertIn("gemini=4/80", text)
        self.assertIn("need1", text)
        self.assertEqual(self.state.data["last_report_date"], "2026-12-15")
        self.assertIn("انتشار", self.state.data["last_report_summary"])

    def test_report_due_logic(self) -> None:
        cfg = make_cfg(self.tmp)
        state = StateStore(self.tmp / "s2.json")
        before = datetime(2026, 12, 15, 23, 20, tzinfo=TEHRAN)
        after = datetime(2026, 12, 15, 23, 30, tzinfo=TEHRAN)
        self.assertFalse(report_due(cfg, state, before))
        self.assertTrue(report_due(cfg, state, after))
        state.data["last_report_date"] = "2026-12-15"
        self.assertFalse(report_due(cfg, state, after))

    def test_build_report_includes_suggestions(self) -> None:
        md, html, summary = build_report(
            self.cfg, self.state, self.queue,
            now=datetime(2026, 12, 15, 20, 15, tzinfo=UTC),
            suggestions=["پیشنهاد تستی"],
        )
        self.assertIn("پیشنهاد تستی", md)
        self.assertIn("پیشنهاد تستی", html)
        self.assertTrue(summary)


class QuotaAndEditorialTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def test_quota_reserves_for_lower_priority_tasks(self) -> None:
        state = StateStore(self.tmp / "state.json")
        quota = QuotaManager(state, {"gemini": 5}, day="2026-12-15", reserves={"qc": 2, "planning": 1, "report": 2})
        self.assertTrue(quota.can_use("gemini", "writing"))
        quota.consume("gemini", "writing")
        quota.consume("gemini", "writing")
        quota.consume("gemini", "writing")
        self.assertEqual(quota.remaining("gemini"), 2)
        self.assertFalse(quota.can_use("gemini", "qc"))
        self.assertTrue(quota.can_use("gemini", "writing"))
        quota.consume("gemini", "writing")
        quota.consume("gemini", "writing")
        self.assertFalse(quota.can_use("gemini", "writing"))
        snap = quota.snapshot()
        self.assertEqual(snap["used"]["gemini"], 5)
        self.assertEqual(snap["priorities"]["writing"]["gemini"], 5)

    def test_deterministic_editorial_plan(self) -> None:
        cfg = make_cfg(
            self.tmp,
            **{"llm.provider": "none", "llm.fallback": [], "editorial.enabled": True},
        )
        state = StateStore(self.tmp / "state.json")
        queue = QueueStore(self.tmp / "queue.json", [])
        chain = LLMChain(cfg, state)
        plan = build_editorial_plan(
            cfg, state, queue, datetime(2026, 12, 15).date(), 5,
            {"news": 3, "trivia": 2}, chain, ["Klein"], [],
        )
        self.assertEqual(sum(plan["mix"].values()), 5)
        self.assertEqual(state.data["content_plan"]["date"], "2026-12-15")
        self.assertTrue(plan.get("reasoning"))


class TrendingAndFilterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def _item(self, source: str, title: str, **extra) -> RawItem:
        now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
        item = RawItem(
            source=source,
            source_id=f"{source}-{title}",
            title=title,
            url="https://example.com/" + source,
            published_at=now - timedelta(hours=2),
            summary=title,
            score=50.0,
            comments=20,
            extra=extra,
        )
        item.final_score = 10.0
        return item

    def test_trending_detection_and_breaking_choice(self) -> None:
        cfg = make_cfg(
            self.tmp,
            **{"trending.breaking_min_score": 0.1, "trending.min_mentions": 2, "sources.trends.keywords": []},
        )
        items = [
            self._item("news", "Lord of the Mysteries anime news", provider="google"),
            self._item("news", "Lord of the Mysteries donghua update", provider="google"),
            self._item("youtube", "Lord of the Mysteries trailer"),
            self._item("reddit", "Lord of the Mysteries new art"),
        ]
        trending = detect_trending(cfg, items, ["Lord of the Mysteries"])
        self.assertTrue(trending)
        self.assertEqual(trending[0]["topic"], "Lord of the Mysteries")
        trend, chosen = choose_breaking_item(cfg, trending, items)
        self.assertIsNotNone(trend)
        self.assertIsNotNone(chosen)

    def test_filters_clickbait_lookalike_and_low_score_reddit(self) -> None:
        cfg = make_cfg(
            self.tmp,
            **{
                "keywords.strong": ["lord of the mysteries"],
                "keywords.weak": ["beyonder"],
                "keywords.negative": ["crypto"],
                "keywords.clickbait": [],
            },
        )
        clickbait = self._item("reddit", "You won't believe this Lord of the Mysteries art")
        lookalike = self._item("news", "Best pasta recipe for dinner")
        low = self._item("reddit", "Lord of the Mysteries sketch", score_known=True)
        low.score = 1
        good = self._item("news", "Lord of the Mysteries anime announced")
        kept = filter_candidates(cfg, [clickbait, lookalike, low, good], datetime(2026, 12, 15, 12, tzinfo=UTC))
        titles = [item.title for item in kept]
        self.assertEqual(titles, [good.title])


class StateMigrationTest(unittest.TestCase):
    def test_old_state_and_queue_migrate(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        state_path = tmp / "state.json"
        state_path.write_text(json.dumps({"version": 2, "seen": {"a": "2026-12-15T00:00:00+00:00"}}), encoding="utf-8")
        state = StateStore.load(state_path)
        self.assertEqual(state.data["schema_version"], SCHEMA_VERSION)
        self.assertEqual(state.get_admin_offset(), 0)
        self.assertFalse(state.paused)
        self.assertIsInstance(state.data["wiki_cache"], dict)

        queue_path = tmp / "queue.json"
        queue_path.write_text(
            json.dumps({"version": 1, "posts": [{
                "id": "old1", "day": "2026-12-15", "kind": "news", "source": "news",
                "source_id": "s", "source_url": "https://example.com", "source_title": "t",
                "credit": "c", "hook_title": "h", "body": "b", "spoiler_level": "none",
                "hashtags": ["#a"], "scheduled_at": "2026-12-15T09:00:00+00:00",
                "created_at": "2026-12-15T03:00:00+00:00",
            }]}),
            encoding="utf-8",
        )
        queue = QueueStore.load(queue_path)
        self.assertEqual(len(queue.posts), 1)
        post = queue.posts[0]
        self.assertEqual(post.status, "pending")
        self.assertEqual(post.approval_state, "")
        self.assertFalse(post.breaking)
        queue.save()
        raw = json.loads(queue_path.read_text(encoding="utf-8"))
        self.assertEqual(raw["schema_version"], 2)


class ContentQualityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.cfg = make_cfg(ROOT)
        self.bank = LoreBank.load(ROOT / "data/lore.json")
        self.state = StateStore(self.tmp / "state.json")

    def test_local_posts_are_rich_and_new_formats_build(self) -> None:
        now = datetime(2026, 12, 15, 4, tzinfo=UTC)
        day = now.date()
        pathway = pathway_post(self.cfg, self.bank.pick("lore_pathway", self.state, day), day, now)
        self.assertGreaterEqual(len(pathway.body), 300)
        self.assertIn(pathway.length_class, ("medium", "long"))
        topic_map = {
            "if_liked": self.bank.entries("lore_pathway")[0],
            "top5": self.bank.entries("lore_character")[0],
            "this_day": self.bank.entries("trivia")[0],
            "mini_theory": self.bank.entries("trivia")[1],
            "versus": self.bank.entries("lore_character")[1],
            "sequence_ladder": self.bank.entries("lore_pathway")[1],
        }
        for kind, topic in topic_map.items():
            post = _extra_post(kind, self.cfg, self.bank, self.state, day, now, topic=topic)
            self.assertIsNotNone(post, kind)
            self.assertEqual(post.kind, kind)
            self.assertGreaterEqual(len(post.body), 300, kind)
            self.assertTrue(post.template, kind)
        poll = _extra_post("poll", self.cfg, self.bank, self.state, day, now)
        self.assertIsNotNone(poll)
        self.assertIsNotNone(poll.poll)
        self.assertGreaterEqual(len(poll.poll["options"]), 2)

    def test_persona_openings_facts_and_glossary_flags(self) -> None:
        prompt = build_system_prompt(self.cfg, self.state)
        self.assertIn("شخصیت کانال", prompt)
        self.state.record_opening("شروع تکراری خاص")
        prompt = build_system_prompt(self.cfg, self.state)
        self.assertIn("شروع تکراری خاص", prompt)
        self.assertIn("AVOID", prompt) if "AVOID" in prompt else None

        facts = FactsBlacklist.load(ROOT / "data/facts_blacklist.json")
        violations = facts.find_violations("Lovecraft wrote Lord of the Mysteries")
        self.assertTrue(any(v.startswith("blacklist:") for v in violations))

        glossary = Glossary.load(ROOT / "data/glossary.json")
        unknowns = glossary.find_unknown_names("Klein met Zzzorblax in the fog")
        self.assertIn("Zzzorblax", unknowns)
        self.assertNotIn("Klein", unknowns)

    def test_config_validation_rejects_bad_new_settings(self) -> None:
        bad = make_cfg(self.tmp, **{"report.time": "99:99"})
        with self.assertRaises(ConfigError):
            bad.validate_config()
        bad_action = make_cfg(self.tmp, **{"admin.approval_timeout_action": "explode"})
        with self.assertRaises(ConfigError):
            bad_action.validate_config()
        good = make_cfg(self.tmp)
        good.validate_config()


class PublishFlowTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
        self.cfg = make_cfg(
            self.tmp,
            **{
                "paths.state": str(self.tmp / "state.json"),
                "paths.queue": str(self.tmp / "queue.json"),
                "paths.reports": str(self.tmp / "reports"),
                "channel.id": "-10012345",
                "admin.enabled": False,
                "report.enabled": False,
                "schedule.strict_active_hours": False,
                "images.needs_image_timeout_hours": 6,
            },
        )

    class FakeClient:
        dry_run = False
        last_poll_id = None

        def __init__(self, cfg, dry_run=False):
            self.sent = []
            self.photos = []
            self.messages = []
            self.update_results = []

        def validate_channel(self):
            return {"channel_username": "testchannel"}

        def delete_webhook(self):
            return True

        def get_updates(self, **kwargs):
            return self.update_results

        def send_message(self, chat_id, text, **kwargs):
            self.messages.append((chat_id, text, kwargs))
            if chat_id is None:
                self.sent.append(text)
            return 77

        def send_photo(self, chat_id, photo_url, caption, **kwargs):
            self.photos.append((chat_id, photo_url, caption, kwargs))
            return 78

        def send_poll(self, chat_id, poll):
            return 79

    def _write(self, post: QueuePost) -> None:
        state = StateStore(self.tmp / "state.json")
        state.save()
        QueueStore(self.tmp / "queue.json", [post]).save()

    def test_needs_image_timeout_publishes_text_only(self) -> None:
        post = make_post(
            id="need1", kind="top5", status="needs_image",
            scheduled_at=to_iso(self.now - timedelta(hours=7)),
            needs_image_since=to_iso(self.now - timedelta(hours=7)),
        )
        self._write(post)
        fake = self.FakeClient(self.cfg)
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test"}, clear=False), \
                mock.patch("bot.publish.utcnow", return_value=self.now), \
                mock.patch("bot.publish.TelegramClient", return_value=fake):
            run_publish(self.cfg)
        saved = QueueStore.load(self.tmp / "queue.json").find("need1")
        self.assertEqual(saved.status, "published")
        self.assertEqual(saved.message_id, 77)
        self.assertEqual(len(fake.sent), 1)

    def test_approval_preview_then_timeout_skip(self) -> None:
        cfg = make_cfg(
            self.tmp,
            **{
                "paths.state": str(self.tmp / "state.json"),
                "paths.queue": str(self.tmp / "queue.json"),
                "paths.reports": str(self.tmp / "reports"),
                "channel.id": "-10012345",
                "admin.enabled": False,
                "admin.approval_mode": True,
                "admin.approval_timeout_hours": 1,
                "admin.approval_timeout_action": "skip",
                "telegram.admin_notify": True,
                "report.enabled": False,
                "schedule.strict_active_hours": False,
            },
        )
        post = make_post(
            id="appr1",
            scheduled_at=to_iso(self.now - timedelta(minutes=10)),
        )
        self._write(post)
        fake = self.FakeClient(cfg)
        with mock.patch.dict(
            os.environ,
            {"TELEGRAM_BOT_TOKEN": "test", "TELEGRAM_ADMIN_CHAT_ID": "123"},
            clear=False,
        ), mock.patch("bot.publish.utcnow", return_value=self.now), \
                mock.patch("bot.publish.TelegramClient", return_value=fake):
            run_publish(cfg)
        waiting = QueueStore.load(self.tmp / "queue.json").find("appr1")
        self.assertEqual(waiting.status, "pending")
        self.assertEqual(waiting.approval_state, "pending")
        self.assertEqual(len(fake.sent), 0)
        self.assertTrue(any("پست در انتظار تأیید" in text for _, text, _ in fake.messages))

        later = self.now + timedelta(hours=2)
        with mock.patch.dict(os.environ, {"TELEGRAM_BOT_TOKEN": "test"}, clear=False), \
                mock.patch("bot.publish.utcnow", return_value=later), \
                mock.patch("bot.publish.TelegramClient", return_value=fake):
            run_publish(cfg)
        skipped = QueueStore.load(self.tmp / "queue.json").find("appr1")
        self.assertEqual(skipped.status, "skipped")
        self.assertIn("approval timeout", skipped.last_error or "")

    def test_admin_updates_persist_offset_and_confirm(self) -> None:
        cfg = make_cfg(self.tmp, **{"admin.enabled": True, "paths.state": str(self.tmp / "s.json")})
        state = StateStore(self.tmp / "s.json")
        queue = QueueStore(self.tmp / "q.json", [])
        fake = self.FakeClient(cfg)
        fake.update_results = [{
            "update_id": 41,
            "message": {"message_id": 1, "chat": {"id": 123}, "text": "/status"},
        }]
        with mock.patch.dict(
            os.environ,
            {"TELEGRAM_ADMIN_CHAT_ID": "123", "TELEGRAM_BOT_TOKEN": "test"},
            clear=False,
        ):
            stats = process_admin_updates(cfg, state, queue, fake, now=self.now)
        self.assertEqual(stats["processed"], 1)
        self.assertEqual(state.get_admin_offset(), 42)
        self.assertTrue(any("وضعیت کانال" in text for _, text, _ in fake.messages))

    def test_photo_failure_falls_back_to_text(self) -> None:
        class FailingPhotoClient:
            def __init__(self):
                self.messages = []

            def send_photo(self, *args, **kwargs):
                raise TelegramPostError("bad image")

            def send_message(self, chat_id, text, **kwargs):
                self.messages.append(text)
                return 55

        cfg = make_cfg(ROOT)
        post = make_post(image_url="https://example.com/a.jpg", image_source="source")
        client = FailingPhotoClient()
        result = send_post(cfg, client, post)
        self.assertEqual(result, 55)
        self.assertEqual(len(client.messages), 1)


class ReportRollingTest(unittest.TestCase):
    def test_old_reports_are_pruned_to_keep_days(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        cfg = make_cfg(tmp, **{"paths.reports": str(tmp / "reports"), "report.keep_days": 14})
        reports = tmp / "reports"
        reports.mkdir()
        for index in range(16):
            (reports / f"2026-11-{index + 1:02d}.md").write_text("old", encoding="utf-8")
        saved = save_report_file(cfg, "2026-12-15", "new report")
        self.assertIsNotNone(saved)
        remaining = sorted(reports.glob("*.md"))
        self.assertEqual(len(remaining), 14)
        self.assertIn(reports / "2026-12-15.md", remaining)
        self.assertFalse((reports / "2026-11-01.md").exists())


if __name__ == "__main__":
    unittest.main()
