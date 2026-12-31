"""Unit tests for AppConfig and persistent JSON stores."""

from __future__ import annotations

import datetime
import os
import tempfile
import unittest

from luna_core.config import AppConfig
from luna_core.storage import ChatHistoryStore, MemoryStore, ReminderStore, TaskStore


class TestAppConfig(unittest.TestCase):
    def test_defaults_and_apply_clamping(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            self.assertEqual(cfg.theme, "amethyst")
            self.assertEqual(cfg.wake_word, "hey luna")
            self.assertEqual(cfg.chat_width, 480)
            self.assertTrue(cfg.speak_chat_replies)
            self.assertEqual(cfg.max_output_tokens, 2048)

            cfg.apply(
                {
                    "user_name": "Rizve",
                    "theme": "emerald",
                    "wake_word": "  OKAY LUNA  ",
                    "voice_idle_timeout": -10,
                    "chat_width": 1200,
                    "speak_chat_replies": False,
                    "max_output_tokens": 99999,
                    "gemini_model": "gemini-2.5-flash",
                    "invalid_theme_ignored": True,
                }
            )
            self.assertEqual(cfg.user_name, "Rizve")
            self.assertEqual(cfg.theme, "emerald")
            self.assertEqual(cfg.wake_word, "okay luna")
            self.assertEqual(cfg.voice_idle_timeout, 0)
            self.assertEqual(cfg.chat_width, 900)
            self.assertFalse(cfg.speak_chat_replies)
            self.assertEqual(cfg.max_output_tokens, 8192)
            self.assertEqual(cfg.gemini_model, "gemini-2.5-flash")

            cfg.apply({"max_output_tokens": 10})
            self.assertEqual(cfg.max_output_tokens, 256)

            # Invalid theme preserves current valid theme
            cfg.apply({"theme": "nonexistent"})
            self.assertEqual(cfg.theme, "emerald")

            # Reload from disk
            cfg2 = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            self.assertEqual(cfg2.user_name, "Rizve")
            self.assertEqual(cfg2.theme, "emerald")
            self.assertEqual(cfg2.wake_word, "okay luna")
            self.assertEqual(cfg2.chat_width, 900)
            self.assertFalse(cfg2.speak_chat_replies)
            self.assertEqual(cfg2.max_output_tokens, 256)
            self.assertEqual(cfg2.gemini_model, "gemini-2.5-flash")


class TestStores(unittest.TestCase):
    def test_chat_history_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ChatHistoryStore(os.path.join(tmp, "chat.json"), max_entries=3)
            self.assertEqual(store.all(), [])
            store.append("user", "hi")
            store.append("luna", "hello")
            store.append("user", "how are you")
            store.append("luna", "great")
            self.assertEqual(len(store.recent(2)), 2)
            self.assertEqual(store.count_today(), 4)
            # Reload respects max_entries saved on disk
            reloaded = ChatHistoryStore(os.path.join(tmp, "chat.json"), max_entries=3)
            self.assertEqual(len(reloaded.all()), 3)
            reloaded.clear()
            self.assertEqual(reloaded.all(), [])

    def test_memory_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(os.path.join(tmp, "memories.json"))
            m = store.add("Prefers Python over Java")
            self.assertEqual(store.recent_texts(), ["Prefers Python over Java"])
            self.assertTrue(store.update(m["id"], "Prefers Python and Rust"))
            self.assertEqual(store.recent_texts(), ["Prefers Python and Rust"])
            self.assertIsNotNone(store.find_duplicate("  prefers python and rust  "))
            self.assertIsNone(store.find_duplicate("likes java"))
            self.assertFalse(store.update("missing", "x"))
            store.add("Drinks green tea")
            removed = store.delete_by_query("green tea")
            self.assertIsNotNone(removed)
            self.assertEqual(removed["text"], "Drinks green tea")
            self.assertTrue(store.delete(m["id"]))
            self.assertEqual(store.all(), [])

    def test_task_store(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = TaskStore(os.path.join(tmp, "tasks.json"))
            t1 = store.add("Buy milk")
            store.add("Read book")
            self.assertEqual(store.pending_count(), 2)
            done = store.complete_by_query("milk")
            self.assertIsNotNone(done)
            self.assertEqual(done["id"], t1["id"])
            self.assertTrue(done["done"])
            self.assertEqual(store.pending_count(), 1)
            self.assertIsNone(store.complete_by_query("milk"))
            deleted = store.delete_by_query("read")
            self.assertIsNotNone(deleted)
            self.assertEqual(deleted["text"], "Read book")
            self.assertTrue(store.delete(t1["id"]))
            self.assertEqual(len(store.all()), 0)

    def test_reminder_store_due_and_notified(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ReminderStore(os.path.join(tmp, "reminders.json"))
            now = datetime.datetime(2026, 12, 31, 12, 0, 0)
            past = (now - datetime.timedelta(minutes=5)).isoformat()
            future = (now + datetime.timedelta(minutes=15)).isoformat()

            r_past = store.add("Take break", due_at=past)
            store.add("Later meeting", due_at=future)
            store.add("No timestamp reminder")

            self.assertEqual(store.upcoming_count(), 3)
            due = store.due_unnotified(now)
            self.assertEqual([d["id"] for d in due], [r_past["id"]])

            self.assertTrue(store.mark_notified(r_past["id"]))
            self.assertEqual(store.due_unnotified(now), [])

            self.assertTrue(store.set_done(r_past["id"], True))
            self.assertEqual(store.upcoming_count(), 2)

            completed = store.complete_by_query("later")
            self.assertIsNotNone(completed)
            self.assertTrue(completed["done"])
            self.assertTrue(completed["notified"])
            self.assertEqual(store.upcoming_count(), 1)

            deleted = store.delete_by_query("timestamp")
            self.assertIsNotNone(deleted)
            self.assertEqual(store.upcoming_count(), 0)


if __name__ == "__main__":
    unittest.main()
