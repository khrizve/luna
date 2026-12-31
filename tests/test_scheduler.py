"""Unit tests for the background reminder Scheduler."""

from __future__ import annotations

import datetime
import os
import tempfile
import unittest
from unittest.mock import patch

from luna_core.brain.scheduler import Scheduler
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores


class TestScheduler(unittest.TestCase):
    def test_tick_once_fires_due_reminders_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            messages: list[tuple[str, str]] = []
            refreshed = []

            cfg = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            stores = DataStores(cfg)
            callbacks = UICallbacks(
                append_message=lambda role, text: messages.append((role, text)),
                refresh_data=lambda: refreshed.append(True),
            )
            ctx = AppContext(cfg, stores, callbacks)
            scheduler = Scheduler(ctx)

            now = datetime.datetime(2026, 12, 31, 16, 0, 0)
            stores.reminders.add("Check build", due_at=(now - datetime.timedelta(minutes=1)).isoformat())
            stores.reminders.add("Dinner", due_at=(now + datetime.timedelta(hours=2)).isoformat())

            with patch.object(scheduler, "_send_desktop_notification") as mock_notify:
                fired_first = scheduler.tick_once(now=now)
                fired_second = scheduler.tick_once(now=now)

            self.assertEqual(len(fired_first), 1)
            self.assertEqual(fired_first[0]["text"], "Check build")
            self.assertEqual(fired_second, [])
            self.assertEqual(messages, [("system", "🔔 Reminder: Check build")])
            self.assertEqual(len(refreshed), 1)
            mock_notify.assert_called_once_with("Luna Reminder", "Check build")


if __name__ == "__main__":
    unittest.main()
