"""Unit tests for Drop 2: briefings, active context, sentinel alerts, and workspace routines."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import patch

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.brain.scheduler import Scheduler
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.tools.awareness import build_daily_briefing, get_active_desktop_context
from luna_core.tools.routines import execute_routine, list_all_routines


class TestDrop2AwarenessAndRoutines(unittest.TestCase):
    def _make_ctx(self, tmp: str) -> tuple[AppContext, list[tuple[str, str]]]:
        messages: list[tuple[str, str]] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        cfg.apply({"user_name": "Rizve", "home_city": "Dhaka", "sentinel_enabled": True})
        callbacks = UICallbacks(
            append_message=lambda role, text: messages.append((role, text)),
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages

    def test_get_active_desktop_context(self):
        info = get_active_desktop_context()
        self.assertIn("session", info)
        self.assertIn("desktop", info)
        self.assertIsInstance(info["running_apps"], list)

    def test_build_daily_briefing(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            ctx.stores.tasks.add("Ship Luna v3")
            ctx.stores.reminders.add("Stand up meeting")

            with patch(
                "luna_core.tools.awareness.fetch_weather",
                return_value="The current temperature in Dhaka is 27°C with clear sky.",
            ):
                with patch(
                    "luna_core.tools.awareness.collect_system_stats",
                    return_value={"battery_percent": 72, "battery_status": "Discharging", "ram_percent": 44.0},
                ):
                    brief = build_daily_briefing(ctx, include_weather=True)

            summary = brief["summary"]
            self.assertIn("Rizve", summary)
            self.assertIn("Dhaka", summary)
            self.assertIn("Ship Luna v3", summary)
            self.assertIn("Stand up meeting", summary)
            self.assertIn("72%", summary)
            self.assertIn("44.0%", summary)

    def test_sentinel_battery_and_ram_hysteresis(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)
            sched = Scheduler(ctx)

            with patch.object(sched, "_send_desktop_notification") as mock_notify:
                # 1. Low battery fires once
                alerts1 = sched.check_sentinel(
                    now_mono=100.0,
                    stats={"battery_percent": 18, "battery_status": "Discharging", "ram_percent": 50.0},
                )
                self.assertEqual(len(alerts1), 1)
                self.assertIn("18%", alerts1[0])

                # 2. Suppressed within cooldown
                alerts2 = sched.check_sentinel(
                    now_mono=200.0,
                    stats={"battery_percent": 17, "battery_status": "Discharging", "ram_percent": 50.0},
                )
                self.assertEqual(alerts2, [])

                # 3. Reset when charging, then fires again on discharging
                sched.check_sentinel(
                    now_mono=250.0,
                    stats={"battery_percent": 20, "battery_status": "Charging", "ram_percent": 50.0},
                )
                alerts3 = sched.check_sentinel(
                    now_mono=300.0,
                    stats={"battery_percent": 15, "battery_status": "Discharging", "ram_percent": 93.0},
                )
                self.assertEqual(len(alerts3), 2)
                self.assertTrue(any("15%" in a for a in alerts3))
                self.assertTrue(any("93%" in a for a in alerts3))
                self.assertEqual(mock_notify.call_count, 3)

                # 4. Disabled sentinel produces no alerts
                ctx.config.apply({"sentinel_enabled": False})
                self.assertEqual(
                    sched.check_sentinel(
                        now_mono=2000.0,
                        stats={"battery_percent": 5, "battery_status": "Discharging", "ram_percent": 99.0},
                    ),
                    [],
                )
            self.assertEqual(len(messages), 3)

    def test_builtin_and_custom_routines(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            ctx.stores.tasks.add("Fix bug")

            # Coding routine
            with patch(
                "luna_core.tools.routines.launch_app_by_query",
                side_effect=lambda name, callbacks=None: (True, name),
            ) as mock_launch:
                res_code = execute_routine("coding", ctx)
            self.assertTrue(res_code["ok"])
            self.assertEqual(mock_launch.call_count, 2)
            self.assertIn("Fix bug", res_code["summary"])

            # Focus routine
            with patch("luna_core.tools.routines.run_volume_action", return_value={"ok": True}) as mock_vol:
                res_focus = execute_routine("focus mode", ctx)
            self.assertTrue(res_focus["ok"])
            mock_vol.assert_called_once_with("mute")
            self.assertEqual(ctx.stores.reminders.upcoming_count(), 1)

            # Night routine
            with patch("luna_core.tools.routines.run_volume_action", return_value={"ok": True}) as mock_vol:
                with patch("luna_core.tools.routines.run_brightness_action", return_value={"ok": True}):
                    res_night = execute_routine("night", ctx)
            self.assertTrue(res_night["ok"])
            mock_vol.assert_called_once_with("set", level=30)

            # Save + list + execute custom routine via tools
            save_res = ctx.registry.execute(
                "save_routine",
                {
                    "name": "streaming",
                    "description": "Set up stream",
                    "apps": ["OBS Studio"],
                    "volume": 65,
                    "message": "Going live setup ready.",
                },
            )
            self.assertTrue(save_res["ok"])
            names = [r["name"] for r in list_all_routines(ctx.config.routines_path)]
            self.assertIn("streaming", names)
            with patch(
                "luna_core.tools.routines.launch_app_by_query",
                return_value=(True, "OBS Studio"),
            ):
                with patch("luna_core.tools.routines.run_volume_action", return_value={"ok": True}):
                    res_custom = ctx.registry.execute("run_routine", {"name": "streaming"})
            self.assertTrue(res_custom["result"]["ok"])
            self.assertIn("OBS Studio", res_custom["result"]["summary"])

    def test_local_nlu_briefing_and_routines(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            with patch(
                "luna_core.tools.awareness.fetch_weather",
                return_value="Clear 26°C in Dhaka.",
            ):
                handled, reply = eng.try_handle("brief me", ctx)
            self.assertTrue(handled)
            self.assertIn("Rizve", reply)

            with patch("luna_core.tools.routines.launch_app_by_query", return_value=(True, "VS Code")):
                handled, reply = eng.try_handle("coding mode", ctx)
            self.assertTrue(handled)
            self.assertIn("Coding mode", reply)

            with patch("luna_core.tools.routines.run_volume_action", return_value={"ok": True}):
                handled, reply = eng.try_handle("focus mode", ctx)
            self.assertTrue(handled)
            self.assertIn("Focus mode", reply)

            with patch("luna_core.tools.routines.run_volume_action", return_value={"ok": True}):
                with patch("luna_core.tools.routines.run_brightness_action", return_value={"ok": True}):
                    handled, reply = eng.try_handle("night mode", ctx)
            self.assertTrue(handled)
            self.assertIn("Night mode", reply)


if __name__ == "__main__":
    unittest.main()
