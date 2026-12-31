"""Unit tests for natural human command normalization, brightness, substring safety, and STT pause tuning."""

from __future__ import annotations

import inspect
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from luna_core.brain.agent import LunaAgent
from luna_core.brain.local_nlu import normalize_human_command
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.services.stt import VoiceService
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools


class TestHumanCommands(unittest.TestCase):
    def _make_ctx(self, tmp: str) -> tuple[AppContext, list[tuple[str, str]]]:
        messages: list[tuple[str, str]] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        cfg.apply({"gemini_api_key": "", "llm_provider": "gemini", "speak_chat_replies": False})
        callbacks = UICallbacks(append_message=lambda role, text: messages.append((role, text)))
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages

    def test_normalize_human_command(self):
        self.assertEqual(
            normalize_human_command("Hey Luna, can you open YouTube for me?"),
            "open YouTube",
        )
        self.assertEqual(
            normalize_human_command("Could you please remind me in 10 minutes to drink water thanks"),
            "remind me in 10 minutes to drink water",
        )
        self.assertEqual(
            normalize_human_command("tell me about xHamster"),
            "tell me about xHamster",
        )
        self.assertEqual(normalize_human_command("thanks"), "thanks")
        self.assertEqual(normalize_human_command("ok"), "ok")
        self.assertEqual(normalize_human_command("ok good bye"), "good bye")

    def test_local_nlu_natural_commands_volume_brightness_weather_traits(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            with patch(
                "luna_core.brain.local_nlu.run_volume_action",
                return_value={"ok": True},
            ) as mock_vol:
                handled, _ = eng.try_handle("hey luna can you turn off the volume please", ctx)
                self.assertTrue(handled)
                mock_vol.assert_called_with("mute")

                handled, _ = eng.try_handle("turn on the volume", ctx)
                self.assertTrue(handled)
                mock_vol.assert_called_with("unmute")

            with patch(
                "luna_core.brain.local_nlu.run_brightness_action",
                return_value={"ok": True, "brightness_percent": 70},
            ) as mock_bri:
                handled, reply = eng.try_handle("increase the brightness level", ctx)
                self.assertTrue(handled)
                mock_bri.assert_called_with("up", step=10)
                self.assertIn("bright", reply.lower())

                handled, reply = eng.try_handle("set brightness to 70%", ctx)
                self.assertTrue(handled)
                mock_bri.assert_called_with("set", level=70)
                self.assertIn("70%", reply)

            with patch(
                "luna_core.brain.local_nlu.fetch_weather",
                return_value="Warm in Dhaka.",
            ) as mock_wx:
                handled, reply = eng.try_handle("weather of Dhaka", ctx)
                self.assertTrue(handled)
                mock_wx.assert_called_once_with("Dhaka", ctx.config.weather_api_key)
                self.assertEqual(reply, "Warm in Dhaka.")

            handled, _ = eng.try_handle("top speed", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.speech_speed, 1.50)

            before_h = ctx.config.humor_level
            handled, _ = eng.try_handle("be funnier", ctx)
            self.assertTrue(handled)
            self.assertGreater(ctx.config.humor_level, before_h)

            handled, _ = eng.try_handle("be serious", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.humor_level, 15)

            handled, _ = eng.try_handle("can you remind me in 10 minutes to drink water", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.stores.reminders.all()[0]["text"], "drink water")

            ctx.stores.tasks.add("buy milk")
            handled, _ = eng.try_handle("I finished buy milk", ctx)
            self.assertTrue(handled)
            self.assertTrue(ctx.stores.tasks.all()[0]["done"])

            handled, _ = eng.try_handle("note that I love tea", ctx)
            self.assertTrue(handled)
            self.assertIn("I love tea", ctx.stores.memories.all()[0]["text"])

    def test_substring_traps_and_natural_fast_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)

            # Should NOT suspend laptop or exit Luna on ordinary sentences
            with patch.object(ctx.agent, "ask_llm", return_value="Hope you rest well.") as mock_llm:
                keep = ctx.agent.handle_input("I couldn't sleep last night", from_voice=False)
                self.assertTrue(keep)
                self.assertIsNone(ctx.agent.pending_confirmation)
                mock_llm.assert_called_once()

            with patch.object(ctx.agent, "ask_llm", return_value="Press Esc then :q!") as mock_llm:
                keep = ctx.agent.handle_input("how do I exit vim", from_voice=False)
                self.assertTrue(keep)
                mock_llm.assert_called_once()

            # "go to sleep" stops Voice Chat cleanly instead of suspending the laptop
            keep = ctx.agent.handle_input("go to sleep", from_voice=False)
            self.assertFalse(keep)
            self.assertIsNone(ctx.agent.pending_confirmation)

            # Explicit laptop sleep DOES ask for confirmation
            keep = ctx.agent.handle_input("put the laptop to sleep", from_voice=False)
            self.assertTrue(keep)
            self.assertEqual(ctx.agent.pending_system_action, "sleep")
            ctx.agent._pending_confirmation = None

            # Polite wrapper around opening YouTube opens YouTube directly
            with patch("luna_core.tools.media.webbrowser.open") as mock_open:
                ctx.agent.handle_input("hey luna can you open youtube for me", from_voice=False)
                mock_open.assert_called_once_with("https://www.youtube.com")

            # Natural fast-path phrases
            ctx.agent.handle_input("do you have the time?", from_voice=False)
            self.assertIn("current time", messages[-1][1].lower())

            ctx.agent.handle_input("what day is today?", from_voice=False)
            self.assertIn("today's date", messages[-1][1].lower())

            with patch("luna_core.tools.media.get_joke", return_value="Why did the cat sit on the computer?"):
                ctx.agent.handle_input("make me laugh", from_voice=False)
                self.assertIn("cat sit on the computer", messages[-1][1])

            self.assertFalse(ctx.agent.handle_input("ok good bye", from_voice=False))

    def test_stt_pause_threshold_defaults(self):
        sig = inspect.signature(VoiceService.listen)
        self.assertEqual(sig.parameters["phrase_limit"].default, 12)
        self.assertEqual(sig.parameters["pause_threshold"].default, 0.95)

        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            voice = VoiceService(ctx)
            with patch.object(voice, "listen", return_value="yes") as mock_listen:
                self.assertEqual(voice.listen_confirmation(), "yes")
                self.assertEqual(mock_listen.call_args.kwargs["pause_threshold"], 0.5)

    def test_local_nlu_create_file_folder_and_generic_follow_up(self):
        from pathlib import Path
        from luna_core.tools import files as files_mod

        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp) / "home"
            fake_home.mkdir()
            ctx, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            orig_create_file = files_mod.create_local_file
            orig_create_folder = files_mod.create_local_folder

            def _cf(*args, **kwargs):
                kwargs.setdefault("base_home", fake_home)
                return orig_create_file(*args, **kwargs)

            def _cd(*args, **kwargs):
                kwargs.setdefault("base_home", fake_home)
                return orig_create_folder(*args, **kwargs)

            with (
                patch("luna_core.brain.local_nlu.create_local_file", side_effect=_cf),
                patch("luna_core.brain.local_nlu.create_local_folder", side_effect=_cd),
            ):
                handled, reply = eng.try_handle("create a file in downloads folder", ctx)
                self.assertTrue(handled)
                self.assertIn("new_file.txt", reply)
                self.assertTrue((fake_home / "Downloads" / "new_file.txt").is_file())
                self.assertEqual(Path(ctx.last_file_dir), (fake_home / "Downloads").resolve())
                self.assertEqual(ctx.last_file_kind, "file")

                handled, reply = eng.try_handle("create a new one", ctx)
                self.assertTrue(handled)
                self.assertIn("new_file_2.txt", reply)
                self.assertTrue((fake_home / "Downloads" / "new_file_2.txt").is_file())

                handled, reply = eng.try_handle("create a folder called Projects in downloads", ctx)
                self.assertTrue(handled)
                self.assertIn("Projects", reply)
                self.assertTrue((fake_home / "Downloads" / "Projects").is_dir())
                self.assertEqual(ctx.last_file_kind, "folder")

                handled, reply = eng.try_handle("create another folder", ctx)
                self.assertTrue(handled)
                self.assertIn("New Folder", reply)
                self.assertTrue((fake_home / "Downloads" / "New Folder").is_dir())

                handled, reply = eng.try_handle("create a new one", ctx)
                self.assertTrue(handled)
                self.assertIn("New Folder 2", reply)
                self.assertTrue((fake_home / "Downloads" / "New Folder 2").is_dir())

                # Rich content creation hands off to LLM
                handled, _ = eng.try_handle(
                    "create a file called hi.py in downloads with print hello", ctx
                )
                self.assertFalse(handled)

    def test_voice_chat_records_multi_turn_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            ctx.config.apply({"gemini_api_key": "test-key", "speak_chat_replies": False})

            with patch.object(ctx.agent, "ask_llm", return_value="Created notes.txt in Downloads."):
                ctx.agent.handle_input("create a file in downloads", from_voice=True)

            history = ctx.stores.chat.all()
            self.assertGreaterEqual(len(history), 2)
            self.assertEqual(history[0]["role"], "user")
            self.assertIn("downloads", history[0]["text"].lower())
            self.assertEqual(history[-1]["role"], "luna")

            contents = ctx.agent._build_contents("what did I just ask?")
            flat = " ".join(
                p.get("text", "") for turn in contents for p in turn.get("parts", [])
            ).lower()
            self.assertIn("downloads", flat)
            self.assertIn("what did i just ask", flat)

    def test_log_discovered_aliases_and_stt_energy_clamp(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            handled, _ = eng.try_handle("set human level to 0", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.humor_level, 0)

            handled, _ = eng.try_handle("set humour level to 95%", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.humor_level, 95)

            handled, reply = eng.try_handle("tell me the battery", ctx)
            self.assertTrue(handled)
            self.assertIn("systems", reply.lower())

            # Verify STT disables dynamic_energy_threshold and clamps extreme ambient calibration
            voice = VoiceService(ctx)
            fake_rec = MagicMock()
            fake_rec.energy_threshold = 5000.0
            fake_rec.adjust_for_ambient_noise.side_effect = lambda src, duration=0.35: setattr(
                fake_rec, "energy_threshold", 5000.0
            )
            fake_rec.listen.side_effect = TimeoutError()
            fake_mic = MagicMock()
            fake_mic.__enter__.return_value = object()
            fake_mic.__exit__.return_value = False

            import speech_recognition as sr

            fake_rec.listen.side_effect = sr.WaitTimeoutError()
            with (
                patch("luna_core.services.stt.sr.Recognizer", return_value=fake_rec),
                patch("luna_core.services.stt.sr.Microphone", return_value=fake_mic),
            ):
                voice.listen(timeout=1)

            self.assertFalse(fake_rec.dynamic_energy_threshold)
            self.assertEqual(voice._calibrated_energy, 650.0)
            self.assertEqual(fake_rec.energy_threshold, 650.0)


if __name__ == "__main__":
    unittest.main()
