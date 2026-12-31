"""Unit tests for Part 1 zero-API local stack (local NLU, Open-Meteo, keyless web, Ollama)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from luna_core.brain.agent import LunaAgent, list_ollama_models
from luna_core.brain.local_nlu import LocalIntentEngine
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.tools.apps import DesktopApp
from luna_core.tools.media import fetch_weather
from luna_core.tools.web import _duckduckgo_html_search, _unwrap_ddg_url, search_live_web_info


class _FakeResp:
    def __init__(self, status_code: int = 200, payload=None, text: str = "", headers=None, lines=None):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}
        self._lines = lines

    def json(self):
        return self._payload

    def iter_lines(self, decode_unicode: bool = True):
        _ = decode_unicode
        for line in self._lines or []:
            yield line


class TestLocalFirstStack(unittest.TestCase):
    def _make_ctx(self, tmp: str, **cfg_overrides) -> tuple[AppContext, list[tuple[str, str]], list[str]]:
        messages: list[tuple[str, str]] = []
        statuses: list[str] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        defaults = {
            "llm_provider": "ollama",
            "ollama_base_url": "http://localhost:11434",
            "ollama_model": "qwen2.5:3b",
            "ollama_vision_model": "moondream",
            "home_city": "Dhaka",
            "speak_chat_replies": False,
        }
        defaults.update(cfg_overrides)
        cfg.apply(defaults)
        callbacks = UICallbacks(
            append_message=lambda role, text: messages.append((role, text)),
            set_status=lambda text: statuses.append(text),
            get_clipboard=lambda: "clip hello",
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages, statuses

    def test_config_persists_part1_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(
                tmp,
                ollama_vision_model="qwen2.5vl:3b",
                fallback_to_gemini=True,
                local_nlu_enabled=False,
            )
            cfg2 = AppConfig(
                data_dir=ctx.config.data_dir,
                models_dir=ctx.config.models_dir,
                voices_dir=ctx.config.voices_dir,
                faces_dir=ctx.config.faces_dir,
                load_bootstrap=False,
            )
            self.assertEqual(cfg2.ollama_vision_model, "qwen2.5vl:3b")
            self.assertTrue(cfg2.fallback_to_gemini)
            self.assertFalse(cfg2.local_nlu_enabled)

    def test_local_nlu_handles_everyday_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            # Tasks CRUD
            handled, reply = eng.try_handle("add buy eggs to my tasks", ctx)
            self.assertTrue(handled)
            self.assertIn("buy eggs", reply.lower())
            self.assertEqual(ctx.stores.tasks.pending_count(), 1)

            handled, reply = eng.try_handle("list my tasks", ctx)
            self.assertTrue(handled)
            self.assertIn("buy eggs", reply.lower())

            handled, reply = eng.try_handle("mark buy eggs as done", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.stores.tasks.pending_count(), 0)

            # Reminder with relative duration
            handled, reply = eng.try_handle("remind me in 10 minutes to stretch", ctx)
            self.assertTrue(handled)
            self.assertIn("stretch", reply.lower())
            self.assertEqual(ctx.stores.reminders.upcoming_count(), 1)

            # Memory
            handled, reply = eng.try_handle("remember that I drink black coffee", ctx)
            self.assertTrue(handled)
            self.assertEqual(len(ctx.stores.memories.all()), 1)

            # Volume (mocked)
            with patch("luna_core.brain.local_nlu.run_volume_action", return_value={"ok": True}) as mock_vol:
                handled, reply = eng.try_handle("set volume to 45", ctx)
                self.assertTrue(handled)
                self.assertIn("45%", reply)
                mock_vol.assert_called_once_with("set", level=45)

                handled, _ = eng.try_handle("mute audio", ctx)
                self.assertTrue(handled)

            # System stats & clipboard
            handled, reply = eng.try_handle("check battery and ram", ctx)
            self.assertTrue(handled)
            self.assertIn("CPU cores", reply)

            handled, reply = eng.try_handle("read my clipboard", ctx)
            self.assertTrue(handled)
            self.assertIn("clip hello", reply)

            # Open app (mocked)
            sample = DesktopApp(name="Firefox", exec_cmd="firefox", desktop_id="firefox.desktop")
            with patch("luna_core.brain.local_nlu.find_app", return_value=sample):
                with patch("luna_core.brain.local_nlu.launch_app_by_query", return_value=(True, "Firefox")):
                    handled, reply = eng.try_handle("open firefox", ctx)
                    self.assertTrue(handled)
                    self.assertIn("Firefox", reply)

            # Weather (mocked Open-Meteo)
            with patch("luna_core.brain.local_nlu.fetch_weather", return_value="Sunny 25°C in Dhaka."):
                handled, reply = eng.try_handle("weather in Dhaka", ctx)
                self.assertTrue(handled)
                self.assertIn("Dhaka", reply)

    def test_local_nlu_skips_conversational_and_multi_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu
            for prompt in (
                "explain python decorators",
                "what time is it in tokyo",
                "tell me a short story about dragons",
                "remind me in 5 minutes to stretch and add buy milk to tasks",
                "open youtube",
                "open github.com",
            ):
                handled, _ = eng.try_handle(prompt, ctx)
                self.assertFalse(handled, f"Should not hijack prompt: {prompt}")

    def test_local_nlu_custom_user_dataset_banglish(self):
        with tempfile.TemporaryDirectory() as tmp:
            custom_path = os.path.join(tmp, "local_intents.json")
            with open(custom_path, "w", encoding="utf-8") as f:
                json.dump({"volume_up": ["aro jore dao", "gaan jore bajao"]}, f)
            eng = LocalIntentEngine(custom_path)
            intent, prob, _margin = eng.classifier.predict("aro jore dao")
            self.assertEqual(intent, "volume_up")
            self.assertGreater(prob, 0.5)

    def test_keyless_open_meteo_weather_and_fallback(self):
        geo_resp = _FakeResp(
            200,
            payload={"results": [{"name": "Dhaka", "latitude": 23.81, "longitude": 90.41}]},
        )
        wx_resp = _FakeResp(
            200,
            payload={
                "current": {
                    "temperature_2m": 28.5,
                    "apparent_temperature": 31.0,
                    "relative_humidity_2m": 65,
                    "weather_code": 2,
                }
            },
        )
        # Blank or placeholder key uses Open-Meteo directly
        with patch("luna_core.tools.media.requests.get", side_effect=[geo_resp, wx_resp]):
            report = fetch_weather("Dhaka", "")
        self.assertIn("Dhaka", report)
        self.assertIn("28.5°C", report)
        self.assertIn("partly cloudy", report)

        with patch("luna_core.tools.media.requests.get", side_effect=[geo_resp, wx_resp]):
            report2 = fetch_weather("Dhaka", "YOUR_OPENWEATHER_API_KEY_HERE")
        self.assertIn("28.5°C", report2)

        # OpenWeatherMap failure falls back to Open-Meteo
        owm_fail = _FakeResp(401, payload={"message": "Invalid API key"})
        with patch("luna_core.tools.media.requests.get", side_effect=[owm_fail, geo_resp, wx_resp]):
            report3 = fetch_weather("Dhaka", "real-looking-bad-key")
        self.assertIn("28.5°C", report3)

    def test_keyless_web_search_and_ddg_html_unwrap(self):
        ddg_html = (
            '<html><body>'
            '<div class="result">'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fpython.org%2F">Python Official</a>'
            '<a class="result__snippet">Welcome to Python.org!</a>'
            '</div></body></html>'
        )
        self.assertEqual(
            _unwrap_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fpython.org%2F"),
            "https://python.org/",
        )
        with patch("luna_core.tools.web.requests.get", return_value=_FakeResp(200, text=ddg_html)):
            results = _duckduckgo_html_search("python")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["url"], "https://python.org/")
        self.assertEqual(results[0]["title"], "Python Official")

        # In Ollama mode, search_live_web_info must NOT call Gemini even if gemini_api_key is set
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, llm_provider="ollama", gemini_api_key="backup-key")
            with patch("luna_core.tools.web.requests.post") as mock_post:
                with patch(
                    "luna_core.tools.web.requests.get",
                    side_effect=[
                        _FakeResp(200, payload={}),
                        _FakeResp(200, text=ddg_html),
                    ],
                ):
                    res = search_live_web_info(ctx, "python")
            mock_post.assert_not_called()
            self.assertTrue(res["ok"])
            self.assertEqual(res["sources"][0]["url"], "https://python.org/")

    def test_ollama_list_vision_streaming_and_gemini_backup(self):
        # list_ollama_models
        with patch(
            "luna_core.brain.agent.requests.get",
            return_value=_FakeResp(200, payload={"models": [{"name": "qwen2.5:3b"}, {"name": "moondream"}]}),
        ):
            ok, models = list_ollama_models("http://localhost:11434")
        self.assertTrue(ok)
        self.assertEqual(models, ["moondream", "qwen2.5:3b"])

        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, statuses = self._make_ctx(
                tmp,
                llm_provider="ollama",
                ollama_model="qwen2.5:3b",
                ollama_vision_model="moondream",
                gemini_api_key="backup-key",
                fallback_to_gemini=False,
            )

            # Streaming NDJSON + vision model selection
            stream_resp = _FakeResp(
                200,
                headers={"Content-Type": "application/x-ndjson"},
                lines=[
                    json.dumps({"message": {"role": "assistant", "content": "I see "}, "done": False}),
                    json.dumps({"message": {"role": "assistant", "content": "a cat."}, "done": True}),
                ],
            )
            imgs = [{"mime_type": "image/jpeg", "data": "QUJD"}]
            with patch("luna_core.brain.agent.requests.post", return_value=stream_resp) as mock_post:
                reply = ctx.agent.ask_ollama("What is this?", images=imgs)
            self.assertEqual(reply, "I see a cat.")
            self.assertEqual(mock_post.call_args.kwargs["json"]["model"], "moondream")
            self.assertIn("✦ Generating… ✦", statuses)

            # Backup disabled: does NOT call Gemini
            with patch(
                "luna_core.brain.agent.requests.post",
                side_effect=requests.exceptions.ConnectionError("refused"),
            ):
                with patch.object(ctx.agent, "ask_gemini") as mock_gem:
                    err = ctx.agent.ask_llm("hi")
            mock_gem.assert_not_called()
            self.assertIn("ollama", err.lower())

            # Backup enabled: falls back to Gemini when Ollama is unreachable
            ctx.config.apply({"fallback_to_gemini": True})
            with patch(
                "luna_core.brain.agent.requests.post",
                side_effect=requests.exceptions.ConnectionError("refused"),
            ):
                with patch.object(ctx.agent, "ask_gemini", return_value="Backup reply") as mock_gem:
                    res = ctx.agent.ask_llm("hi")
            mock_gem.assert_called_once()
            self.assertEqual(res, "Backup reply")


if __name__ == "__main__":
    unittest.main()
