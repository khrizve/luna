"""Unit tests for Drop 1: fluency normalization, streaming TTS, SSE/keep_alive, and trait dials."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.brain.speech_format import normalize_for_speech
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.services.tts import PiperTTSService
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools


class _StreamResp:
    def __init__(self, status_code: int, lines: list[str], content_type: str):
        self.status_code = status_code
        self._lines = lines
        self.headers = {"Content-Type": content_type}

    def iter_lines(self, decode_unicode: bool = True):
        _ = decode_unicode
        for line in self._lines:
            yield line


class TestFluencyAndTraits(unittest.TestCase):
    def _make_ctx(self, tmp: str, **cfg_overrides) -> tuple[AppContext, list, list]:
        messages: list[tuple[str, str]] = []
        emotions: list[str] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        defaults = {"gemini_api_key": "test-key", "speak_chat_replies": False}
        defaults.update(cfg_overrides)
        cfg.apply(defaults)
        callbacks = UICallbacks(
            append_message=lambda role, text: messages.append((role, text)),
            trigger_live2d_emotion=lambda e: emotions.append(e),
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages, emotions

    def test_normalize_for_speech(self):
        self.assertEqual(normalize_for_speech("28.5°C"), "28.5 degrees")
        self.assertEqual(normalize_for_speech("72°F"), "72 degrees Fahrenheit")
        self.assertEqual(normalize_for_speech("50%"), "50 percent")
        self.assertEqual(normalize_for_speech("7.2 GB"), "7.2 gigabytes")
        self.assertEqual(normalize_for_speech("512MB"), "512 megabytes")
        self.assertEqual(normalize_for_speech("7.2/15.0"), "7.2 out of 15.0")
        self.assertIn("https://example.com/1/2", normalize_for_speech("See https://example.com/1/2"))
        self.assertEqual(normalize_for_speech("CPU | RAM"), "CPU, RAM")

    def test_config_persists_and_clamps_traits(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, humor_level=150, directness_level=-10, speech_speed=2.5)
            self.assertEqual(ctx.config.humor_level, 100)
            self.assertEqual(ctx.config.directness_level, 0)
            self.assertEqual(ctx.config.speech_speed, 1.50)

            ctx.config.apply({"humor_level": 80, "directness_level": 65, "speech_speed": 1.15})
            reloaded = AppConfig(
                data_dir=ctx.config.data_dir,
                models_dir=ctx.config.models_dir,
                voices_dir=ctx.config.voices_dir,
                faces_dir=ctx.config.faces_dir,
                load_bootstrap=False,
            )
            self.assertEqual(reloaded.humor_level, 80)
            self.assertEqual(reloaded.directness_level, 65)
            self.assertEqual(reloaded.speech_speed, 1.15)

    def test_speech_stream_session_emotion_code_and_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            tts = PiperTTSService(ctx)
            created_wavs: list[str] = []
            emotions: list[str] = []

            def fake_synth(text: str, wav_file) -> None:
                _ = text
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b"\x00\x00" * 160)
                created_wavs.append(wav_file._file.name)

            fake_voice = MagicMock()
            fake_voice.synthesize_wav.side_effect = fake_synth
            fake_proc = MagicMock()
            fake_proc.poll.return_value = 0

            tts._piper_voice = fake_voice
            tts._ready = True
            tts.audio_players = ["paplay"]

            with patch("luna_core.services.tts.subprocess.Popen", return_value=fake_proc):
                stream = tts.start_stream(on_emotion=emotions.append)
                stream.push_text("[hap")
                stream.push_text("py] Battery is at 50%! ")
                stream.push_text("Here is the snippet.\n```python\nprint('hi')\n```")
                stream.finish()

            self.assertEqual(emotions, ["happy"])
            self.assertTrue(stream.has_spoken)
            self.assertIn("50 percent", tts.last_spoken_text)
            self.assertIn("code in the chat", tts.last_spoken_text.lower())
            self.assertNotIn("print('hi')", tts.last_spoken_text)
            self.assertGreaterEqual(len(created_wavs), 2)
            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Leaked WAV: {path}")

    def test_local_nlu_and_tools_for_traits(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            eng = ctx.agent.local_nlu

            handled, reply = eng.try_handle("set humor to 80 percent", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.humor_level, 80)
            self.assertIn("80%", reply)

            handled, _ = eng.try_handle("set directness to 90", ctx)
            self.assertTrue(handled)
            self.assertEqual(ctx.config.directness_level, 90)

            before = ctx.config.speech_speed
            handled, _ = eng.try_handle("speak faster", ctx)
            self.assertTrue(handled)
            self.assertGreater(ctx.config.speech_speed, before)

            handled, _ = eng.try_handle("speak slower", ctx)
            self.assertTrue(handled)
            self.assertAlmostEqual(ctx.config.speech_speed, before, places=2)

            # Tools registered & callable
            res_set = ctx.registry.execute("set_luna_traits", {"humor_level": 25, "directness_level": 40})
            self.assertTrue(res_set["ok"])
            res_get = ctx.registry.execute("get_luna_traits", {})
            self.assertEqual(res_get["result"]["humor_level"], 25)
            self.assertEqual(res_get["result"]["directness_level"], 40)

    def test_trait_prompt_guidance(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, humor_level=10, directness_level=90)
            prompt_serious = ctx.agent._build_system_prompt(from_voice=True)
            self.assertIn("strictly serious", prompt_serious.lower())
            self.assertIn("zero-fluff", prompt_serious.lower())

            ctx.config.apply({"humor_level": 90, "directness_level": 20})
            prompt_playful = ctx.agent._build_system_prompt(from_voice=False)
            self.assertIn("dry, playful wit", prompt_playful.lower())
            self.assertIn("diplomatic", prompt_playful.lower())

    def test_gemini_sse_and_ollama_keep_alive_streaming(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, llm_provider="gemini")
            tokens: list[str] = []
            sse_resp = _StreamResp(
                200,
                lines=[
                    'data: {"candidates":[{"content":{"parts":[{"text":"Hello "}]}}]}',
                    'data: {"candidates":[{"content":{"parts":[{"text":"Rizve."}]}}]}',
                    "data: [DONE]",
                ],
                content_type="text/event-stream",
            )
            with patch("luna_core.brain.agent.requests.post", return_value=sse_resp) as mock_post:
                reply = ctx.agent.ask_gemini("hi", on_token=tokens.append)
            self.assertEqual(reply, "Hello Rizve.")
            self.assertEqual(tokens, ["Hello ", "Rizve."])
            self.assertIn("streamGenerateContent", mock_post.call_args.args[0])

            # Ollama keep_alive + on_token
            ctx.config.apply({"llm_provider": "ollama", "ollama_model": "qwen2.5:3b"})
            o_tokens: list[str] = []
            ndjson_resp = _StreamResp(
                200,
                lines=[
                    json.dumps({"message": {"role": "assistant", "content": "Stars "}, "done": False}),
                    json.dumps({"message": {"role": "assistant", "content": "align."}, "done": True}),
                ],
                content_type="application/x-ndjson",
            )
            with patch("luna_core.brain.agent.requests.post", return_value=ndjson_resp) as mock_post:
                o_reply = ctx.agent.ask_ollama("status", on_token=o_tokens.append)
            self.assertEqual(o_reply, "Stars align.")
            self.assertEqual(o_tokens, ["Stars ", "align."])
            self.assertEqual(mock_post.call_args.kwargs["json"]["keep_alive"], "15m")


if __name__ == "__main__":
    unittest.main()
