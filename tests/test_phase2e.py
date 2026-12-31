"""Unit tests for Phase 2E: emotions, pipelined TTS chunks, offline STT, and Ollama."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import requests

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.brain.speech_format import extract_emotion_tag
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.services.stt import VoiceService
from luna_core.services.tts import PiperTTSService, split_tts_chunks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools


class _FakeResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class TestPhase2E(unittest.TestCase):
    def _make_ctx(self, tmp: str, provider: str = "ollama") -> tuple[AppContext, list, list]:
        messages: list[tuple[str, str]] = []
        emotions: list[str] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        cfg.apply(
            {
                "llm_provider": provider,
                "ollama_base_url": "http://localhost:11434",
                "ollama_model": "llama3.2",
                "speak_chat_replies": False,
            }
        )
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

    def test_extract_emotion_tag(self):
        self.assertEqual(extract_emotion_tag("[happy] Great job!"), ("happy", "Great job!"))
        self.assertEqual(extract_emotion_tag("  [THINKING]\nLet me check."), ("thinking", "Let me check."))
        self.assertEqual(extract_emotion_tag("[Note] Keep this tag."), (None, "[Note] Keep this tag."))
        self.assertEqual(extract_emotion_tag("[1] First item"), (None, "[1] First item"))
        self.assertEqual(extract_emotion_tag("Plain text"), (None, "Plain text"))

    def test_split_tts_chunks(self):
        self.assertEqual(split_tts_chunks(""), [])
        self.assertEqual(split_tts_chunks("Hello there."), ["Hello there."])
        chunks = split_tts_chunks(
            "Oh! This is the first full sentence here. And this is a second complete sentence."
        )
        self.assertEqual(len(chunks), 2)
        self.assertTrue(chunks[0].startswith("Oh! This is"))

    def test_to_openai_tools_schema(self):
        reg = ToolRegistry()

        @reg.tool(
            name="ping",
            description="Ping tool",
            parameters={"type": "object", "properties": {"x": {"type": "string"}}},
        )
        def ping(x: str = "") -> str:
            return x

        tools = reg.to_openai_tools()
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "ping")

    def test_config_persists_phase2e_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            cfg.apply(
                {
                    "llm_provider": "ollama",
                    "ollama_base_url": "http://127.0.0.1:11435",
                    "ollama_model": "qwen2.5:7b",
                    "stt_engine": "vosk",
                }
            )
            cfg.apply({"llm_provider": "bogus", "stt_engine": "bogus"})
            self.assertEqual(cfg.llm_provider, "ollama")
            self.assertEqual(cfg.stt_engine, "vosk")

            cfg2 = AppConfig(
                data_dir=os.path.join(tmp, "data"),
                models_dir=os.path.join(tmp, "models"),
                voices_dir=os.path.join(tmp, "voices"),
                faces_dir=os.path.join(tmp, "faces"),
                load_bootstrap=False,
            )
            self.assertEqual(cfg2.llm_provider, "ollama")
            self.assertEqual(cfg2.ollama_base_url, "http://127.0.0.1:11435")
            self.assertEqual(cfg2.ollama_model, "qwen2.5:7b")
            self.assertEqual(cfg2.stt_engine, "vosk")

    def test_respond_strips_emotion_and_triggers_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages, emotions = self._make_ctx(tmp)
            mock_tts = MagicMock()
            ctx.tts = mock_tts
            ctx.config.apply({"speak_chat_replies": True})

            ctx.agent._respond("[happy] Welcome back!", from_voice=False)
            self.assertEqual(emotions, ["happy"])
            self.assertEqual(messages[-1], ("luna", "Welcome back!"))
            mock_tts.speak.assert_called_once_with("Welcome back!", log_to_chat=False)

    def test_ollama_tool_calling_confirm_retry_and_conn_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, provider="ollama")

            # 1. Tool-calling roundtrip
            r1 = _FakeResp(
                200,
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": "add_task", "arguments": {"text": "Test Ollama"}}}
                        ],
                    }
                },
            )
            r2 = _FakeResp(
                200,
                {"message": {"role": "assistant", "content": "[happy] Added Test Ollama."}},
            )
            with patch("luna_core.brain.agent.requests.post", side_effect=[r1, r2]):
                reply = ctx.agent.ask_llm("add Test Ollama task")
            self.assertEqual(reply, "[happy] Added Test Ollama.")
            self.assertEqual(ctx.stores.tasks.all()[0]["text"], "Test Ollama")

            # 2. Confirmation-gated tool does not execute immediately
            rc1 = _FakeResp(
                200,
                {
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {"function": {"name": "run_shell", "arguments": json.dumps({"command": "echo hi"})}}
                        ],
                    }
                },
            )
            rc2 = _FakeResp(200, {"message": {"role": "assistant", "content": "Confirm running echo hi?"}})
            with patch("luna_core.brain.agent.requests.post", side_effect=[rc1, rc2]):
                ctx.agent.ask_ollama("run echo hi")
            self.assertEqual(ctx.agent.pending_confirmation["name"], "run_shell")

            # 3. HTTP 400 retry without tools
            bad_tools = _FakeResp(400, {"error": "tools not supported"})
            ok_plain = _FakeResp(200, {"message": {"role": "assistant", "content": "Plain answer"}})
            with patch("luna_core.brain.agent.requests.post", side_effect=[bad_tools, ok_plain]) as mp:
                self.assertEqual(ctx.agent.ask_ollama("hi"), "Plain answer")
                self.assertNotIn("tools", mp.call_args_list[1].kwargs["json"])

            # 4. Connection error friendly message
            with patch(
                "luna_core.brain.agent.requests.post",
                side_effect=requests.exceptions.ConnectionError("refused"),
            ):
                err_msg = ctx.agent.ask_ollama("hi")
            self.assertIn("ollama", err_msg.lower())
            self.assertIn("11434", err_msg)

    def test_offline_vosk_stt_engine_does_not_call_google(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            ctx.config.apply({"stt_engine": "vosk"})
            voice = VoiceService(ctx)
            fake_audio = MagicMock()
            fake_audio.get_raw_data.return_value = b"\x00\x00" * 1600
            fake_rec = MagicMock()
            fake_rec.FinalResult.return_value = json.dumps({"text": "hello offline luna"})
            google_rec = MagicMock()

            with patch.object(voice, "_ensure_vosk_model", return_value=object()):
                with patch("luna_core.services.stt.vosk") as mock_vosk:
                    mock_vosk.KaldiRecognizer.return_value = fake_rec
                    text = voice._transcribe_audio(google_rec, fake_audio)

            self.assertEqual(text, "hello offline luna")
            google_rec.recognize_google.assert_not_called()

    def test_piper_tts_speak_single_and_pipeline_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            tts = PiperTTSService(ctx)
            created_wavs: list[str] = []

            def fake_synthesize(text: str, wav_file) -> None:
                _ = text
                wav_file.setnchannels(1)
                wav_file.setsampwidth(2)
                wav_file.setframerate(16000)
                wav_file.writeframes(b"\x00\x00" * 160)
                created_wavs.append(wav_file._file.name)

            fake_voice = MagicMock()
            fake_voice.synthesize_wav.side_effect = fake_synthesize
            fake_proc = MagicMock()
            fake_proc.poll.return_value = 0

            tts._piper_voice = fake_voice
            tts._ready = True
            tts.audio_players = ["paplay"]

            with patch("luna_core.services.tts.subprocess.Popen", return_value=fake_proc) as mock_popen:
                # Single-sentence path
                tts.speak("Hello there friend.", log_to_chat=False)
                self.assertEqual(tts.last_spoken_text, "Hello there friend.")
                self.assertEqual(mock_popen.call_count, 1)

                # Multi-sentence pipelined path
                multi = (
                    "This is the first complete sentence for playback. "
                    "And this is the second complete sentence in the queue."
                )
                tts.speak(multi, log_to_chat=False)
                self.assertEqual(tts.last_spoken_text, multi)
                self.assertEqual(mock_popen.call_count, 3)

            self.assertEqual(len(created_wavs), 3)
            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Temp WAV leaked: {path}")


if __name__ == "__main__":
    unittest.main()
