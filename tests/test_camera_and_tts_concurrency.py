"""Unit tests for TTS playback serialization, mute generation, and camera debounce/opt-in."""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.services.tts import PiperTTSService
from luna_core.services.vision import FaceRecognitionService
from luna_core.storage import DataStores


class _FakeProc:
    def __init__(self, duration: float, tracker: dict, lock: threading.Lock) -> None:
        self._end = time.monotonic() + duration
        self._terminated = False
        self._tracker = tracker
        self._lock = lock
        self._exited_recorded = False
        with self._lock:
            self._tracker["active"] += 1
            self._tracker["max_active"] = max(
                self._tracker["max_active"], self._tracker["active"]
            )
            self._tracker["starts"] += 1

    def _record_exit(self) -> None:
        if not self._exited_recorded:
            self._exited_recorded = True
            with self._lock:
                self._tracker["active"] -= 1

    def poll(self) -> int | None:
        if self._terminated or time.monotonic() >= self._end:
            self._record_exit()
            return 0
        return None

    def terminate(self) -> None:
        self._terminated = True
        self._record_exit()


class TestCameraAndTTSConcurrency(unittest.TestCase):
    def _make_ctx(self, tmp: str, **cfg_overrides) -> tuple[AppContext, list, list]:
        messages: list[tuple[str, str]] = []
        greets: list[str] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        if cfg_overrides:
            cfg.apply(cfg_overrides)
        callbacks = UICallbacks(
            append_message=lambda role, text: messages.append((role, text)),
            trigger_live2d_greet=lambda name: greets.append(name),
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        return ctx, messages, greets

    def _make_fake_tts(self, ctx: AppContext, created_wavs: list[str]) -> PiperTTSService:
        tts = PiperTTSService(ctx)

        def fake_synth(text: str, wav_file) -> None:
            _ = text
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16000)
            wav_file.writeframes(b"\x00\x00" * 160)
            created_wavs.append(wav_file._file.name)

        fake_voice = MagicMock()
        fake_voice.synthesize_wav.side_effect = fake_synth
        tts._piper_voice = fake_voice
        tts._ready = True
        tts.audio_players = ["paplay"]
        return tts

    def test_config_camera_speech_defaults_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            self.assertFalse(ctx.config.face_auto_greet)
            self.assertFalse(ctx.config.face_ask_unknown)

            ctx.config.apply({"face_auto_greet": True, "face_ask_unknown": True})
            reloaded = AppConfig(
                data_dir=ctx.config.data_dir,
                models_dir=ctx.config.models_dir,
                voices_dir=ctx.config.voices_dir,
                faces_dir=ctx.config.faces_dir,
                load_bootstrap=False,
            )
            self.assertTrue(reloaded.face_auto_greet)
            self.assertTrue(reloaded.face_ask_unknown)

    def test_concurrent_speak_calls_are_serialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            created_wavs: list[str] = []
            tts = self._make_fake_tts(ctx, created_wavs)
            tracker = {"active": 0, "max_active": 0, "starts": 0}
            t_lock = threading.Lock()

            def fake_popen(*args, **kwargs):
                _ = args, kwargs
                return _FakeProc(0.12, tracker, t_lock)

            with patch("luna_core.services.tts.subprocess.Popen", side_effect=fake_popen):
                threads = [
                    threading.Thread(target=tts.speak, args=(f"Sentence number {i}.", False))
                    for i in range(3)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=5.0)
                    self.assertFalse(t.is_alive())

            self.assertEqual(tracker["starts"], 3)
            self.assertEqual(tracker["max_active"], 1)
            self.assertFalse(tts.is_speaking)
            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Temp WAV leaked: {path}")

    def test_concurrent_speak_and_stream_are_serialized(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            created_wavs: list[str] = []
            tts = self._make_fake_tts(ctx, created_wavs)
            tracker = {"active": 0, "max_active": 0, "starts": 0}
            t_lock = threading.Lock()

            def fake_popen(*args, **kwargs):
                _ = args, kwargs
                return _FakeProc(0.12, tracker, t_lock)

            with patch("luna_core.services.tts.subprocess.Popen", side_effect=fake_popen):
                t_speak = threading.Thread(
                    target=tts.speak, args=("Direct spoken line.", False)
                )

                def run_stream() -> None:
                    stream = tts.start_stream()
                    stream.push_text("Streamed first sentence here. ")
                    stream.push_text("Streamed second sentence here.")
                    stream.finish()

                t_stream = threading.Thread(target=run_stream)
                t_speak.start()
                t_stream.start()
                t_speak.join(timeout=5.0)
                t_stream.join(timeout=5.0)
                self.assertFalse(t_speak.is_alive())
                self.assertFalse(t_stream.is_alive())

            self.assertEqual(tracker["starts"], 3)
            self.assertEqual(tracker["max_active"], 1)
            self.assertFalse(tts.is_speaking)
            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Temp WAV leaked: {path}")

    def test_idle_mute_does_not_block_next_stream_and_active_mute_stops_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            created_wavs: list[str] = []
            tts = self._make_fake_tts(ctx, created_wavs)
            tracker = {"active": 0, "max_active": 0, "starts": 0}
            t_lock = threading.Lock()
            started_ev = threading.Event()

            def fake_popen(*args, **kwargs):
                _ = args, kwargs
                started_ev.set()
                return _FakeProc(0.08, tracker, t_lock)

            with patch("luna_core.services.tts.subprocess.Popen", side_effect=fake_popen):
                tts.mute()
                stream = tts.start_stream()
                stream.push_text("Hello after an idle mute.")
                stream.finish()
                self.assertTrue(stream.has_spoken)
                self.assertEqual(tracker["starts"], 1)

            def long_popen(*args, **kwargs):
                _ = args, kwargs
                started_ev.set()
                return _FakeProc(5.0, tracker, t_lock)

            started_ev.clear()
            with patch("luna_core.services.tts.subprocess.Popen", side_effect=long_popen):
                stream2 = tts.start_stream()
                stream2.push_text("This long sentence should be interrupted quickly.")
                t_fin = threading.Thread(target=stream2.finish)
                t_fin.start()
                self.assertTrue(started_ev.wait(timeout=2.0))
                t0 = time.monotonic()
                tts.mute()
                t_fin.join(timeout=2.0)
                elapsed = time.monotonic() - t0
                self.assertFalse(t_fin.is_alive())
                self.assertLess(elapsed, 1.0)

            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Temp WAV leaked: {path}")

    def test_camera_defaults_do_not_speak_or_listen(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages, greets = self._make_ctx(tmp)
            mock_tts = MagicMock()
            mock_tts.is_speaking = False
            mock_tts.speech_done_event = threading.Event()
            mock_tts.speech_done_event.set()
            mock_voice = MagicMock()
            mock_voice.voice_listen_active = True
            mock_voice.is_listen_busy.return_value = False
            ctx.tts = mock_tts
            ctx.voice = mock_voice

            vision = FaceRecognitionService(ctx)
            with patch.object(vision, "identify_face", return_value="Rizve"):
                vision._handle_face_encoding([0.1, 0.2])
                vision._handle_face_encoding([0.1, 0.2])

            self.assertEqual(greets, ["Rizve"])
            self.assertEqual(len(messages), 1)
            mock_tts.speak.assert_not_called()

            with patch.object(vision, "identify_face", return_value=None):
                for _ in range(5):
                    vision._handle_face_encoding([0.9, 0.8])

            mock_voice.listen.assert_not_called()
            mock_tts.speak.assert_not_called()

    def test_camera_auto_greet_ignores_flicker_enforces_cooldown_and_busy(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages, greets = self._make_ctx(tmp, face_auto_greet=True)
            mock_tts = MagicMock()
            mock_tts.is_speaking = False
            mock_tts.speech_done_event = threading.Event()
            mock_tts.speech_done_event.set()
            speak_called = threading.Event()
            mock_tts.speak.side_effect = lambda *a, **kw: speak_called.set()

            mock_voice = MagicMock()
            mock_voice.is_listen_busy.return_value = False
            ctx.tts = mock_tts
            ctx.voice = mock_voice

            vision = FaceRecognitionService(ctx)
            with patch.object(vision, "identify_face", return_value="Rizve"):
                vision._handle_face_encoding([0.1])
                self.assertTrue(speak_called.wait(timeout=1.0))
                self.assertEqual(mock_tts.speak.call_count, 1)

                # Simulate a brief 1-frame flicker clearing _last_greeted_name would fail cooldown,
                # but per-person cooldown still suppresses duplicate greetings.
                vision._last_greeted_name = None
                vision._handle_face_encoding([0.1])
                time.sleep(0.05)
                self.assertEqual(mock_tts.speak.call_count, 1)
                self.assertEqual(greets, ["Rizve"])

            # Another person while TTS is busy should not trigger tts.speak.
            mock_tts.is_speaking = True
            with patch.object(vision, "identify_face", return_value="Alex"):
                vision._handle_face_encoding([0.2])
                time.sleep(0.05)
                self.assertEqual(mock_tts.speak.call_count, 1)
                self.assertIn("Alex", greets)

    def test_camera_ask_unknown_requires_voice_chat_frames_and_cooldown(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp, face_ask_unknown=True)
            mock_tts = MagicMock()
            mock_tts.is_speaking = False
            mock_tts.speech_done_event = threading.Event()
            mock_tts.speech_done_event.set()
            mock_voice = MagicMock()
            mock_voice.voice_listen_active = False
            mock_voice.is_listen_busy.return_value = False
            mock_voice.listen.return_value = ""
            ctx.tts = mock_tts
            ctx.voice = mock_voice

            vision = FaceRecognitionService(ctx)
            with patch.object(vision, "identify_face", return_value=None):
                # Voice Chat inactive -> never prompts
                for _ in range(5):
                    vision._handle_face_encoding([0.5])
                mock_tts.speak.assert_not_called()
                mock_voice.listen.assert_not_called()

                # Voice Chat active -> needs UNKNOWN_CONFIRM_FRAMES consecutive checks
                mock_voice.voice_listen_active = True
                listen_called = threading.Event()
                mock_voice.listen.side_effect = lambda **kw: (listen_called.set(), "")[1]

                vision._handle_face_encoding([0.5])
                vision._handle_face_encoding([0.5])
                time.sleep(0.05)
                mock_voice.listen.assert_not_called()

                vision._handle_face_encoding([0.5])
                self.assertTrue(listen_called.wait(timeout=1.0))
                self.assertEqual(mock_voice.listen.call_count, 1)

                # Wait for thread cleanup, then verify cooldown blocks immediate re-prompt
                deadline = time.monotonic() + 1.0
                while vision._awaiting_face_name.is_set() and time.monotonic() < deadline:
                    time.sleep(0.02)
                for _ in range(5):
                    vision._handle_face_encoding([0.5])
                time.sleep(0.05)
                self.assertEqual(mock_voice.listen.call_count, 1)

    def test_config_wake_response_mode_defaults_persistence_and_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(tmp)
            self.assertEqual(ctx.config.wake_response_mode, "voice")

            for mode in ("voice", "chime_voice", "chime", "silent"):
                ctx.config.apply({"wake_response_mode": mode})
                self.assertEqual(ctx.config.wake_response_mode, mode)
                reloaded = AppConfig(
                    data_dir=ctx.config.data_dir,
                    models_dir=ctx.config.models_dir,
                    voices_dir=ctx.config.voices_dir,
                    faces_dir=ctx.config.faces_dir,
                    load_bootstrap=False,
                )
                self.assertEqual(reloaded.wake_response_mode, mode)

            ctx.config.apply({"wake_response_mode": "invalid_mode"})
            self.assertEqual(ctx.config.wake_response_mode, "silent")

    def test_prewarm_wake_cache_and_play_wake_ack_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, _ = self._make_ctx(
                tmp, user_name="Rizve", humor_level=80, wake_response_mode="voice"
            )
            created_wavs: list[str] = []
            tts = self._make_fake_tts(ctx, created_wavs)
            tracker = {"active": 0, "max_active": 0, "starts": 0}
            t_lock = threading.Lock()

            def fake_popen(*args, **kwargs):
                _ = args, kwargs
                return _FakeProc(0.03, tracker, t_lock)

            tts.prewarm_wake_cache()
            expected_phrases = tts._wake_ack_phrases()
            self.assertIn("Yes, Rizve?", expected_phrases)
            self.assertIn("All ears.", expected_phrases)
            self.assertEqual(tts._piper_voice.synthesize_wav.call_count, len(expected_phrases))
            synth_after_warm = tts._piper_voice.synthesize_wav.call_count

            with patch("luna_core.services.tts.subprocess.Popen", side_effect=fake_popen):
                with patch.object(tts, "play_wake_chime") as mock_chime:
                    # Cached voice replies: no repeat back-to-back, no extra synthesis
                    seen = []
                    for _ in range(5):
                        spoken = tts.play_wake_ack()
                        self.assertIn(spoken, expected_phrases)
                        if seen:
                            self.assertNotEqual(spoken, seen[-1])
                        seen.append(spoken)
                    self.assertEqual(tts._piper_voice.synthesize_wav.call_count, synth_after_warm)
                    mock_chime.assert_not_called()

                    # chime mode
                    self.assertIsNone(tts.play_wake_ack(mode="chime"))
                    self.assertEqual(mock_chime.call_count, 1)

                    # chime_voice mode
                    spoken_cv = tts.play_wake_ack(mode="chime_voice")
                    self.assertIn(spoken_cv, expected_phrases)
                    self.assertEqual(mock_chime.call_count, 2)

                    # silent mode
                    starts_before = tracker["starts"]
                    self.assertIsNone(tts.play_wake_ack(mode="silent"))
                    self.assertEqual(mock_chime.call_count, 2)
                    self.assertEqual(tracker["starts"], starts_before)

                    # Speed change invalidates wake cache and re-synthesizes
                    ctx.config.apply({"speech_speed": 1.25})
                    tts.play_wake_ack(mode="voice")
                    self.assertGreater(tts._piper_voice.synthesize_wav.call_count, synth_after_warm)

                    # Fallback to chime when Piper voice is unavailable
                    tts._ready = False
                    self.assertIsNone(tts.play_wake_ack(mode="voice"))
                    self.assertEqual(mock_chime.call_count, 3)

            for path in created_wavs:
                self.assertFalse(os.path.exists(path), f"Temp WAV leaked: {path}")


if __name__ == "__main__":
    unittest.main()
