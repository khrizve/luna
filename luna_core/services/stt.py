"""Offline Vosk wake-word detection and Google SpeechRecognition listening service."""

from __future__ import annotations

import difflib
import json
import logging
import math
import os
import re
import tempfile
import threading
import time
import zipfile
from typing import Any, Callable

import requests
import speech_recognition as sr

from luna_core.config import VOSK_MODEL_URL
from luna_core.context import AppContext
from luna_core.utils import normalize_speech_text, suppress_c_output

try:
    import vosk

    vosk.SetLogLevel(-1)
    _VOSK_AVAILABLE = True
except ImportError:
    vosk = None
    _VOSK_AVAILABLE = False

try:
    import pyaudio
except ImportError:
    pyaudio = None


def is_self_echo(heard: str, last_spoken: str, elapsed_secs: float) -> bool:
    """Return True if recognized speech likely came from Luna's own recent TTS output."""
    if not last_spoken or elapsed_secs > 6.0:
        return False
    heard_norm = normalize_speech_text(heard)
    spoken_norm = normalize_speech_text(last_spoken)
    if not heard_norm or not spoken_norm:
        return False
    if difflib.SequenceMatcher(None, heard_norm, spoken_norm).ratio() >= 0.72:
        return True
    return len(heard_norm) >= 8 and heard_norm in spoken_norm


def expand_wake_phrases(wake_phrase: str) -> list[str]:
    """Expand a wake phrase (comma-separated allowed) with common greeting variants."""
    phrases: list[str] = []

    def _add(p: str) -> None:
        if p and p not in phrases:
            phrases.append(p)

    for raw in str(wake_phrase or "hey luna").split(","):
        cand = normalize_speech_text(raw)
        if not cand:
            continue
        _add(cand)
        parts = cand.split()
        if len(parts) >= 2 and parts[0] in ("hey", "hi", "ok", "okay", "hello"):
            tail = " ".join(parts[1:])
            for greet in ("hey", "hi", "ok", "okay", "hello"):
                _add(f"{greet} {tail}")
            _add(tail)
    for base in list(phrases):
        if re.search(r"\bluna\b", base):
            _add(re.sub(r"\bluna\b", "lunar", base))
    return phrases


def build_wake_grammar(wake_phrase: str) -> tuple[str, list[str]]:
    """Return (Vosk grammar JSON string, expanded trigger phrases)."""
    triggers = expand_wake_phrases(wake_phrase)
    distractors = [
        "hey",
        "hello",
        "hi",
        "okay",
        "yes",
        "no",
        "what",
        "the",
        "you",
        "time",
        "joke",
        "good",
        "morning",
        "[unk]",
    ]
    grammar: list[str] = []
    for tok in triggers + distractors:
        if tok not in grammar:
            grammar.append(tok)
    return json.dumps(grammar), triggers


def match_wake_word(
    transcript: str,
    wake_phrase: str,
    trigger_phrases: list[str] | None = None,
) -> tuple[bool, str]:
    """Check whether transcript contains the wake phrase; returns (matched, trailing_text)."""
    cleaned = re.sub(r"\[unk\]", " ", str(transcript or ""), flags=re.IGNORECASE)
    norm = normalize_speech_text(cleaned)
    if not norm:
        return (False, "")
    candidates = trigger_phrases if trigger_phrases is not None else expand_wake_phrases(wake_phrase)
    for cand in candidates:
        m = re.search(rf"(?:^|\s){re.escape(cand)}(?:\s+(.*)|$)", norm)
        if m:
            return (True, (m.group(1) or "").strip())
    return (False, "")


class VoiceService:
    """Serialized microphone access for wake-word detection, push-to-talk, and voice chat."""

    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        self._mic_lock = threading.Lock()
        self._listen_busy_lock = threading.Lock()
        self._voice_loop_lock = threading.Lock()
        self._wake_yield_event = threading.Event()
        self._wake_thread_lock = threading.Lock()
        self._wake_thread_running = False
        self._vosk_model: Any = None
        self._vosk_model_lock = threading.Lock()
        self._whisper_model: Any = None
        self._calibrated_energy: float | None = None
        self._last_calibration_time: float = 0.0

        self.voice_listen_active = False
        self.wake_word_enabled = bool(ctx.config.wake_word_enabled)

    @staticmethod
    def is_vosk_available() -> bool:
        return _VOSK_AVAILABLE

    @staticmethod
    def is_pyaudio_available() -> bool:
        return pyaudio is not None

    def is_listen_busy(self) -> bool:
        return self._listen_busy_lock.locked()

    def yield_wake_word(self, flag: bool) -> None:
        if flag:
            self._wake_yield_event.set()
        else:
            self._wake_yield_event.clear()

    def set_wake_word_enabled(self, enabled: bool) -> None:
        self.wake_word_enabled = bool(enabled)
        self.ctx.config.apply({"wake_word_enabled": self.wake_word_enabled})
        cb = self.ctx.callbacks
        if self.wake_word_enabled:
            if not self._listen_busy_lock.locked():
                self._wake_yield_event.clear()
            cb.set_wake_status(f"Starting listener for '{self.ctx.config.wake_word}'…")
            self.start_wake_word()
        else:
            cb.set_wake_status("Wake word off")

    def start_wake_word(self) -> None:
        if not self.wake_word_enabled or not self.ctx.running.is_set():
            return
        if not _VOSK_AVAILABLE or pyaudio is None:
            self.ctx.callbacks.set_wake_status("Vosk or PyAudio unavailable.")
            return
        with self._wake_thread_lock:
            if self._wake_thread_running:
                return
        threading.Thread(target=self.wake_word_loop, daemon=True).start()

    def start_voice_loop(self) -> None:
        threading.Thread(target=self.voice_loop, daemon=True).start()

    def stop(self) -> None:
        self.voice_listen_active = False
        self.wake_word_enabled = False
        self._wake_yield_event.set()

    def _ensure_vosk_model(self, status_cb: Callable[[str], None] | None = None) -> Any:
        if not _VOSK_AVAILABLE:
            return None
        model_dir = self.ctx.config.vosk_model_dir
        models_dir = self.ctx.config.models_dir
        with self._vosk_model_lock:
            if self._vosk_model is not None:
                return self._vosk_model
            if not os.path.isdir(model_dir):
                try:
                    if status_cb:
                        status_cb("Downloading offline wake model (~40 MB)…")
                    os.makedirs(models_dir, exist_ok=True)
                    resp = requests.get(VOSK_MODEL_URL, stream=True, timeout=120)
                    resp.raise_for_status()
                    fd, zpath = tempfile.mkstemp(suffix=".zip")
                    os.close(fd)
                    try:
                        with open(zpath, "wb") as f:
                            for chunk in resp.iter_content(chunk_size=1 << 16):
                                if chunk:
                                    f.write(chunk)
                        with zipfile.ZipFile(zpath, "r") as zf:
                            zf.extractall(models_dir)
                    finally:
                        if os.path.exists(zpath):
                            os.remove(zpath)
                except Exception as e:
                    logging.error(f"Failed downloading Vosk model: {e}")
                    if status_cb:
                        status_cb("Failed to download wake model — check connection.")
                    return None
            try:
                with suppress_c_output(stdout=True, stderr=True):
                    self._vosk_model = vosk.Model(model_dir)
                return self._vosk_model
            except Exception as e:
                logging.error(f"Failed loading Vosk model: {e}")
                if status_cb:
                    status_cb("Failed to load offline wake model.")
                return None

    def wake_word_loop(self) -> None:
        """Offline continuous wake-word listener using Vosk."""
        with self._wake_thread_lock:
            if self._wake_thread_running:
                return
            self._wake_thread_running = True

        cb = self.ctx.callbacks
        tts = self.ctx.tts
        try:
            model = self._ensure_vosk_model(status_cb=cb.set_wake_status)
            if model is None:
                return

            while self.ctx.running.is_set() and self.wake_word_enabled:
                if (
                    self._wake_yield_event.is_set()
                    or self.voice_listen_active
                    or (tts is not None and not tts.speech_done_event.is_set())
                    or (
                        tts is not None
                        and (time.monotonic() - tts.last_speech_end_time) < 0.7
                    )
                ):
                    time.sleep(0.15)
                    continue

                if not self._mic_lock.acquire(timeout=0.2):
                    continue

                pa = None
                stream = None
                triggered = False
                matched_text = ""
                active_phrase = self.ctx.config.wake_word
                grammar_json, trigger_phrases = build_wake_grammar(active_phrase)
                try:
                    with suppress_c_output(stderr=True):
                        pa = pyaudio.PyAudio()
                        rate = 16000
                        frames = max(1024, rate // 10)
                        try:
                            stream = pa.open(
                                format=pyaudio.paInt16,
                                channels=1,
                                rate=rate,
                                input=True,
                                frames_per_buffer=frames,
                            )
                        except OSError:
                            dev_info = pa.get_default_input_device_info()
                            rate = int(dev_info.get("defaultSampleRate", 44100))
                            frames = max(1024, rate // 10)
                            stream = pa.open(
                                format=pyaudio.paInt16,
                                channels=1,
                                rate=rate,
                                input=True,
                                frames_per_buffer=frames,
                            )

                    try:
                        rec = vosk.KaldiRecognizer(model, rate, grammar_json)
                    except (TypeError, ValueError):
                        rec = vosk.KaldiRecognizer(model, rate)
                    logging.info(
                        f"Wake word listener active (rate={rate}, phrase={active_phrase!r})"
                    )
                    cb.set_wake_status(f"Listening for '{active_phrase}' ✓")

                    while (
                        self.ctx.running.is_set()
                        and self.wake_word_enabled
                        and not self._wake_yield_event.is_set()
                        and not self.voice_listen_active
                        and (tts is None or tts.speech_done_event.is_set())
                        and self.ctx.config.wake_word == active_phrase
                    ):
                        data = stream.read(frames, exception_on_overflow=False)
                        if rec.AcceptWaveform(data):
                            text = json.loads(rec.Result()).get("text", "")
                            matched, _rem = match_wake_word(text, active_phrase, trigger_phrases)
                            if matched:
                                triggered = True
                                matched_text = text
                                break
                        else:
                            part = json.loads(rec.PartialResult()).get("partial", "")
                            pm, _prem = match_wake_word(part, active_phrase, trigger_phrases)
                            if pm:
                                triggered = True
                                matched_text = part
                                break
                except Exception as e:
                    logging.error(f"Wake word loop error: {e}")
                    cb.set_wake_status("Wake word mic error — retrying…")
                    time.sleep(1.0)
                finally:
                    with suppress_c_output(stderr=True):
                        if stream is not None:
                            try:
                                stream.stop_stream()
                                stream.close()
                            except Exception:
                                pass
                        if pa is not None:
                            try:
                                pa.terminate()
                            except Exception:
                                pass
                    self._mic_lock.release()

                if triggered and self.ctx.running.is_set() and self.wake_word_enabled:
                    logging.info(f"Wake word triggered ({matched_text!r})")
                    self.voice_listen_active = True
                    cb.set_voice_chat_active(True)
                    cb.set_mode("listening")
                    cb.set_status("✦ Listening ✦")
                    if tts is not None:
                        tts.play_wake_ack()
                    self.voice_loop(
                        idle_timeout=self.ctx.config.voice_idle_timeout,
                        fast_first_turn=True,
                    )
                    time.sleep(0.4)
        finally:
            with self._wake_thread_lock:
                self._wake_thread_running = False
            if self.ctx.running.is_set():
                cb.set_wake_status("Wake word off")

    def _transcribe_vosk(self, audio: Any, grammar_json: str | None = None) -> str:
        model = self._ensure_vosk_model()
        if model is None or vosk is None:
            raise sr.UnknownValueError()
        raw = audio.get_raw_data(convert_rate=16000, convert_width=2)
        if grammar_json:
            try:
                rec = vosk.KaldiRecognizer(model, 16000, grammar_json)
            except (TypeError, ValueError):
                rec = vosk.KaldiRecognizer(model, 16000)
        else:
            rec = vosk.KaldiRecognizer(model, 16000)
        rec.AcceptWaveform(raw)
        text = str(json.loads(rec.FinalResult()).get("text", "")).strip()
        text = re.sub(r"\[unk\]", " ", text, flags=re.IGNORECASE).strip()
        if not text:
            raise sr.UnknownValueError()
        return text

    def _transcribe_faster_whisper(self, audio: Any) -> str | None:
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except ImportError:
            return None
        if self._whisper_model is None:
            self._whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            with open(wav_path, "wb") as f:
                f.write(audio.get_wav_data())
            segments, _info = self._whisper_model.transcribe(wav_path, beam_size=1)
            text = " ".join(seg.text.strip() for seg in segments if seg.text).strip()
            return text
        finally:
            if os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass

    def _transcribe_audio(self, recognizer: sr.Recognizer, audio: Any) -> str:
        engine = str(self.ctx.config.stt_engine or "google").strip().lower()
        if engine == "vosk":
            return self._transcribe_vosk(audio)
        if engine == "faster_whisper":
            whisper_text = self._transcribe_faster_whisper(audio)
            if whisper_text is not None:
                if not whisper_text:
                    raise sr.UnknownValueError()
                return whisper_text
            logging.warning("faster-whisper not installed; falling back to offline Vosk STT.")
            return self._transcribe_vosk(audio)
        return recognizer.recognize_google(audio)

    def listen(
        self,
        timeout: int = 6,
        phrase_limit: int = 12,
        announce_errors: bool = True,
        skip_calibration: bool = False,
        cooldown_secs: float = 0.3,
        fallback_vosk_grammar: str | None = None,
        pause_threshold: float = 0.95,
    ) -> str:
        if not self._listen_busy_lock.acquire(blocking=False):
            return ""

        cb = self.ctx.callbacks
        tts = self.ctx.tts
        self._wake_yield_event.set()
        mic_acquired = self._mic_lock.acquire(timeout=1.5)
        if not mic_acquired:
            self._wake_yield_event.clear()
            self._listen_busy_lock.release()
            return ""

        audio = None
        try:
            if tts is not None and tts.last_speech_end_time > 0:
                cooldown = max(0.0, cooldown_secs) - (time.monotonic() - tts.last_speech_end_time)
                if cooldown > 0:
                    time.sleep(cooldown)

            cb.set_mode("listening")
            cb.set_status("✦ Listening ✦")

            recognizer = sr.Recognizer()
            recognizer.dynamic_energy_threshold = False
            recognizer.pause_threshold = max(0.4, float(pause_threshold))
            recognizer.non_speaking_duration = min(0.45, recognizer.pause_threshold * 0.6)
            recognizer.phrase_threshold = 0.25
            try:
                with suppress_c_output(stderr=True):
                    mic = sr.Microphone()
                    source = mic.__enter__()
                try:
                    now_m = time.monotonic()
                    need_cal = (
                        not skip_calibration
                        and (
                            self._calibrated_energy is None
                            or (now_m - self._last_calibration_time) > 60.0
                        )
                    )
                    if need_cal:
                        recognizer.adjust_for_ambient_noise(source, duration=0.35)
                        self._calibrated_energy = max(
                            100.0, min(650.0, float(recognizer.energy_threshold))
                        )
                        recognizer.energy_threshold = self._calibrated_energy
                        self._last_calibration_time = now_m
                    else:
                        recognizer.energy_threshold = (
                            self._calibrated_energy if self._calibrated_energy is not None else 250.0
                        )
                    try:
                        audio = recognizer.listen(
                            source, timeout=timeout, phrase_time_limit=phrase_limit
                        )
                    except sr.WaitTimeoutError:
                        cb.set_mode("idle")
                        cb.set_status("✦ Idle ✦")
                        return ""
                finally:
                    with suppress_c_output(stderr=True):
                        mic.__exit__(None, None, None)
            except (OSError, AttributeError) as e:
                logging.error(f"Microphone unavailable: {e}")
                cb.set_mode("idle")
                cb.set_status("✦ No Microphone ✦")
                return ""
        finally:
            self._mic_lock.release()
            self._wake_yield_event.clear()
            self._listen_busy_lock.release()

        if audio is None:
            return ""

        cb.set_mode("executing")
        cb.set_status("✦ Processing ✦")

        try:
            command = self._transcribe_audio(recognizer, audio)
            last_spoken = tts.last_spoken_text if tts is not None else ""
            elapsed = (
                time.monotonic() - tts.last_speech_end_time if tts is not None else 999.0
            )
            if is_self_echo(command, last_spoken, elapsed):
                logging.info(f"Ignored self-echo: {command}")
                cb.set_mode("idle")
                cb.set_status("✦ Idle ✦")
                return ""
            logging.info(f"Voice command: {command}")
            return command.lower()
        except (sr.UnknownValueError, sr.RequestError) as e:
            if fallback_vosk_grammar:
                try:
                    fb_text = self._transcribe_vosk(audio, grammar_json=fallback_vosk_grammar)
                    if fb_text:
                        logging.info(f"Voice confirmation (Vosk fallback): {fb_text}")
                        return fb_text.lower()
                except Exception:
                    pass
            if isinstance(e, sr.RequestError):
                logging.error(f"Speech recognition API error: {e}")
                if announce_errors and tts is not None:
                    tts.speak("Network error. Please try again.", log_to_chat=False)
                else:
                    cb.set_mode("idle")
                    cb.set_status("✦ Idle ✦")
            else:
                if announce_errors and tts is not None:
                    tts.speak("Sorry, I didn't catch that.", log_to_chat=False)
                else:
                    cb.set_mode("idle")
                    cb.set_status("✦ Idle ✦")
            return ""

    def listen_confirmation(self, timeout: int = 8) -> str:
        """Fast mic listen tuned for crisp 1-word yes/no confirmation replies."""
        grammar = json.dumps(
            [
                "yes", "yeah", "yep", "sure", "confirm", "do it", "proceed",
                "ok", "okay", "no", "nope", "cancel", "abort", "stop", "[unk]",
            ]
        )
        if self.ctx.tts is not None:
            self.ctx.tts.play_wake_chime()
        return self.listen(
            timeout=timeout,
            phrase_limit=4,
            announce_errors=False,
            skip_calibration=True,
            cooldown_secs=0.2,
            fallback_vosk_grammar=grammar,
            pause_threshold=0.5,
        )

    def voice_loop(
        self,
        idle_timeout: int | None = None,
        fast_first_turn: bool = False,
    ) -> None:
        """Background continuous listening loop, triggered by Voice Chat or wake word."""
        if not self._voice_loop_lock.acquire(blocking=False):
            return
        cb = self.ctx.callbacks
        timeout_secs = (
            self.ctx.config.voice_idle_timeout
            if idle_timeout is None
            else max(0, int(idle_timeout))
        )
        last_activity = time.monotonic()
        first_turn = bool(fast_first_turn)
        if self.wake_word_enabled:
            cb.set_wake_status(
                "Voice Chat active — auto-sleeps on silence"
                if timeout_secs > 0
                else "Voice Chat active"
            )
        try:
            while self.voice_listen_active and self.ctx.running.is_set():
                if timeout_secs > 0:
                    remaining = timeout_secs - (time.monotonic() - last_activity)
                    if remaining <= 0:
                        logging.info("Voice chat auto-sleeping after idle timeout.")
                        break
                    turn_timeout = min(6, max(1, int(math.ceil(remaining))))
                else:
                    turn_timeout = 6

                if first_turn:
                    command = self.listen(
                        timeout=turn_timeout,
                        announce_errors=False,
                        skip_calibration=True,
                        cooldown_secs=0.18,
                    )
                    first_turn = False
                else:
                    command = self.listen(timeout=turn_timeout, announce_errors=False)
                if not self.ctx.running.is_set() or not self.voice_listen_active:
                    break
                if command:
                    if self.ctx.agent is not None:
                        if not self.ctx.agent.handle_input(command, from_voice=True):
                            break
                    last_activity = time.monotonic()
                elif timeout_secs > 0 and (time.monotonic() - last_activity) >= timeout_secs:
                    logging.info("Voice chat auto-sleeping after idle timeout.")
                    break
        finally:
            self._voice_loop_lock.release()
            self.voice_listen_active = False
            cb.set_voice_chat_active(False)
            cb.set_mode("idle")
            cb.set_status("✦ Idle ✦")
            if self.wake_word_enabled and self.ctx.running.is_set():
                cb.set_wake_status(f"Listening for '{self.ctx.config.wake_word}' ✓")
