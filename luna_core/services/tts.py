"""Piper neural TTS service (lazy-imports piper/onnxruntime to protect live2d load order)."""

from __future__ import annotations

import logging
import math
import os
import queue
import random
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any, Callable

from luna_core.brain.speech_format import extract_emotion_tag, normalize_for_speech
from luna_core.context import AppContext

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STREAM_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")

WAKE_ACK_BASE: tuple[str, ...] = ("Yes?", "I'm here.", "Listening.", "Go ahead.")
WAKE_ACK_PLAYFUL: tuple[str, ...] = ("All ears.", "Talk to me.")


def _clean_stream_sentence(text: str) -> str:
    cleaned = re.sub(r"\[([^\]]+)\]\([^)\s]+\)", r"\1", str(text or ""))
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-*•]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    cleaned = re.sub(r"[*_]+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return normalize_for_speech(cleaned)


class SpeechStreamSession:
    """Streams incremental LLM text deltas straight into Piper TTS sentence-by-sentence."""

    def __init__(
        self,
        tts: "PiperTTSService",
        on_emotion: Callable[[str], None] | None = None,
        spoken_max_chars: int = 360,
    ) -> None:
        self._tts = tts
        self._on_emotion = on_emotion
        self._max_chars = max(80, int(spoken_max_chars))

        self._buf = ""
        self._lock = threading.Lock()
        self._emotion_checked = False
        self._emotion_fired = False
        self._saw_code = False
        self._truncated = False
        self._chars_queued = 0
        self._spoken_parts: list[str] = []
        self._closed = False
        self._cancelled = False
        self._played_any = False
        self._start_mute_gen = tts._mute_generation

        self._text_q: queue.Queue[str | None] = queue.Queue(maxsize=16)
        self._wav_q: queue.Queue[tuple[str, list[float]] | None] = queue.Queue(maxsize=2)
        self._synth_thread: threading.Thread | None = None
        self._play_thread: threading.Thread | None = None

    def _should_stop(self) -> bool:
        return self._cancelled or self._tts._mute_generation != self._start_mute_gen

    @property
    def has_spoken(self) -> bool:
        return bool(self._spoken_parts)

    @property
    def emotion_fired(self) -> bool:
        return self._emotion_fired

    def _ensure_started(self) -> None:
        if self._synth_thread is not None:
            return
        self._synth_thread = threading.Thread(target=self._synth_loop, daemon=True)
        self._play_thread = threading.Thread(target=self._play_loop, daemon=True)
        self._synth_thread.start()
        self._play_thread.start()

    def _synth_loop(self) -> None:
        try:
            with self._tts._voice_lock:
                voice = self._tts._piper_voice
                ready = self._tts._ready
            if not (ready and voice is not None and self._tts.audio_players):
                return
            while not self._should_stop():
                try:
                    chunk = self._text_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                try:
                    wav_path, envelope = self._tts._synthesize_chunk(voice, chunk)
                except Exception as e:
                    logging.error(f"Stream TTS synth error: {e}")
                    continue
                enqueued = False
                while not self._should_stop():
                    try:
                        self._wav_q.put((wav_path, envelope), timeout=0.1)
                        enqueued = True
                        break
                    except queue.Full:
                        continue
                if not enqueued:
                    self._tts._remove_file(wav_path)
                    break
        finally:
            while True:
                try:
                    self._wav_q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    if self._should_stop():
                        break

    def _play_loop(self) -> None:
        cb = self._tts.ctx.callbacks
        with self._tts._speak_lock:
            if self._should_stop():
                self._drain_wavs()
                return
            self._tts._stop_speech_flag.clear()
            self._tts.speech_done_event.clear()
            cb.set_mode("speaking")
            cb.set_status("✦ Speaking ✦")
            try:
                while not self._should_stop():
                    try:
                        item = self._wav_q.get(timeout=0.15)
                    except queue.Empty:
                        if self._synth_thread is None or not self._synth_thread.is_alive():
                            break
                        continue
                    if item is None:
                        break
                    wav_path, envelope = item
                    try:
                        if not self._should_stop():
                            played = self._tts._play_wav_chunk(
                                wav_path, envelope, stop_check=self._should_stop
                            )
                            self._played_any = self._played_any or played
                    finally:
                        self._tts._remove_file(wav_path)
            finally:
                self._drain_wavs()
                cb.stop_lip_sync()
                if self._played_any:
                    self._tts.last_spoken_text = " ".join(self._spoken_parts).strip()
                    self._tts.last_speech_end_time = time.monotonic()
                self._tts.speech_done_event.set()
                cb.set_mode("idle")
                cb.set_status("✦ Idle ✦")

    def _drain_wavs(self) -> None:
        while True:
            try:
                leftover = self._wav_q.get_nowait()
            except queue.Empty:
                break
            if leftover is not None:
                self._tts._remove_file(leftover[0])

    def _enqueue_sentence(self, raw_sentence: str) -> None:
        if self._cancelled or self._truncated:
            return
        cleaned = _clean_stream_sentence(raw_sentence)
        if not cleaned:
            return
        if self._chars_queued + len(cleaned) > self._max_chars and self._spoken_parts:
            self._truncated = True
            return
        if not self._spoken_parts and len(cleaned) > self._max_chars:
            cut = cleaned[: self._max_chars].rsplit(" ", 1)[0].rstrip(" ,;:-")
            cleaned = (cut or cleaned[: self._max_chars].rstrip()) + "..."
            self._truncated = True
        self._ensure_started()
        self._spoken_parts.append(cleaned)
        self._chars_queued += len(cleaned)
        try:
            self._text_q.put_nowait(cleaned)
        except queue.Full:
            self._truncated = True

    def _enqueue_cue_force(self, text: str) -> None:
        if self._cancelled:
            return
        self._ensure_started()
        self._spoken_parts.append(text)
        try:
            self._text_q.put(text, timeout=0.5)
        except queue.Full:
            pass

    def _process_buffer(self, final: bool = False) -> None:
        if self._saw_code or self._truncated:
            return

        # Detect and strip a leading [emotion] tag once enough characters arrive.
        if not self._emotion_checked:
            stripped = self._buf.lstrip()
            if stripped.startswith("["):
                if "]" in stripped:
                    self._emotion_checked = True
                    emo, rest = extract_emotion_tag(self._buf)
                    if emo:
                        self._emotion_fired = True
                        if self._on_emotion is not None:
                            self._on_emotion(emo)
                        self._buf = rest
                elif not final and len(stripped) < 16:
                    return
                else:
                    self._emotion_checked = True
            elif stripped or final:
                self._emotion_checked = True

        # Cut off spoken narration before fenced code blocks.
        if "```" in self._buf:
            before, _after = self._buf.split("```", 1)
            self._saw_code = True
            self._buf = ""
            if before.strip():
                self._enqueue_sentence(before)
            return

        if not final:
            parts = _STREAM_BOUNDARY_RE.split(self._buf)
            if len(parts) <= 1:
                return
            self._buf = parts[-1]
            for seg in parts[:-1]:
                if len(seg.strip()) >= 12 or self._spoken_parts:
                    self._enqueue_sentence(seg)
                else:
                    self._buf = f"{seg} {self._buf}"
        else:
            rem = self._buf.strip()
            self._buf = ""
            if rem:
                self._enqueue_sentence(rem)

    def push_text(self, delta: str) -> None:
        if not delta:
            return
        with self._lock:
            if self._closed or self._cancelled:
                return
            self._buf += str(delta)
            self._process_buffer(final=False)

    def finish(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._process_buffer(final=True)
            joined_low = " ".join(self._spoken_parts).lower()
            if self._saw_code and "code" not in joined_low and "chat" not in joined_low:
                cue = (
                    "I've shared the code in the chat."
                    if not self._spoken_parts
                    else "I've put the code in the chat."
                )
                self._enqueue_cue_force(cue)
            elif self._truncated and "chat" not in joined_low:
                self._enqueue_cue_force("The rest is in the chat.")
            if self._synth_thread is None:
                return
            try:
                self._text_q.put(None, timeout=0.5)
            except queue.Full:
                pass
        if self._play_thread is not None:
            self._play_thread.join(timeout=60.0)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            self._closed = True
        while True:
            try:
                self._text_q.get_nowait()
            except queue.Empty:
                break
        try:
            self._text_q.put_nowait(None)
        except queue.Full:
            pass
        self._drain_wavs()


def split_tts_chunks(text: str, min_chunk_chars: int = 25) -> list[str]:
    """Split text into sentence-sized chunks, merging tiny fragments for natural pacing."""
    cleaned = str(text or "").strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    if len(parts) <= 1:
        return parts

    chunks: list[str] = []
    buf = ""
    for part in parts:
        if not buf:
            buf = part
        elif len(buf) < min_chunk_chars:
            buf = f"{buf} {part}"
        else:
            chunks.append(buf)
            buf = part
    if buf:
        if chunks and len(buf) < min_chunk_chars:
            chunks[-1] = f"{chunks[-1]} {buf}"
        else:
            chunks.append(buf)
    return chunks


class PiperTTSService:
    """Thread-safe speech synthesis & playback via Piper TTS and system audio players."""

    def __init__(
        self,
        ctx: AppContext,
        envelope_fn: Callable[[str, int], list[float]] | None = None,
    ) -> None:
        self.ctx = ctx
        self._envelope_fn = envelope_fn
        self._piper_voice: Any = None
        self._synthesis_config_cls: Any = None
        self._ready = False
        self._voice_lock = threading.RLock()
        self._speak_lock = threading.Lock()
        self._synth_lock = threading.Lock()
        self._mute_generation: int = 0
        self._wake_cache_lock = threading.Lock()
        self._wake_cache_key: tuple[str, float, str, bool] | None = None
        self._wake_cache: dict[str, tuple[bytes, list[float]]] = {}
        self._wake_last_phrase: str = ""

        self.audio_players: list[str] = [p for p in ("paplay", "aplay", "ffplay") if shutil.which(p)]
        if not self.audio_players:
            logging.warning(
                "No audio player found (looked for paplay/aplay/ffplay) — Piper speech "
                "won't be audible. Install alsa-utils or pulseaudio-utils."
            )

        self.speech_done_event = threading.Event()
        self.speech_done_event.set()
        self._stop_speech_flag = threading.Event()
        self.last_spoken_text: str = ""
        self.last_speech_end_time: float = 0.0

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def is_speaking(self) -> bool:
        return self._speak_lock.locked() or not self.speech_done_event.is_set()

    @staticmethod
    def _piper_files_missing(model_path: str, config_path: str) -> bool:
        return not (
            os.path.exists(model_path)
            and os.path.getsize(model_path) > 0
            and os.path.exists(config_path)
            and os.path.getsize(config_path) > 0
        )

    def _ensure_voice_files(self, voice_name: str, download_voice_fn: Callable[..., Any]):
        voices_dir = self.ctx.config.voices_dir
        os.makedirs(voices_dir, exist_ok=True)
        model_path = os.path.join(voices_dir, f"{voice_name}.onnx")
        config_path = os.path.join(voices_dir, f"{voice_name}.onnx.json")
        if self._piper_files_missing(model_path, config_path):
            try:
                logging.info(f"Downloading Piper voice '{voice_name}' (first run only)...")
                download_voice_fn(voice_name, Path(voices_dir))
            except Exception as e:
                logging.error(f"Failed to download Piper voice '{voice_name}': {e}")
                return None
        if self._piper_files_missing(model_path, config_path):
            return None
        return model_path, config_path

    def init(self) -> bool:
        """Lazily import piper and load the configured voice model."""
        try:
            try:
                from piper_tts import PiperVoice, SynthesisConfig
                from piper_tts.download_voices import download_voice
            except ImportError:
                from piper import PiperVoice
                from piper.download_voices import download_voice
                try:
                    from piper import SynthesisConfig
                except ImportError:
                    SynthesisConfig = None
        except Exception as e:
            logging.error(f"Piper TTS import error: {e}")
            self._ready = False
            return False
        self._synthesis_config_cls = SynthesisConfig

        voice_name = self.ctx.config.piper_voice
        paths = self._ensure_voice_files(voice_name, download_voice)
        if paths is None:
            self._ready = False
            return False
        model_path, config_path = paths
        try:
            voice = PiperVoice.load(model_path, config_path=config_path)
            with self._voice_lock:
                self._piper_voice = voice
                self._ready = True
        except Exception as e:
            logging.error(f"Piper voice init error: {e}")
            self._ready = False
        if self._ready:
            threading.Thread(target=self.prewarm_wake_cache, daemon=True).start()
        return self._ready

    def reload_voice(self, voice_name: str) -> bool:
        """Persist a new voice selection and initialize it."""
        self.ctx.config.apply({"piper_voice": voice_name})
        return self.init()

    def mute(self) -> None:
        self._mute_generation += 1
        self._stop_speech_flag.set()
        cb = self.ctx.callbacks
        cb.stop_lip_sync()
        cb.set_mode("idle")
        cb.set_status("✦ Idle ✦")

    @staticmethod
    def _remove_file(path: str | None) -> None:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except Exception:
                pass

    def start_stream(
        self,
        on_emotion: Callable[[str], None] | None = None,
        spoken_max_chars: int = 360,
    ) -> SpeechStreamSession:
        """Create a streaming TTS session that speaks sentences as LLM tokens arrive."""
        return SpeechStreamSession(self, on_emotion=on_emotion, spoken_max_chars=spoken_max_chars)

    def speak_cue(self, cue_text: str) -> None:
        """Speak a short non-logged working cue when TTS is ready."""
        if not self._ready or not self.audio_players or not str(cue_text or "").strip():
            return
        self.speak(str(cue_text).strip(), log_to_chat=False)

    def _synthesize_chunk(
        self,
        voice: Any,
        chunk_text: str,
    ) -> tuple[str, list[float]]:
        fd, wav_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        try:
            speed = max(0.70, min(1.50, float(getattr(self.ctx.config, "speech_speed", 1.0))))
            length_scale = round(1.0 / speed, 3)
            with self._synth_lock:
                with wave.open(wav_path, "wb") as wav_file:
                    if self._synthesis_config_cls is not None:
                        try:
                            syn_cfg = self._synthesis_config_cls(length_scale=length_scale)
                            voice.synthesize_wav(chunk_text, wav_file, syn_config=syn_cfg)
                        except TypeError:
                            voice.synthesize_wav(chunk_text, wav_file)
                    else:
                        voice.synthesize_wav(chunk_text, wav_file)
            envelope: list[float] = []
            if self._envelope_fn is not None and self.ctx.config.live2d_lip_sync:
                envelope = self._envelope_fn(wav_path, 30)
            return wav_path, envelope
        except Exception:
            self._remove_file(wav_path)
            raise

    def _play_wav_chunk(
        self,
        wav_path: str,
        envelope: list[float],
        stop_check: Callable[[], bool] | None = None,
    ) -> bool:
        cb = self.ctx.callbacks
        should_stop = stop_check if stop_check is not None else self._stop_speech_flag.is_set
        player = self.audio_players[0]
        cmd = (
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path]
            if player == "ffplay"
            else [player, wav_path]
        )
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if envelope:
            cb.start_lip_sync(envelope, 30)
        try:
            while proc.poll() is None:
                if should_stop():
                    proc.terminate()
                    break
                time.sleep(0.05)
            return True
        finally:
            cb.stop_lip_sync()
            if proc.poll() is None:
                try:
                    proc.terminate()
                except Exception:
                    pass

    def speak(self, text: str, log_to_chat: bool | None = None) -> None:
        """Synthesize and play speech (pipelined sentence-by-sentence) without blocking the UI.

        Serialized across threads via _speak_lock so two voices can never overlap.
        Waits on speech_done_event on the calling thread so callers stay ordered.
        """
        with self._speak_lock:
            start_gen = self._mute_generation
            self._stop_speech_flag.clear()
            self.speech_done_event.clear()
            should_log = (
                getattr(self.ctx.interaction_ctx, "log_to_chat", False)
                if log_to_chat is None
                else log_to_chat
            )
            cb = self.ctx.callbacks
            cb.set_mode("speaking")
            cb.set_status("✦ Speaking ✦")
            if should_log:
                cb.append_message("luna", text)

            def _should_stop() -> bool:
                return self._stop_speech_flag.is_set() or self._mute_generation != start_gen

            def run_speech_task() -> None:
                played_any = False
                chunks = split_tts_chunks(text)
                q: queue.Queue[tuple[str, list[float]] | None] | None = None
                try:
                    with self._voice_lock:
                        voice = self._piper_voice
                        ready = self._ready
                    if not (ready and voice is not None and self.audio_players):
                        logging.error("TTS unavailable — Piper voice or audio player missing.")
                        return
                    if not chunks or _should_stop():
                        return

                    if len(chunks) == 1:
                        wav_path, envelope = self._synthesize_chunk(voice, chunks[0])
                        try:
                            if not _should_stop():
                                played_any = self._play_wav_chunk(
                                    wav_path, envelope, stop_check=_should_stop
                                )
                        finally:
                            self._remove_file(wav_path)
                        return

                    # Multi-sentence producer/consumer pipeline for lower time-to-first-audio
                    q = queue.Queue(maxsize=2)

                    def producer() -> None:
                        try:
                            for chunk in chunks:
                                if _should_stop():
                                    break
                                wav_path, envelope = self._synthesize_chunk(voice, chunk)
                                enqueued = False
                                while not _should_stop():
                                    try:
                                        q.put((wav_path, envelope), timeout=0.1)
                                        enqueued = True
                                        break
                                    except queue.Full:
                                        continue
                                if not enqueued:
                                    self._remove_file(wav_path)
                                    break
                        except Exception as e:
                            logging.error(f"TTS synthesis pipeline error: {e}")
                        finally:
                            while True:
                                try:
                                    q.put(None, timeout=0.1)
                                    break
                                except queue.Full:
                                    if _should_stop():
                                        break

                    prod_thread = threading.Thread(target=producer, daemon=True)
                    prod_thread.start()

                    while True:
                        if _should_stop():
                            break
                        try:
                            item = q.get(timeout=0.15)
                        except queue.Empty:
                            if not prod_thread.is_alive():
                                break
                            continue
                        if item is None:
                            break
                        wav_path, envelope = item
                        try:
                            if not _should_stop():
                                played_any = (
                                    self._play_wav_chunk(
                                        wav_path, envelope, stop_check=_should_stop
                                    )
                                    or played_any
                                )
                        finally:
                            self._remove_file(wav_path)
                except Exception as e:
                    logging.error(f"TTS error: {e}")
                finally:
                    cb.stop_lip_sync()
                    if q is not None:
                        while True:
                            try:
                                leftover = q.get_nowait()
                            except queue.Empty:
                                break
                            if leftover is not None:
                                self._remove_file(leftover[0])
                    if played_any:
                        self.last_spoken_text = text
                        self.last_speech_end_time = time.monotonic()
                    self.speech_done_event.set()

            try:
                threading.Thread(target=run_speech_task, daemon=True).start()
                self.speech_done_event.wait()
            finally:
                self.speech_done_event.set()
                cb.set_mode("idle")
                cb.set_status("✦ Idle ✦")

    def _wake_cache_signature(self) -> tuple[str, float, str, bool]:
        cfg = self.ctx.config
        cleaned_name = str(getattr(cfg, "user_name", "") or "").strip()
        if cleaned_name.lower() == "there":
            cleaned_name = ""
        return (
            str(getattr(cfg, "piper_voice", "")),
            round(float(getattr(cfg, "speech_speed", 1.0)), 2),
            cleaned_name,
            int(getattr(cfg, "humor_level", 55)) >= 70,
        )

    def _wake_ack_phrases(self) -> list[str]:
        _voice, _speed, cleaned_name, playful = self._wake_cache_signature()
        phrases = list(WAKE_ACK_BASE)
        if cleaned_name:
            phrases.append(f"Yes, {cleaned_name}?")
        if playful:
            phrases.extend(WAKE_ACK_PLAYFUL)
        return phrases

    def _synthesize_to_memory(self, voice: Any, phrase: str) -> tuple[bytes, list[float]]:
        wav_path, envelope = self._synthesize_chunk(voice, phrase)
        try:
            with open(wav_path, "rb") as f:
                return f.read(), envelope
        finally:
            self._remove_file(wav_path)

    def prewarm_wake_cache(self) -> None:
        """Pre-synthesize short rotating wake-word acknowledgments into memory."""
        with self._voice_lock:
            voice = self._piper_voice
            ready = self._ready
        if not (ready and voice is not None):
            return
        sig = self._wake_cache_signature()
        phrases = self._wake_ack_phrases()
        with self._wake_cache_lock:
            if self._wake_cache_key != sig:
                self._wake_cache_key = sig
                self._wake_cache = {}
            missing = [p for p in phrases if p not in self._wake_cache]
        for phrase in missing:
            try:
                wav_bytes, envelope = self._synthesize_to_memory(voice, phrase)
            except Exception as e:
                logging.error(f"Wake cache synth error for {phrase!r}: {e}")
                continue
            with self._wake_cache_lock:
                if self._wake_cache_key == sig:
                    self._wake_cache[phrase] = (wav_bytes, envelope)

    def play_wake_ack(self, mode: str | None = None) -> str | None:
        """Respond to the wake word according to wake_response_mode."""
        effective_mode = (
            str(
                mode
                if mode is not None
                else getattr(self.ctx.config, "wake_response_mode", "voice")
            )
            .strip()
            .lower()
        )
        if effective_mode == "silent" or not self.audio_players:
            return None
        if effective_mode == "chime":
            self.play_wake_chime()
            return None
        if effective_mode == "chime_voice":
            self.play_wake_chime()

        with self._voice_lock:
            voice = self._piper_voice
            ready = self._ready
        if not (ready and voice is not None):
            if effective_mode == "voice":
                self.play_wake_chime()
            return None

        phrases = self._wake_ack_phrases()
        choices = [p for p in phrases if p != self._wake_last_phrase] or phrases
        phrase = random.choice(choices)
        self._wake_last_phrase = phrase

        sig = self._wake_cache_signature()
        cached: tuple[bytes, list[float]] | None = None
        with self._wake_cache_lock:
            if self._wake_cache_key != sig:
                self._wake_cache_key = sig
                self._wake_cache = {}
            cached = self._wake_cache.get(phrase)

        if cached is None:
            try:
                cached = self._synthesize_to_memory(voice, phrase)
            except Exception as e:
                logging.error(f"Wake ack synth error: {e}")
                if effective_mode == "voice":
                    self.play_wake_chime()
                return None
            with self._wake_cache_lock:
                if self._wake_cache_key == sig:
                    self._wake_cache[phrase] = cached
            threading.Thread(target=self.prewarm_wake_cache, daemon=True).start()

        wav_bytes, envelope = cached
        cb = self.ctx.callbacks
        with self._speak_lock:
            start_gen = self._mute_generation
            self._stop_speech_flag.clear()
            self.speech_done_event.clear()
            wav_path: str | None = None
            played = False
            try:
                fd, wav_path = tempfile.mkstemp(suffix=".wav")
                with os.fdopen(fd, "wb") as f:
                    f.write(wav_bytes)
                played = self._play_wav_chunk(
                    wav_path,
                    envelope,
                    stop_check=lambda: self._stop_speech_flag.is_set()
                    or self._mute_generation != start_gen,
                )
            except Exception as e:
                logging.error(f"Wake ack playback error: {e}")
            finally:
                self._remove_file(wav_path)
                cb.stop_lip_sync()
                if played:
                    self.last_spoken_text = phrase
                    self.last_speech_end_time = time.monotonic()
                self.speech_done_event.set()
        return phrase

    def play_wake_chime(self) -> None:
        if not self.audio_players:
            return
        wav_path = None
        try:
            sr_hz = 16000
            samples: list[int] = []
            for freq, dur in ((660.0, 0.065), (880.0, 0.075)):
                n = int(sr_hz * dur)
                for i in range(n):
                    t = i / sr_hz
                    env = math.sin(math.pi * (i / max(1, n - 1))) ** 0.7
                    val = int(7500 * env * math.sin(2.0 * math.pi * freq * t))
                    samples.append(max(-32767, min(32767, val)))
            fd, wav_path = tempfile.mkstemp(suffix=".wav")
            os.close(fd)
            with wave.open(wav_path, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr_hz)
                wf.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            player = self.audio_players[0]
            cmd = (
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", wav_path]
                if player == "ffplay"
                else [player, wav_path]
            )
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=2)
        except Exception:
            pass
        finally:
            if wav_path and os.path.exists(wav_path):
                try:
                    os.remove(wav_path)
                except OSError:
                    pass
