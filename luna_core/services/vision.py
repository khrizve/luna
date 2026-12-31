"""Webcam face detection & recognition service (OpenCV YuNet + SFace)."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any

import requests

from luna_core.config import (
    FACE_DETECTOR_MODEL_URL,
    FACE_MODEL,
    FACE_RECOGNIZER_MODEL_URL,
)
from luna_core.context import AppContext

try:
    import cv2

    if hasattr(cv2, "setLogLevel"):
        try:
            cv2.setLogLevel(0)
        except Exception:
            pass
    # opencv-python ships its own Qt plugins and points Qt at them, which breaks
    # PyQt6 on Linux ("could not load the Qt platform plugin xcb"). Undo that.
    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    _CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    _CV2_AVAILABLE = False

try:
    import numpy as np

    _NUMPY_AVAILABLE = True
except ImportError:
    np = None
    _NUMPY_AVAILABLE = False


def strip_name_fillers(text: str) -> str:
    """Strip conversational fillers when extracting a spoken person name."""
    cleaned = str(text or "")
    for filler in ("my name is", "i am", "it's", "its", "call me", "i'm"):
        cleaned = cleaned.replace(filler, "")
    return cleaned.strip().title()


class FaceRecognitionService:
    """Holds the single webcam stream, YuNet detector, SFace recognizer, and face DB."""

    GREET_COOLDOWN_SECONDS = 600
    ABSENCE_RESET_SECONDS = 30.0
    UNKNOWN_CONFIRM_FRAMES = 3
    UNKNOWN_FACE_COOLDOWN_SECONDS = 120
    FRAME_WAIT_TIMEOUT = 3.0

    def __init__(self, ctx: AppContext) -> None:
        self.ctx = ctx
        self._detector: Any = None
        self._recognizer: Any = None
        self._ready = False

        self._known_encodings: list[Any] = []
        self._known_names: list[str] = []
        self._db_lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._last_greeted_name: str | None = None
        self._last_greeted_time: float = 0.0
        self._person_last_greeted: dict[str, float] = {}
        self._last_face_seen_time: float = 0.0
        self._consecutive_unknown_checks: int = 0
        self._last_unknown_prompt_time: float = 0.0
        self._awaiting_face_name = threading.Event()

        self._latest_frame: Any = None
        self._cam_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        if not _CV2_AVAILABLE:
            logging.warning("OpenCV not installed — face detection disabled.")
        if not _NUMPY_AVAILABLE:
            logging.warning("numpy not installed — face recognition disabled.")

    @property
    def ready(self) -> bool:
        return self._ready

    def _ensure_model_files(self) -> bool:
        cfg = self.ctx.config
        os.makedirs(cfg.models_dir, exist_ok=True)
        for path, url in (
            (cfg.face_detector_model_path, FACE_DETECTOR_MODEL_URL),
            (cfg.face_recognizer_model_path, FACE_RECOGNIZER_MODEL_URL),
        ):
            if os.path.exists(path):
                continue
            try:
                logging.info(f"Downloading face model: {url}")
                resp = requests.get(url, timeout=60)
                resp.raise_for_status()
                with open(path, "wb") as f:
                    f.write(resp.content)
            except Exception as e:
                logging.error(f"Failed to download face model {url}: {e}")
                return False
        return True

    def init(self) -> bool:
        if not (_CV2_AVAILABLE and _NUMPY_AVAILABLE):
            self._ready = False
            return False
        if not self._ensure_model_files():
            self._ready = False
            return False
        cfg = self.ctx.config
        try:
            self._detector = cv2.FaceDetectorYN_create(
                cfg.face_detector_model_path, "", (320, 320), 0.8, 0.3, 5000
            )
            self._recognizer = cv2.FaceRecognizerSF_create(cfg.face_recognizer_model_path, "")
            self._ready = True
            self._load_db()
        except Exception as e:
            logging.error(f"Face model init error: {e}")
            self._ready = False
        return self._ready

    # ---------------- face DB ----------------
    def _load_db(self) -> None:
        if not self._ready:
            return
        cfg = self.ctx.config
        try:
            if os.path.exists(cfg.faces_db_path) and os.path.exists(cfg.faces_npz_path):
                with open(cfg.faces_db_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("model") != FACE_MODEL:
                    logging.warning(
                        f"Stored face DB was built with '{data.get('model')}', not '{FACE_MODEL}' "
                        "— ignoring old data. Re-register faces with 'remember my face'."
                    )
                    return
                npz = np.load(cfg.faces_npz_path)
                names = data.get("names", [])
                encodings = [npz[f"enc_{i}"] for i in range(len(names))]
                with self._db_lock:
                    self._known_names = names
                    self._known_encodings = encodings
                logging.info(f"Loaded {len(names)} known face(s).")
        except Exception as e:
            logging.error(f"Face DB load error: {e}")

    def _save_db(self) -> None:
        if not self._ready:
            return
        cfg = self.ctx.config
        try:
            os.makedirs(cfg.faces_dir, exist_ok=True)
            with self._db_lock:
                names = list(self._known_names)
                encodings = list(self._known_encodings)
            with open(cfg.faces_db_path, "w", encoding="utf-8") as f:
                json.dump({"model": FACE_MODEL, "names": names}, f)
            np.savez(cfg.faces_npz_path, **{f"enc_{i}": enc for i, enc in enumerate(encodings)})
        except Exception as e:
            logging.error(f"Face DB save error: {e}")

    def known_names(self) -> list[str]:
        with self._db_lock:
            return list(self._known_names)

    def register_face(self, name: str, encoding: Any) -> None:
        cleaned = name.strip().title()
        with self._db_lock:
            if cleaned in self._known_names:
                self._known_encodings[self._known_names.index(cleaned)] = encoding
            else:
                self._known_names.append(cleaned)
                self._known_encodings.append(encoding)
        now = time.time()
        self._person_last_greeted[cleaned] = now
        self._last_greeted_name = cleaned
        self._last_greeted_time = now
        self._save_db()

    def forget_face(self, name: str) -> bool:
        cleaned = name.strip().title()
        with self._db_lock:
            if cleaned not in self._known_names:
                return False
            idx = self._known_names.index(cleaned)
            self._known_names.pop(idx)
            self._known_encodings.pop(idx)
        self._save_db()
        return True

    # ---------------- inference ----------------
    @staticmethod
    def _cosine_distance(a: Any, b: Any) -> float:
        va, vb = np.asarray(a), np.asarray(b)
        return float(1 - (np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))))

    def identify_face(self, encoding: Any) -> str | None:
        with self._db_lock:
            if not self._known_encodings:
                return None
            names = list(self._known_names)
            encodings = list(self._known_encodings)
        distances = [self._cosine_distance(encoding, known) for known in encodings]
        best_idx = int(np.argmin(distances))
        if distances[best_idx] < self.ctx.config.face_match_threshold:
            return names[best_idx]
        return None

    def _detect_raw_faces(self, frame: Any) -> Any:
        if not self._ready or self._detector is None:
            return None
        h, w = frame.shape[:2]
        with self._infer_lock:
            self._detector.setInputSize((w, h))
            try:
                _, faces = self._detector.detect(frame)
            except Exception as e:
                logging.error(f"Face detection error: {e}")
                return None
        return faces

    def detect_face_boxes(self, frame: Any) -> list[tuple[int, int, int, int]]:
        faces = self._detect_raw_faces(frame)
        if faces is None:
            return []
        boxes: list[tuple[int, int, int, int]] = []
        for f in faces:
            x, y, w, h = f[:4].astype(int)
            boxes.append((int(y), int(x + w), int(y + h), int(x)))
        return boxes

    def get_face_embeddings(self, frame: Any) -> list[Any]:
        if not self._ready or self._detector is None or self._recognizer is None:
            return []
        h, w = frame.shape[:2]
        embeddings: list[Any] = []
        with self._infer_lock:
            self._detector.setInputSize((w, h))
            try:
                _, faces = self._detector.detect(frame)
            except Exception as e:
                logging.error(f"Face detection error: {e}")
                return []
            if faces is None:
                return []
            for f in faces:
                try:
                    aligned = self._recognizer.alignCrop(frame, f)
                    embeddings.append(self._recognizer.feature(aligned).flatten())
                except Exception as e:
                    logging.error(f"Face embedding error: {e}")
        return embeddings

    def get_shared_frame(self) -> Any:
        deadline = time.time() + self.FRAME_WAIT_TIMEOUT
        while time.time() < deadline:
            with self._cam_lock:
                if self._latest_frame is not None:
                    return self._latest_frame.copy()
            time.sleep(0.05)
        return None

    # ---------------- background camera loop ----------------
    def start(self) -> threading.Thread | None:
        if not self._ready:
            logging.warning("Face recognition skipped — models not available.")
            self.ctx.callbacks.set_face_status("models unavailable")
            return None
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop_event.set()

    def _camera_loop(self) -> None:
        cb = self.ctx.callbacks
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            cb.set_face_status("no webcam found")
            logging.warning("Face camera: no webcam found.")
            return

        cb.set_face_status("active — watching…")
        logging.info("Face camera loop started.")

        recognize_every_n = 10
        frame_count = 0

        try:
            while self.ctx.running.is_set() and not self._stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.1)
                    continue

                frame_count += 1
                with self._cam_lock:
                    self._latest_frame = frame.copy()

                now = time.time()
                face_count = len(self.detect_face_boxes(frame))
                if face_count == 0:
                    cb.set_face_status("no face detected")
                    if self._last_face_seen_time > 0:
                        absent_for = now - self._last_face_seen_time
                        if absent_for >= self.ABSENCE_RESET_SECONDS:
                            self._last_greeted_name = None
                        if absent_for >= 2.0:
                            self._consecutive_unknown_checks = 0
                else:
                    self._last_face_seen_time = now
                    cb.set_face_status(f"{face_count} face(s) detected")
                    if frame_count % recognize_every_n == 0:
                        for encoding in self.get_face_embeddings(frame):
                            self._handle_face_encoding(encoding)

                time.sleep(0.03)
        finally:
            cap.release()
            with self._cam_lock:
                self._latest_frame = None
            cb.set_face_status("off")
            logging.info("Face camera loop stopped.")

    def _is_audio_busy(self) -> bool:
        tts = self.ctx.tts
        if tts is not None:
            if getattr(tts, "is_speaking", False):
                return True
            done_ev = getattr(tts, "speech_done_event", None)
            if done_ev is not None and not done_ev.is_set():
                return True
        voice = self.ctx.voice
        if voice is not None and voice.is_listen_busy():
            return True
        return False

    def _handle_face_encoding(self, encoding: Any) -> None:
        cb = self.ctx.callbacks
        tts = self.ctx.tts
        now = time.time()
        name = self.identify_face(encoding)

        if name is not None:
            self._consecutive_unknown_checks = 0
            last_for_person = self._person_last_greeted.get(name, 0.0)
            if (now - last_for_person) >= self.GREET_COOLDOWN_SECONDS:
                self._last_greeted_name = name
                self._last_greeted_time = now
                self._person_last_greeted[name] = now
                greeting = f"Hello {name}! Welcome back."
                cb.append_message("system", f"👁 Recognised: {name}")
                cb.trigger_live2d_greet(name)
                if (
                    bool(getattr(self.ctx.config, "face_auto_greet", False))
                    and tts is not None
                    and not self._is_audio_busy()
                ):
                    threading.Thread(
                        target=tts.speak,
                        args=(greeting,),
                        kwargs={"log_to_chat": False},
                        daemon=True,
                    ).start()
            return

        if not bool(getattr(self.ctx.config, "face_ask_unknown", False)):
            return
        voice = self.ctx.voice
        if voice is None or not getattr(voice, "voice_listen_active", False):
            self._consecutive_unknown_checks = 0
            return
        if self._awaiting_face_name.is_set() or self._is_audio_busy():
            return
        if (now - self._last_unknown_prompt_time) < self.UNKNOWN_FACE_COOLDOWN_SECONDS:
            return

        self._consecutive_unknown_checks += 1
        if self._consecutive_unknown_checks >= self.UNKNOWN_CONFIRM_FRAMES:
            self._consecutive_unknown_checks = 0
            self._last_unknown_prompt_time = now
            self._awaiting_face_name.set()
            cb.append_message("system", "👁 Unknown face detected — asking for name…")
            threading.Thread(target=self._ask_unknown_face_name, args=(encoding,), daemon=True).start()

    def _ask_unknown_face_name(self, encoding: Any) -> None:
        cb = self.ctx.callbacks
        tts = self.ctx.tts
        voice = self.ctx.voice
        try:
            if tts is None or voice is None:
                return
            tts.speak("Hello! I don't recognise you yet. What is your name?", log_to_chat=False)
            name_said = voice.listen(timeout=8, phrase_limit=5)
            if name_said and name_said not in ("", "cancel", "nothing", "nevermind"):
                name_said = strip_name_fillers(name_said)
                if name_said:
                    self.register_face(name_said, encoding)
                    cb.append_message("system", f"👁 New face registered: {name_said}")
                    tts.speak(
                        f"Nice to meet you, {name_said}! I'll remember you from now on.",
                        log_to_chat=False,
                    )
                else:
                    tts.speak(
                        "I didn't catch a name. No worries, you can tell me later.",
                        log_to_chat=False,
                    )
            else:
                tts.speak("No problem, feel free to tell me your name any time.", log_to_chat=False)
        finally:
            self._last_unknown_prompt_time = time.time()
            self._awaiting_face_name.clear()
