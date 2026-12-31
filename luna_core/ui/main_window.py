"""Main PyQt6 dashboard window (LunaApp)."""

from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

from PyQt6.QtCore import QBuffer, QByteArray, QIODevice, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtGui import QAction, QGuiApplication
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from live2d_stage import (
    LIVE2D_MODELS_DIR,
    LUNAR_SIGIL_ID,
    Live2DCharacterStage,
    discover_live2d_models,
    ensure_starter_model,
    is_lunar_sigil_path,
    parse_model_metadata,
)
from luna_core.brain.agent import list_ollama_models
from luna_core.config import (
    GEMINI_MODEL_OPTIONS,
    LUNA_QUOTES,
    PIPER_VOICE_OPTIONS,
    THEMES,
)
from luna_core.context import AppContext, UICallbacks
from luna_core.tools.apps import discover_desktop_apps, launch_app_by_query
from luna_core.tools.vision_tools import (
    capture_screen_jpeg,
    capture_webcam_jpeg,
    load_image_file_jpeg,
)
from luna_core.ui.dialogs import (
    confirm_clear_chat_dialog,
    confirm_power_dialog,
    show_list_popup,
    show_open_apps_popup,
    show_reminders_popup as open_reminders_popup,
)
from luna_core.ui.theme import (
    CHAT_VIEW_LIMIT,
    NAV_ITEMS,
    build_stylesheet,
    mode_colors,
)
from luna_core.ui.widgets import ChatView, ClickableRow, clear_layout


class LunaApp(QMainWindow):
    """Three-pane mystical desktop dashboard wired to AppContext via Qt signals."""

    sig_message = pyqtSignal(str, str)
    sig_mode = pyqtSignal(str)
    sig_status = pyqtSignal(str)
    sig_face = pyqtSignal(str)
    sig_voice_btn = pyqtSignal(bool)
    sig_voice_status = pyqtSignal(str)
    sig_wake_status = pyqtSignal(str)
    sig_lip_sync = pyqtSignal(object, int)
    sig_live2d_greet = pyqtSignal(str)
    sig_live2d_emotion = pyqtSignal(str)
    sig_live2d_model_ready = pyqtSignal(str)
    sig_data_changed = pyqtSignal()
    sig_capture_screen = pyqtSignal(object)
    sig_clipboard = pyqtSignal(object)
    sig_ollama_models = pyqtSignal(bool, object)

    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.cfg = ctx.config
        self.stores = ctx.stores

        self.setWindowTitle("Luna — Mystical Assistant")
        self.setMinimumSize(920, 640)
        screen = QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            init_w = max(920, min(1440, int(avail.width() * 0.94)))
            init_h = max(640, min(920, int(avail.height() * 0.92)))
        else:
            init_w, init_h = 1360, 860
        self.resize(init_w, init_h)

        self.accent = THEMES[self.cfg.theme]["accent"]
        self.accent2 = THEMES[self.cfg.theme]["accent2"]

        self.current_mode = "idle"
        self.current_page_key = "home"
        self.editing_memory_id: str | None = None
        self.quote_index = 0
        self.start_time = time.time()
        self._system_color: str | None = None
        self._closed = False
        self._pending_images: list[dict] = []

        # Bind backend callbacks to thread-safe signal emitters
        ctx.callbacks = UICallbacks(
            append_message=self.append_message,
            set_mode=self.set_mode,
            set_status=self.set_status,
            set_face_status=self.set_face_status,
            set_voice_chat_active=self.set_voice_chat_active,
            set_voice_status=lambda text: self._emit("sig_voice_status", text),
            set_wake_status=self.set_wake_status,
            start_lip_sync=self.start_lip_sync,
            stop_lip_sync=self.stop_lip_sync,
            trigger_live2d_greet=self.trigger_live2d_greet,
            trigger_live2d_emotion=lambda e: self._emit("sig_live2d_emotion", e),
            refresh_data=lambda: self._emit("sig_data_changed"),
            capture_screen=self._capture_screen_threadsafe,
            get_clipboard=self._get_clipboard_threadsafe,
            set_clipboard=self._set_clipboard_threadsafe,
        )

        self._build_layout()
        self._apply_theme()

        history = self.stores.chat.all()
        self.home_chat_view.set_history(history)
        self.chat_page_view.set_history(history)

        self.sig_message.connect(self._on_message)
        self.sig_mode.connect(self._on_mode)
        self.sig_status.connect(self._on_status)
        self.sig_face.connect(self._on_face)
        self.sig_voice_btn.connect(self._on_voice_btn)
        self.sig_voice_status.connect(self._on_voice_status)
        self.sig_wake_status.connect(self._on_wake_status)
        self.sig_lip_sync.connect(self._on_lip_sync)
        self.sig_live2d_greet.connect(self._on_live2d_greet)
        self.sig_live2d_emotion.connect(self._on_live2d_emotion)
        self.sig_live2d_model_ready.connect(self._on_live2d_model_ready)
        self.sig_data_changed.connect(self._on_data_changed)
        self.sig_capture_screen.connect(self._on_capture_screen)
        self.sig_clipboard.connect(self._on_clipboard)
        self.sig_ollama_models.connect(self._on_ollama_models_loaded)

        self._show_page("home")
        self._rotate_quote()
        self._tick_system_info()
        self._quote_timer = QTimer(self)
        self._quote_timer.timeout.connect(self._rotate_quote)
        self._quote_timer.start(9000)
        self._tick_timer = QTimer(self)
        self._tick_timer.timeout.connect(self._tick_system_info)
        self._tick_timer.start(1000)
        if self.ctx.voice is not None and self.ctx.voice.wake_word_enabled:
            QTimer.singleShot(800, self.ctx.voice.start_wake_word)
        QTimer.singleShot(1200, self._refresh_ollama_models)

    # ---------------- thread-safe API used by backend services ----------------
    def _emit(self, signal_name: str, *args) -> None:
        if self._closed:
            return
        try:
            getattr(self, signal_name).emit(*args)
        except RuntimeError:
            self._closed = True

    def append_message(self, role: str, text: str) -> None:
        self._emit("sig_message", role, text)

    def set_mode(self, mode: str) -> None:
        self._emit("sig_mode", mode)

    def set_status(self, text: str) -> None:
        self._emit("sig_status", text)

    def set_face_status(self, text: str) -> None:
        self._emit("sig_face", text)

    def set_voice_chat_active(self, active: bool) -> None:
        self._emit("sig_voice_btn", active)

    def set_wake_status(self, text: str) -> None:
        self._emit("sig_wake_status", text)

    def start_lip_sync(self, envelope, fps: int = 30) -> None:
        self._emit("sig_lip_sync", envelope, fps)

    def stop_lip_sync(self) -> None:
        self._emit("sig_lip_sync", None, 30)

    def trigger_live2d_greet(self, name: str) -> None:
        self._emit("sig_live2d_greet", name)

    # ---------------- signal slots (main thread) ----------------
    def _on_message(self, role: str, text: str) -> None:
        entry = self.stores.chat.append(role, text)
        self.home_chat_view.add_message(entry)
        self.chat_page_view.add_message(entry)
        self.update_overview()

    def _on_data_changed(self) -> None:
        self.update_overview()
        if self.current_page_key == "memories":
            self._render_memories()
        self._sync_trait_sliders()

    def _sync_trait_sliders(self) -> None:
        if hasattr(self, "humor_slider"):
            self.humor_slider.blockSignals(True)
            self.humor_slider.setValue(int(self.cfg.humor_level))
            self.humor_value_label.setText(f"{int(self.cfg.humor_level)}%")
            self.humor_slider.blockSignals(False)
        if hasattr(self, "directness_slider"):
            self.directness_slider.blockSignals(True)
            self.directness_slider.setValue(int(self.cfg.directness_level))
            self.directness_value_label.setText(f"{int(self.cfg.directness_level)}%")
            self.directness_slider.blockSignals(False)
        if hasattr(self, "speed_slider"):
            sv = max(75, min(135, int(round(float(self.cfg.speech_speed) * 100))))
            self.speed_slider.blockSignals(True)
            self.speed_slider.setValue(sv)
            self.speed_value_label.setText(f"{float(self.cfg.speech_speed):.2f}x")
            self.speed_slider.blockSignals(False)

    def _capture_screen_threadsafe(self) -> bytes | None:
        if self._closed:
            return None
        req: dict = {"bytes": None, "done": threading.Event()}
        if QThread.currentThread() == self.thread():
            self._on_capture_screen(req)
            return req["bytes"]
        self._emit("sig_capture_screen", req)
        req["done"].wait(timeout=2.0)
        return req["bytes"]

    def _on_capture_screen(self, req: dict) -> None:
        try:
            screen = QGuiApplication.primaryScreen()
            if screen is not None:
                pixmap = screen.grabWindow(0)
                if not pixmap.isNull():
                    ba = QByteArray()
                    buf = QBuffer(ba)
                    buf.open(QIODevice.OpenModeFlag.WriteOnly)
                    pixmap.save(buf, "PNG")
                    buf.close()
                    req["bytes"] = bytes(ba)
        except Exception as e:
            logging.error(f"Qt screen capture failed: {e}")
        finally:
            req["done"].set()

    def _get_clipboard_threadsafe(self) -> str | None:
        if self._closed:
            return None
        req: dict = {"op": "get", "result": None, "done": threading.Event()}
        if QThread.currentThread() == self.thread():
            self._on_clipboard(req)
            return req["result"]
        self._emit("sig_clipboard", req)
        req["done"].wait(timeout=1.5)
        return req["result"]

    def _set_clipboard_threadsafe(self, text: str) -> bool:
        if self._closed:
            return False
        req: dict = {"op": "set", "text": text, "result": False, "done": threading.Event()}
        if QThread.currentThread() == self.thread():
            self._on_clipboard(req)
            return bool(req["result"])
        self._emit("sig_clipboard", req)
        req["done"].wait(timeout=1.5)
        return bool(req["result"])

    def _on_clipboard(self, req: dict) -> None:
        try:
            cb = QGuiApplication.clipboard()
            if cb is not None:
                if req.get("op") == "get":
                    req["result"] = cb.text()
                else:
                    cb.setText(str(req.get("text", "")))
                    req["result"] = True
        except Exception as e:
            logging.error(f"Qt clipboard error: {e}")
        finally:
            req["done"].set()

    def _on_mode(self, mode: str) -> None:
        self.current_mode = mode
        color = mode_colors.get(mode, self.accent)
        self.mode_status_label.setText(f"✦ {mode.capitalize()} ✦")
        self._style_mode_label(color)
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.set_mode(mode)

    def _on_status(self, text: str) -> None:
        self.mode_status_label.setText(text)

    def _on_face(self, text: str) -> None:
        lbl = self.info_labels["camera"]
        lbl.setToolTip(text)
        short = str(text or "").strip()
        if short == "active — watching…":
            short = "watching"
        elif short == "no face detected":
            short = "no face"
        elif short == "models unavailable":
            short = "unavailable"
        elif short == "1 face(s) detected":
            short = "1 face"
        elif short.endswith("face(s) detected"):
            short = short.replace("face(s) detected", "faces").strip()
        lbl.setText(short)

    def _on_voice_btn(self, active: bool) -> None:
        self.voice_chat_btn.setChecked(active)

    def _on_voice_status(self, text: str) -> None:
        self.voice_status_label.setText(text)

    def _on_wake_status(self, text: str) -> None:
        if hasattr(self, "wake_status_label"):
            self.wake_status_label.setText(text)

    def _on_lip_sync(self, envelope, fps: int) -> None:
        if not hasattr(self, "live2d_stage"):
            return
        if envelope:
            self.live2d_stage.start_lip_sync(envelope, fps)
        else:
            self.live2d_stage.stop_lip_sync()

    def _on_live2d_greet(self, name: str) -> None:
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.on_user_greeted(name)

    def _on_live2d_emotion(self, emotion: str) -> None:
        if not hasattr(self, "live2d_stage"):
            return
        canvas = getattr(self.live2d_stage, "canvas", None)
        if canvas is None:
            return
        emo = str(emotion or "").strip().lower()
        motion_map = {
            "happy": "greet",
            "excited": "greet",
            "thinking": "action",
            "surprised": "head",
            "shy": "head",
            "calm": "body",
            "playful": "body",
            "sad": "body",
        }
        index_map = {
            "happy": 0,
            "excited": 1,
            "thinking": 2,
            "surprised": 3,
            "calm": 4,
            "playful": 5,
            "shy": 6,
            "sad": 7,
        }
        keyword_map = {
            "happy": ("happy", "smile", "joy", "glad"),
            "excited": ("excite", "sparkle", "star", "wow"),
            "thinking": ("think", "wonder", "serious"),
            "surprised": ("surprise", "shock", "astonish"),
            "calm": ("calm", "default", "neutral"),
            "playful": ("wink", "play", "smug", "tease"),
            "shy": ("shy", "blush", "embarrass"),
            "sad": ("sad", "sorry", "cry", "down"),
        }
        avail = getattr(canvas, "available_expressions", None)
        exprs = avail() if callable(avail) else []
        chosen = None
        if exprs:
            kws = keyword_map.get(emo, (emo,))
            for expr in exprs:
                el = str(expr).lower()
                if any(k in el for k in kws):
                    chosen = expr
                    break
            if chosen is None:
                chosen = exprs[index_map.get(emo, 0) % len(exprs)]
            canvas.set_expression(chosen, fadeout_ms=5500)
        bucket = motion_map.get(emo)
        if bucket and hasattr(canvas, "trigger_semantic_motion"):
            canvas.trigger_semantic_motion(bucket, force=False)
        if hasattr(self.live2d_stage, "activity_label") and emo:
            self.live2d_stage.activity_label.setText(f"✦ Feeling {emo}…")

    def _on_live2d_model_ready(self, model_path: str) -> None:
        if hasattr(self, "live2d_dl_btn"):
            self.live2d_dl_btn.setEnabled(True)
            self.live2d_dl_btn.setText("Download Starter (Mao)")
        if not model_path:
            self.append_message("error", "Failed to download the Mao Live2D starter model.")
            return
        self.cfg.apply({"live2d_model": model_path})
        self._refresh_live2d_model_combo(select_path=model_path)
        mk = self._model_settings_key(model_path)
        self.live2d_stage.set_outfit_mode(
            self.cfg.live2d_outfits.get(mk, "original"), reload_if_loaded=False
        )
        self.live2d_stage.set_hidden_parts(self.cfg.live2d_hidden_parts.get(mk, []))
        self.live2d_stage.load_model(model_path)
        self._refresh_live2d_accessory_toggles(model_path)
        self._refresh_live2d_outfit_toggle(model_path)
        self.append_message("system", "✨ Live2D starter model (Mao) is ready!")

    def _style_mode_label(self, color: str) -> None:
        self.mode_status_label.setStyleSheet(
            f"color: {color}; font-size: 12px; font-weight: bold;"
        )

    @staticmethod
    def _model_settings_key(model_path: str) -> str:
        if not model_path or is_lunar_sigil_path(model_path):
            return ""
        return Path(model_path).parent.name

    # ---------------- layout scaffolding ----------------
    def _resolve_initial_live2d_model(self) -> str:
        configured = self.cfg.live2d_model
        if is_lunar_sigil_path(configured):
            return LUNAR_SIGIL_ID
        if configured and os.path.exists(configured):
            return configured
        discovered = discover_live2d_models(LIVE2D_MODELS_DIR)
        if configured:
            for item in discovered:
                if item["name"] == configured:
                    return item["path"]
        return LUNAR_SIGIL_ID

    def _build_layout(self) -> None:
        central = QFrame()
        central.setObjectName("center")
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._nav_collapsed = self.cfg.nav_collapsed
        self._chat_collapsed = self.cfg.chat_collapsed
        self._saved_chat_width = self.cfg.chat_width

        self.left_sidebar = self._build_left_sidebar()
        root.addWidget(self.left_sidebar)

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.main_splitter.setChildrenCollapsible(False)
        self.main_splitter.setHandleWidth(6)

        self.live2d_wrap = QWidget()
        self.live2d_wrap.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        stage_lay = QVBoxLayout(self.live2d_wrap)
        stage_lay.setContentsMargins(12, 16, 4, 16)
        stage_lay.setSpacing(0)
        initial_model = self._resolve_initial_live2d_model()
        mk = self._model_settings_key(initial_model)
        self.live2d_stage = Live2DCharacterStage(
            model_path=initial_model,
            accent=self.accent,
            accent2=self.accent2,
            theme=self.cfg.theme,
            hidden_parts=self.cfg.live2d_hidden_parts.get(mk, []),
            outfit_mode=self.cfg.live2d_outfits.get(mk, "original"),
            eye_tracking=self.cfg.live2d_eye_tracking,
            idle_activities=self.cfg.live2d_idle_activities,
            lip_sync=self.cfg.live2d_lip_sync,
            backdrop_enabled=self.cfg.live2d_backdrop,
            compact=False,
        )
        self.live2d_stage.sig_backdrop_toggled.connect(self._on_live2d_backdrop_changed)
        stage_lay.addWidget(self.live2d_stage)
        self.main_splitter.addWidget(self.live2d_wrap)

        self.right_container = QWidget()
        right_lay = QHBoxLayout(self.right_container)
        right_lay.setContentsMargins(0, 0, 0, 0)
        right_lay.setSpacing(0)
        self.right_workspace = self._build_center()
        self.right_collapsed_strip = self._build_right_collapsed_strip()
        right_lay.addWidget(self.right_workspace, 1)
        right_lay.addWidget(self.right_collapsed_strip)
        self.main_splitter.addWidget(self.right_container)

        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)
        root.addWidget(self.main_splitter, 1)

        self._set_nav_collapsed(self._nav_collapsed, persist=False)
        self._set_chat_collapsed(self._chat_collapsed, persist=False)
        QTimer.singleShot(0, self._apply_initial_splitter_sizes)

    def _apply_initial_splitter_sizes(self) -> None:
        total = max(600, self.main_splitter.width())
        if self._chat_collapsed:
            self.main_splitter.setSizes([max(300, total - 46), 46])
        else:
            min_stage = min(440, max(260, total - 380))
            cw = max(360, min(self._saved_chat_width, total - min_stage))
            self.main_splitter.setSizes([max(min_stage, total - cw), cw])

    def _on_splitter_moved(self, _pos, _index) -> None:
        if not self._chat_collapsed:
            w = self.right_container.width()
            if w >= 360:
                self._saved_chat_width = w
                self.cfg.apply({"chat_width": w})

    def _apply_theme(self) -> None:
        QApplication.instance().setStyleSheet(build_stylesheet(self.accent, self.accent2))
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.set_accent(self.accent, self.accent2)
            self.live2d_stage.set_theme(self.cfg.theme)
        if self.current_mode == "idle":
            self._style_mode_label(self.accent)

    @staticmethod
    def _label(text: str, name: str | None = None, wrap: bool = False, align=None) -> QLabel:
        label = QLabel(text)
        if name:
            label.setObjectName(name)
        if wrap:
            label.setWordWrap(True)
        if align is not None:
            label.setAlignment(align)
        return label

    def _section_header(self, layout, text: str) -> None:
        layout.addSpacing(10)
        layout.addWidget(self._label(text, "h2"))
        layout.addSpacing(6)

    # ---------------- collapsible left command sidebar ----------------
    def _build_left_sidebar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("rail")
        bar.setFixedWidth(230)
        lay = QVBoxLayout(bar)
        self._nav_layout = lay
        lay.setContentsMargins(14, 18, 14, 14)
        lay.setSpacing(6)

        head = QHBoxLayout()
        head.setSpacing(6)
        self.brand_label = self._label("☾ Luna", "brand")
        head.addWidget(self.brand_label, 1)
        self.nav_collapse_btn = QPushButton("◀")
        self.nav_collapse_btn.setObjectName("collapseBtn")
        self.nav_collapse_btn.setFixedSize(30, 30)
        self.nav_collapse_btn.setToolTip("Collapse / expand navigation sidebar")
        self.nav_collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.nav_collapse_btn.clicked.connect(
            lambda: self._set_nav_collapsed(not self._nav_collapsed)
        )
        head.addWidget(self.nav_collapse_btn)
        lay.addLayout(head)

        self.brand_sub = self._label("Mystical Companion", "muted")
        lay.addWidget(self.brand_sub)
        lay.addSpacing(8)

        self.nav_buttons: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        group.setExclusive(True)
        for key, icon, name in NAV_ITEMS:
            btn = QPushButton(f"{icon}  {name}")
            btn.setObjectName("nav")
            btn.setCheckable(True)
            btn.setToolTip(name)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, k=key: self._show_page(k))
            group.addButton(btn)
            lay.addWidget(btn)
            self.nav_buttons[key] = btn

        self.nav_overview_box = QWidget()
        ov_lay = QVBoxLayout(self.nav_overview_box)
        ov_lay.setContentsMargins(0, 4, 0, 0)
        ov_lay.setSpacing(4)
        div_ov = QFrame()
        div_ov.setObjectName("divider")
        ov_lay.addWidget(div_ov)
        self._section_header(ov_lay, "◈  Today's Overview")
        self.overview_values: dict[str, QLabel] = {}
        for key, icon, name, handler in (
            ("tasks", "✅", "Tasks", self.show_tasks_popup),
            ("reminders", "🔔", "Reminders", self.show_reminders_popup),
            ("messages", "💬", "Messages", lambda: self._show_page("chat")),
            ("system", "⚙", "System", lambda: self._show_page("settings")),
        ):
            row = ClickableRow(icon, name)
            row.clicked.connect(handler)
            ov_lay.addWidget(row)
            self.overview_values[key] = row.value
        lay.addWidget(self.nav_overview_box)

        lay.addSpacing(4)
        div3 = QFrame()
        div3.setObjectName("divider")
        lay.addWidget(div3)
        lay.addSpacing(6)

        voice_btn = QPushButton("🎙  Voice Chat")
        voice_btn.setObjectName("qa")
        voice_btn.setCheckable(True)
        voice_btn.setToolTip("Toggle hands-free voice chat")
        voice_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        voice_btn.clicked.connect(self.qa_toggle_voice)
        self.voice_chat_btn = voice_btn
        lay.addWidget(voice_btn)

        self.nav_extra_qa = QWidget()
        qa_row = QHBoxLayout(self.nav_extra_qa)
        qa_row.setContentsMargins(0, 0, 0, 0)
        qa_row.setSpacing(6)
        for label, handler in (
            ("➕ Task", self.qa_create_task),
            ("🗂 Apps", self.qa_open_apps),
        ):
            btn = QPushButton(label)
            btn.setObjectName("qa")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(handler)
            qa_row.addWidget(btn, 1)
        lay.addWidget(self.nav_extra_qa)

        lay.addStretch(1)

        power_divider = QFrame()
        power_divider.setObjectName("divider")
        lay.addWidget(power_divider)
        lay.addSpacing(6)

        self.power_stack = QStackedWidget()
        self.power_stack.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        p_horiz = QWidget()
        ph_lay = QHBoxLayout(p_horiz)
        ph_lay.setContentsMargins(0, 0, 0, 0)
        ph_lay.setSpacing(6)
        p_vert = QWidget()
        pv_lay = QVBoxLayout(p_vert)
        pv_lay.setContentsMargins(0, 0, 0, 0)
        pv_lay.setSpacing(4)
        for icon, tip, action in (
            ("⏻", "Shutdown", "shutdown"),
            ("⟳", "Restart", "restart"),
            ("☾", "Sleep", "sleep"),
        ):
            for parent_lay in (ph_lay, pv_lay):
                pbtn = QPushButton(icon)
                pbtn.setObjectName("railPower")
                pbtn.setToolTip(tip)
                pbtn.setCursor(Qt.CursorShape.PointingHandCursor)
                pbtn.clicked.connect(lambda _=False, a=action: self._confirm_power(a))
                parent_lay.addWidget(pbtn, 1)
        self.power_stack.addWidget(p_horiz)
        self.power_stack.addWidget(p_vert)
        lay.addWidget(self.power_stack)
        return bar

    def _set_nav_collapsed(self, collapsed: bool, persist: bool = True) -> None:
        self._nav_collapsed = bool(collapsed)
        if self._nav_collapsed:
            self.left_sidebar.setFixedWidth(58)
            self._nav_layout.setContentsMargins(8, 16, 8, 12)
            self.nav_collapse_btn.setText("▶")
            self.brand_label.hide()
            self.brand_sub.hide()
            self.nav_overview_box.hide()
            self.nav_extra_qa.hide()
            self.power_stack.setCurrentIndex(1)
            self.power_stack.setFixedHeight(96)
            for key, icon, _name in NAV_ITEMS:
                self.nav_buttons[key].setText(icon)
                self.nav_buttons[key].setStyleSheet("text-align: center; padding: 10px 0;")
            self.voice_chat_btn.setText("🎙")
            self.voice_chat_btn.setStyleSheet("padding: 8px 0;")
        else:
            self.left_sidebar.setFixedWidth(230)
            self._nav_layout.setContentsMargins(14, 18, 14, 14)
            self.nav_collapse_btn.setText("◀")
            self.brand_label.show()
            self.brand_sub.show()
            self.nav_overview_box.show()
            self.nav_extra_qa.show()
            self.power_stack.setCurrentIndex(0)
            self.power_stack.setFixedHeight(32)
            for key, icon, name in NAV_ITEMS:
                self.nav_buttons[key].setText(f"{icon}  {name}")
                self.nav_buttons[key].setStyleSheet("")
            self.voice_chat_btn.setText("🎙  Voice Chat")
            self.voice_chat_btn.setStyleSheet("")
        if persist:
            self.cfg.apply({"nav_collapsed": self._nav_collapsed})

    # ---------------- collapsible right edge strip ----------------
    def _build_right_collapsed_strip(self) -> QFrame:
        strip = QFrame()
        strip.setObjectName("edgeStrip")
        strip.setFixedWidth(46)
        lay = QVBoxLayout(strip)
        lay.setContentsMargins(6, 16, 6, 14)
        lay.setSpacing(8)

        expand_btn = QPushButton("◀")
        expand_btn.setObjectName("collapseBtn")
        expand_btn.setFixedSize(32, 32)
        expand_btn.setToolTip("Expand chat & tools panel")
        expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        expand_btn.clicked.connect(lambda: self._set_chat_collapsed(False))
        lay.addWidget(expand_btn, alignment=Qt.AlignmentFlag.AlignCenter)

        div = QFrame()
        div.setObjectName("divider")
        lay.addWidget(div)

        for icon, tip, slot in (
            ("💬", "Open Chat", lambda: (self._set_chat_collapsed(False), self._show_page("home"))),
            ("🎙", "Speak to Luna", self._handle_mic),
        ):
            btn = QPushButton(icon)
            btn.setObjectName("railPower")
            btn.setFixedSize(32, 32)
            btn.setToolTip(tip)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(slot)
            lay.addWidget(btn, alignment=Qt.AlignmentFlag.AlignCenter)

        lay.addStretch(1)

        cfg_btn = QPushButton("⚙")
        cfg_btn.setObjectName("railPower")
        cfg_btn.setFixedSize(32, 32)
        cfg_btn.setToolTip("Open Settings")
        cfg_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cfg_btn.clicked.connect(
            lambda: (self._set_chat_collapsed(False), self._show_page("settings"))
        )
        lay.addWidget(cfg_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        return strip

    def _set_chat_collapsed(self, collapsed: bool, persist: bool = True) -> None:
        was_collapsed = getattr(self, "_chat_collapsed", False)
        self._chat_collapsed = bool(collapsed)
        total = max(600, self.main_splitter.width()) if hasattr(self, "main_splitter") else 1360
        if self._chat_collapsed:
            if not was_collapsed and self.right_container.width() >= 360:
                self._saved_chat_width = self.right_container.width()
            self.right_workspace.hide()
            self.right_collapsed_strip.show()
            self.right_container.setFixedWidth(46)
            self.main_splitter.setSizes([max(300, total - 46), 46])
        else:
            self.right_collapsed_strip.hide()
            self.right_workspace.show()
            self.right_container.setMinimumWidth(360)
            self.right_container.setMaximumWidth(960)
            self._apply_initial_splitter_sizes()
            QTimer.singleShot(0, self._apply_initial_splitter_sizes)
        if persist:
            self.cfg.apply({"chat_collapsed": self._chat_collapsed})

    # ---------------- top status strip ----------------
    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topBar")
        bar.setFixedHeight(44)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(10, 0, 8, 0)
        lay.setSpacing(6)

        self.mode_status_label = self._label("✦ Idle ✦")
        self._style_mode_label(self.accent)
        lay.addWidget(self.mode_status_label)
        lay.addStretch(1)

        self.info_labels: dict[str, QLabel] = {}
        cam_pill = QFrame()
        cam_pill.setObjectName("pill")
        cam_pill.setMaximumWidth(148)
        cam_lay = QHBoxLayout(cam_pill)
        cam_lay.setContentsMargins(8, 2, 8, 2)
        cam_lay.setSpacing(4)
        cam_lay.addWidget(self._label("👁", "tiny"))
        cam_val = self._label("—", "tiny")
        cam_val.setMaximumWidth(115)
        cam_lay.addWidget(cam_val)
        self.info_labels["camera"] = cam_val
        lay.addWidget(cam_pill)

        time_pill = QFrame()
        time_pill.setObjectName("pill")
        time_lay = QHBoxLayout(time_pill)
        time_lay.setContentsMargins(8, 2, 8, 2)
        time_lay.setSpacing(5)
        date_val = self._label("—", "tiny")
        time_val = self._label("—", "infoValue")
        time_lay.addWidget(date_val)
        time_lay.addWidget(self._label("·", "tiny"))
        time_lay.addWidget(time_val)
        self.info_labels["date"] = date_val
        self.info_labels["time"] = time_val
        self._time_pill = time_pill
        lay.addWidget(time_pill)

        collapse_chat_btn = QPushButton("▶")
        collapse_chat_btn.setObjectName("collapseBtn")
        collapse_chat_btn.setFixedSize(30, 30)
        collapse_chat_btn.setToolTip("Collapse chat for Full-Stage mode")
        collapse_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        collapse_chat_btn.clicked.connect(lambda: self._set_chat_collapsed(True))
        lay.addWidget(collapse_chat_btn)

        self.info_labels["mood"] = QLabel("Calm ♡")
        self.info_labels["uptime"] = QLabel("00:00:00")
        return bar

    # ---------------- right workspace column ----------------
    def _build_center(self) -> QFrame:
        center = QFrame()
        center.setObjectName("center")
        lay = QVBoxLayout(center)
        lay.setContentsMargins(6, 16, 14, 16)
        lay.setSpacing(10)

        lay.addWidget(self._build_top_bar())

        self.pages = QStackedWidget()
        self.page_index: dict[str, int] = {}
        for key, builder in (
            ("home", self._build_home_page),
            ("chat", self._build_chat_page),
            ("voice", self._build_voice_page),
            ("memories", self._build_memories_page),
            ("settings", self._build_settings_page),
        ):
            self.page_index[key] = self.pages.addWidget(builder())
        lay.addWidget(self.pages, 1)
        lay.addWidget(self._build_attachment_strip())
        lay.addWidget(self._build_input_bar())
        return center

    def _show_page(self, key: str) -> None:
        if getattr(self, "_chat_collapsed", False) and key != "home":
            self._set_chat_collapsed(False)
        self.pages.setCurrentIndex(self.page_index[key])
        self.nav_buttons[key].setChecked(True)
        self.current_page_key = key
        if key == "memories":
            self._render_memories()

    # ---------------- Home page ----------------
    def _build_home_page(self) -> QFrame:
        hero = QFrame()
        hero.setObjectName("hero")
        lay = QVBoxLayout(hero)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(8)

        greet_col = QVBoxLayout()
        greet_col.setSpacing(2)
        greet_row = QHBoxLayout()
        self.greeting_label = self._label(f"Hello {self.cfg.user_name}…  ♡", "greeting")
        greet_row.addWidget(self.greeting_label)
        greet_row.addStretch(1)
        self.home_clear_chat_btn = QPushButton("Clear")
        self.home_clear_chat_btn.setObjectName("dangerLink")
        self.home_clear_chat_btn.setToolTip("Clear chat history")
        self.home_clear_chat_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.home_clear_chat_btn.clicked.connect(self._confirm_clear_chat)
        greet_row.addWidget(self.home_clear_chat_btn)
        greet_col.addLayout(greet_row)
        self.quote_label = self._label("", "quote", wrap=True)
        greet_col.addWidget(self.quote_label)
        lay.addLayout(greet_col)

        preview = QFrame()
        preview.setObjectName("previewPanel")
        preview_lay = QVBoxLayout(preview)
        preview_lay.setContentsMargins(8, 8, 8, 8)
        self.home_chat_view = ChatView(limit=14)
        preview_lay.addWidget(self.home_chat_view)
        lay.addWidget(preview, 1)

        chips = QGridLayout()
        chips.setSpacing(6)
        for i, chip in enumerate(
            ["💭 Explain something", "💻 Help with coding", "📅 Plan my day", "🎲 Tell me a story"]
        ):
            btn = QPushButton(chip)
            btn.setObjectName("chip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _=False, t=chip: self._send_quick_prompt(t))
            chips.addWidget(btn, *divmod(i, 2))
        lay.addLayout(chips)
        return hero

    def _send_quick_prompt(self, chip_label: str) -> None:
        mapping = {
            "💭 Explain something": "Can you explain something interesting to me?",
            "💻 Help with coding": "I need help with coding.",
            "📅 Plan my day": "Help me plan my day.",
            "🎲 Tell me a story": "Tell me a short story.",
        }
        prompt = mapping.get(chip_label, chip_label)
        self.append_message("user", prompt)
        threading.Thread(
            target=self.ctx.agent.handle_input, args=(prompt,), daemon=True
        ).start()

    # ---------------- Chat page ----------------
    def _build_chat_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(self._label("Chat History", "h1"))
        header.addStretch(1)
        self.chat_clear_btn = QPushButton("Clear Chat")
        self.chat_clear_btn.setObjectName("danger")
        self.chat_clear_btn.setToolTip("Clear all chat history")
        self.chat_clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.chat_clear_btn.clicked.connect(self._confirm_clear_chat)
        header.addWidget(self.chat_clear_btn)
        lay.addLayout(header)
        wrap = QFrame()
        wrap.setObjectName("panel")
        wrap_lay = QVBoxLayout(wrap)
        wrap_lay.setContentsMargins(14, 14, 14, 14)
        self.chat_page_view = ChatView(limit=CHAT_VIEW_LIMIT)
        wrap_lay.addWidget(self.chat_page_view)
        lay.addWidget(wrap, 1)
        return page

    # ---------------- attachment strip & persistent input bar ----------------
    def _build_attachment_strip(self) -> QFrame:
        strip = QFrame()
        strip.setObjectName("pill")
        lay = QHBoxLayout(strip)
        lay.setContentsMargins(12, 4, 8, 4)
        lay.setSpacing(6)
        self.attachment_label = self._label("", "tiny")
        lay.addWidget(self.attachment_label, 1)
        clear_btn = QPushButton("✕")
        clear_btn.setObjectName("dangerLink")
        clear_btn.setFixedSize(22, 22)
        clear_btn.setToolTip("Remove attachment")
        clear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_btn.clicked.connect(self._clear_attachments)
        lay.addWidget(clear_btn)
        strip.hide()
        self.attachment_strip = strip
        return strip

    def _set_attachment(self, img_dict: dict) -> None:
        self._pending_images = [img_dict]
        label = img_dict.get("label", "Image")
        self.attachment_label.setText(f"🖼 {label} attached")
        self.attachment_strip.show()

    def _clear_attachments(self) -> None:
        self._pending_images = []
        if hasattr(self, "attachment_strip"):
            self.attachment_strip.hide()
            self.attachment_label.setText("")

    def _open_vision_menu(self) -> None:
        menu = QMenu(self)
        act_screen = QAction("🖥  Attach Screenshot", self)
        act_webcam = QAction("📷  Attach Webcam Snapshot", self)
        act_file = QAction("🖼  Attach Image File…", self)
        act_screen.triggered.connect(self._attach_screenshot)
        act_webcam.triggered.connect(self._attach_webcam)
        act_file.triggered.connect(self._attach_image_file)
        menu.addAction(act_screen)
        menu.addAction(act_webcam)
        menu.addAction(act_file)
        pos = self.vision_btn.mapToGlobal(self.vision_btn.rect().topLeft())
        menu.exec(pos)

    def _attach_screenshot(self) -> None:
        img, err = capture_screen_jpeg(self.ctx)
        if err or img is None:
            self.append_message("error", err or "Could not capture screenshot.")
            return
        self._set_attachment(img)

    def _attach_webcam(self) -> None:
        img, err = capture_webcam_jpeg(self.ctx)
        if err or img is None:
            self.append_message("error", err or "Could not capture webcam snapshot.")
            return
        self._set_attachment(img)

    def _attach_image_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Attach Image",
            os.path.expanduser("~"),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp *.gif);;All Files (*)",
        )
        if not path:
            return
        img, err = load_image_file_jpeg(path)
        if err or img is None:
            self.append_message("error", err or "Could not load image file.")
            return
        self._set_attachment(img)

    def _build_input_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("inputBar")
        bar.setFixedHeight(60)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(12, 8, 10, 8)
        lay.setSpacing(6)

        self.vision_btn = QPushButton("👁")
        self.vision_btn.setObjectName("roundBtnSmall")
        self.vision_btn.setFixedSize(36, 36)
        self.vision_btn.setToolTip("Attach screenshot, webcam snapshot, or image")
        self.vision_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.vision_btn.clicked.connect(self._open_vision_menu)
        lay.addWidget(self.vision_btn)

        self.chat_entry = QLineEdit()
        self.chat_entry.setObjectName("chatEntry")
        self.chat_entry.setPlaceholderText("Type your message...")
        self.chat_entry.returnPressed.connect(self._handle_send)
        lay.addWidget(self.chat_entry, 1)

        mute_fn = self.ctx.tts.mute if self.ctx.tts is not None else (lambda: None)
        for text, name, size, slot in (
            ("🔇", "roundBtnSmall", 36, mute_fn),
            ("🎙", "roundBtn", 42, self._handle_mic),
            ("➤", "roundBtnAccent", 42, self._handle_send),
        ):
            btn = QPushButton(text)
            btn.setObjectName(name)
            btn.setFixedSize(size, size)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(slot)
            lay.addWidget(btn)
        return bar

    def _handle_send(self) -> None:
        text = self.chat_entry.text().strip()
        imgs = list(self._pending_images)
        if not text and not imgs:
            return
        self.chat_entry.clear()
        self._clear_attachments()
        if imgs:
            label = imgs[0].get("label", "Image")
            prompt = text or "What do you see in this image?"
            display_user = f"[{label}] {prompt}"
            self.append_message("user", display_user)
            threading.Thread(
                target=self.ctx.agent.handle_input,
                kwargs={"command": prompt, "images": imgs},
                daemon=True,
            ).start()
        else:
            self.append_message("user", text)
            threading.Thread(
                target=self.ctx.agent.handle_input, args=(text,), daemon=True
            ).start()

    def _handle_mic(self) -> None:
        voice = self.ctx.voice
        if voice is None or voice.is_listen_busy():
            return
        threading.Thread(target=self._mic_worker, daemon=True).start()

    def _mic_worker(self) -> None:
        if self.ctx.voice is None:
            return
        cmd = self.ctx.voice.listen()
        if cmd and self.ctx.agent is not None:
            self.ctx.agent.handle_input(cmd, from_voice=True)

    # ---------------- Voice page ----------------
    def _build_voice_page(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        page = QWidget()
        page.setObjectName("transparent")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 8, 0)
        lay.setSpacing(0)
        lay.addWidget(self._label("Voice", "h1"))
        lay.addSpacing(4)
        lay.addWidget(
            self._label(
                "Choose the neural voice Luna speaks with (Piper TTS, fully offline once downloaded).",
                "muted",
                wrap=True,
            )
        )
        lay.addSpacing(14)

        box = self._settings_section(lay, "Assistant Voice")
        self.voice_menu = QComboBox()
        self.voice_menu.addItems(PIPER_VOICE_OPTIONS)
        self.voice_menu.setCurrentText(
            self.cfg.piper_voice
            if self.cfg.piper_voice in PIPER_VOICE_OPTIONS
            else PIPER_VOICE_OPTIONS[0]
        )
        box.addLayout(self._form_row("Voice", self.voice_menu, label_width=100))

        buttons = QHBoxLayout()
        apply_btn = QPushButton("Apply Voice")
        apply_btn.setObjectName("primary")
        apply_btn.clicked.connect(self._apply_voice)
        test_btn = QPushButton("🔊 Test Speech")
        test_btn.clicked.connect(self._test_speech)
        buttons.addWidget(apply_btn)
        buttons.addWidget(test_btn)
        buttons.addStretch(1)
        box.addLayout(buttons)

        tts_ready = self.ctx.tts is not None and self.ctx.tts.ready
        self.voice_status_label = self._label(
            "Voice ready ✓" if tts_ready else "Voice not ready — apply to download.", "tiny"
        )
        box.addWidget(self.voice_status_label)

        self.cb_speak_chat_replies = QCheckBox("Read chat replies aloud")
        self.cb_speak_chat_replies.setChecked(self.cfg.speak_chat_replies)
        self.cb_speak_chat_replies.toggled.connect(
            lambda checked: self.cfg.apply({"speak_chat_replies": bool(checked)})
        )
        box.addWidget(self.cb_speak_chat_replies)

        self.stt_engine_menu = QComboBox()
        stt_options = [
            ("Google (Online)", "google"),
            ("Vosk (Offline)", "vosk"),
            ("Faster-Whisper (Offline)", "faster_whisper"),
        ]
        for label, key in stt_options:
            self.stt_engine_menu.addItem(label, key)
        stt_idx = next((i for i, (_l, k) in enumerate(stt_options) if k == self.cfg.stt_engine), 0)
        self.stt_engine_menu.setCurrentIndex(stt_idx)
        self.stt_engine_menu.currentIndexChanged.connect(self._on_stt_engine_changed)
        box.addLayout(self._form_row("Speech Rec.", self.stt_engine_menu, label_width=100))

        speed_row = QHBoxLayout()
        speed_row.setSpacing(8)
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(75, 135)
        self.speed_slider.setValue(max(75, min(135, int(round(float(self.cfg.speech_speed) * 100)))))
        self.speed_value_label = self._label(f"{float(self.cfg.speech_speed):.2f}x", "tiny")
        self.speed_value_label.setFixedWidth(42)
        self.speed_slider.valueChanged.connect(self._on_speed_slider_changed)
        speed_row.addWidget(self.speed_slider, 1)
        speed_row.addWidget(self.speed_value_label)
        speed_wrap = QWidget()
        speed_wrap.setLayout(speed_row)
        speed_row.setContentsMargins(0, 0, 0, 0)
        box.addLayout(self._form_row("Speech Speed", speed_wrap, label_width=100))

        wake_box = self._settings_section(lay, "Wake Word (Offline)")
        wake_box.addWidget(
            self._label(
                "Runs locally with Vosk (no cloud audio while waiting). "
                "Say the wake phrase alone or followed by a command.",
                "muted",
                wrap=True,
            )
        )
        self.cb_wake_word = QCheckBox("Enable Wake Word")
        self.cb_wake_word.setChecked(self.cfg.wake_word_enabled)
        self.cb_wake_word.toggled.connect(self._on_wake_word_toggled)
        wake_box.addWidget(self.cb_wake_word)

        self.wake_word_entry = QLineEdit(self.cfg.wake_word)
        self.wake_word_entry.setPlaceholderText("hey luna")
        self.wake_word_entry.returnPressed.connect(self._save_wake_word)
        wake_box.addLayout(self._form_row("Wake Phrase", self.wake_word_entry, label_width=96))

        self.voice_timeout_menu = QComboBox()
        timeout_options = [
            ("15 seconds", 15),
            ("20 seconds", 20),
            ("30 seconds", 30),
            ("60 seconds", 60),
            ("Off (manual)", 0),
        ]
        for label, secs in timeout_options:
            self.voice_timeout_menu.addItem(label, secs)
        cur_idx = next(
            (i for i, (_l, s) in enumerate(timeout_options) if s == self.cfg.voice_idle_timeout),
            1,
        )
        self.voice_timeout_menu.setCurrentIndex(cur_idx)
        self.voice_timeout_menu.currentIndexChanged.connect(self._on_voice_timeout_changed)
        wake_box.addLayout(self._form_row("Auto-sleep", self.voice_timeout_menu, label_width=96))

        self.wake_response_menu = QComboBox()
        wake_response_options = [
            ("Voice reply (short)", "voice"),
            ("Chime + Voice", "chime_voice"),
            ("Chime only", "chime"),
            ("Silent", "silent"),
        ]
        for label, mode in wake_response_options:
            self.wake_response_menu.addItem(label, mode)
        wr_idx = next(
            (i for i, (_l, m) in enumerate(wake_response_options) if m == self.cfg.wake_response_mode),
            0,
        )
        self.wake_response_menu.setCurrentIndex(wr_idx)
        self.wake_response_menu.currentIndexChanged.connect(self._on_wake_response_changed)
        wake_box.addLayout(
            self._form_row("Wake Response", self.wake_response_menu, label_width=96)
        )

        wake_btns = QHBoxLayout()
        save_wake_btn = QPushButton("Save Wake Phrase")
        save_wake_btn.setObjectName("primary")
        save_wake_btn.clicked.connect(self._save_wake_word)
        wake_btns.addWidget(save_wake_btn)
        wake_btns.addStretch(1)
        wake_box.addLayout(wake_btns)

        voice = self.ctx.voice
        if voice is None or not voice.is_vosk_available():
            wake_initial = "Vosk not installed — run: pip install vosk"
        elif voice.wake_word_enabled:
            wake_initial = f"Starting listener for '{self.cfg.wake_word}'…"
        else:
            wake_initial = "Wake word off"
        self.wake_status_label = self._label(wake_initial, "tiny", wrap=True)
        wake_box.addWidget(self.wake_status_label)

        lay.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _test_speech(self) -> None:
        if self.ctx.tts is not None:
            threading.Thread(
                target=self.ctx.tts.speak,
                args=("Hello! This is how I sound.",),
                daemon=True,
            ).start()

    def _on_wake_word_toggled(self, checked: bool) -> None:
        if self.ctx.voice is not None:
            self.ctx.voice.set_wake_word_enabled(checked)

    def _on_voice_timeout_changed(self, index: int) -> None:
        if index < 0:
            return
        secs = self.voice_timeout_menu.itemData(index)
        if secs is not None:
            self.cfg.apply({"voice_idle_timeout": int(secs)})

    def _on_wake_response_changed(self, index: int) -> None:
        if index < 0:
            return
        mode = self.wake_response_menu.itemData(index)
        if mode:
            self.cfg.apply({"wake_response_mode": str(mode)})

    def _on_stt_engine_changed(self, index: int) -> None:
        if index < 0:
            return
        engine = self.stt_engine_menu.itemData(index)
        if engine:
            self.cfg.apply({"stt_engine": str(engine)})

    def _on_speed_slider_changed(self, value: int) -> None:
        speed = round(value / 100.0, 2)
        self.speed_value_label.setText(f"{speed:.2f}x")
        self.cfg.apply({"speech_speed": speed})

    def _on_humor_slider_changed(self, value: int) -> None:
        self.humor_value_label.setText(f"{int(value)}%")
        self.cfg.apply({"humor_level": int(value)})

    def _on_directness_slider_changed(self, value: int) -> None:
        self.directness_value_label.setText(f"{int(value)}%")
        self.cfg.apply({"directness_level": int(value)})

    def _save_wake_word(self) -> None:
        phrase = self.wake_word_entry.text().strip().lower() or "hey luna"
        self.wake_word_entry.setText(phrase)
        self.cfg.apply({"wake_word": phrase})
        if self.ctx.voice is not None and self.ctx.voice.wake_word_enabled:
            self.set_wake_status(f"Listening for '{self.cfg.wake_word}' ✓")
        else:
            self.set_wake_status(f"Saved phrase '{self.cfg.wake_word}' (wake word off)")

    def _apply_voice(self) -> None:
        chosen = self.voice_menu.currentText()
        self.voice_status_label.setText("Downloading & applying voice…")

        def worker() -> None:
            ok = self.ctx.tts.reload_voice(chosen) if self.ctx.tts is not None else False
            self._emit(
                "sig_voice_status",
                "Voice ready ✓" if ok else "Failed to load voice — check your connection.",
            )

        threading.Thread(target=worker, daemon=True).start()

    # ---------------- Memories page ----------------
    def _build_memories_page(self) -> QWidget:
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(0, 4, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._label("Memories", "h1"))
        lay.addSpacing(4)
        lay.addWidget(
            self._label(
                "Things Luna remembers about you — she uses these to personalize her answers.",
                "muted",
            )
        )
        lay.addSpacing(10)

        add_wrap = QFrame()
        add_wrap.setObjectName("panel")
        add_lay = QVBoxLayout(add_wrap)
        add_lay.setContentsMargins(14, 14, 14, 14)
        add_lay.setSpacing(8)
        self.memory_input = QPlainTextEdit()
        self.memory_input.setFixedHeight(70)
        add_lay.addWidget(self.memory_input)
        buttons = QHBoxLayout()
        self.memory_save_btn = QPushButton("Save Memory")
        self.memory_save_btn.setObjectName("primary")
        self.memory_save_btn.clicked.connect(self._save_memory)
        cancel_btn = QPushButton("Cancel Edit")
        cancel_btn.clicked.connect(self._cancel_memory_edit)
        buttons.addWidget(self.memory_save_btn)
        buttons.addWidget(cancel_btn)
        buttons.addStretch(1)
        add_lay.addLayout(buttons)
        lay.addWidget(add_wrap)
        lay.addSpacing(14)

        list_wrap = QFrame()
        list_wrap.setObjectName("panel")
        list_lay = QVBoxLayout(list_wrap)
        list_lay.setContentsMargins(10, 10, 10, 10)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("transparent")
        self.memories_layout = QVBoxLayout(body)
        self.memories_layout.setContentsMargins(2, 2, 2, 2)
        self.memories_layout.setSpacing(10)
        scroll.setWidget(body)
        list_lay.addWidget(scroll)
        lay.addWidget(list_wrap, 1)
        self._render_memories()
        return page

    def _render_memories(self) -> None:
        clear_layout(self.memories_layout)
        memories = self.stores.memories.all()
        if not memories:
            self.memories_layout.addWidget(
                self._label(
                    "No memories yet — add one above.", "muted", align=Qt.AlignmentFlag.AlignCenter
                )
            )
        else:
            for mem in reversed(memories):
                self.memories_layout.addWidget(self._memory_card(mem))
        self.memories_layout.addStretch(1)

    def _memory_card(self, mem: dict) -> QFrame:
        card = QFrame()
        card.setObjectName("inner")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(12, 10, 12, 8)
        lay.setSpacing(4)
        text = self._label(mem["text"], wrap=True)
        text.setTextFormat(Qt.TextFormat.PlainText)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(text)

        meta = QHBoxLayout()
        meta.addWidget(self._label(mem.get("created_at", "")[:16].replace("T", " "), "tiny"))
        meta.addStretch(1)
        edit_btn = QPushButton("Edit")
        edit_btn.setObjectName("link")
        edit_btn.clicked.connect(lambda _=False, m=mem: self._edit_memory(m))
        delete_btn = QPushButton("Delete")
        delete_btn.setObjectName("dangerLink")
        delete_btn.clicked.connect(lambda _=False, m=mem: self._delete_memory(m))
        meta.addWidget(edit_btn)
        meta.addWidget(delete_btn)
        lay.addLayout(meta)
        return card

    def _save_memory(self) -> None:
        text = self.memory_input.toPlainText().strip()
        if not text:
            return
        if self.editing_memory_id:
            self.stores.memories.update(self.editing_memory_id, text)
            self.editing_memory_id = None
            self.memory_save_btn.setText("Save Memory")
        else:
            self.stores.memories.add(text)
        self.memory_input.clear()
        self._render_memories()

    def _edit_memory(self, mem: dict) -> None:
        self.editing_memory_id = mem["id"]
        self.memory_input.setPlainText(mem["text"])
        self.memory_save_btn.setText("Update Memory")

    def _cancel_memory_edit(self) -> None:
        self.editing_memory_id = None
        self.memory_input.clear()
        self.memory_save_btn.setText("Save Memory")

    def _delete_memory(self, mem: dict) -> None:
        self.stores.memories.delete(mem["id"])
        self._render_memories()

    # ---------------- Settings page ----------------
    def _settings_section(self, parent_layout, title: str) -> QVBoxLayout:
        box = QFrame()
        box.setObjectName("panel")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.setSpacing(6)
        outer.addWidget(self._label(title, "sectionTitle"))
        inner = QVBoxLayout()
        inner.setSpacing(10)
        outer.addLayout(inner)
        parent_layout.addWidget(box)
        parent_layout.addSpacing(8)
        return inner

    def _form_row(self, label: str, widget: QWidget, label_width: int = 140) -> QHBoxLayout:
        row = QHBoxLayout()
        caption = self._label(label, "muted")
        caption.setFixedWidth(label_width)
        row.addWidget(caption)
        row.addWidget(widget, 1)
        return row

    def _build_settings_page(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("transparent")
        lay = QVBoxLayout(body)
        lay.setContentsMargins(0, 4, 8, 0)
        lay.setSpacing(0)
        lay.addWidget(self._label("Settings", "h1"))
        lay.addSpacing(14)

        api_box = self._settings_section(lay, "API & Profile")
        self.settings_entries: dict[str, QLineEdit] = {}
        field_values = {
            "gemini_api_key": self.cfg.gemini_api_key,
            "weather_api_key": self.cfg.weather_api_key,
            "home_city": self.cfg.home_city,
            "user_name": self.cfg.user_name,
        }
        for key, label, secret in [
            ("gemini_api_key", "Gemini API Key", True),
            ("weather_api_key", "Weather API Key", True),
            ("home_city", "Home City", False),
            ("user_name", "Your Name", False),
        ]:
            entry = QLineEdit(field_values.get(key, ""))
            if secret:
                entry.setEchoMode(QLineEdit.EchoMode.Password)
            api_box.addLayout(self._form_row(label, entry))
            self.settings_entries[key] = entry
        self.gemini_model_combo = QComboBox()
        self.gemini_model_combo.setEditable(True)
        model_choices = list(GEMINI_MODEL_OPTIONS)
        if self.cfg.gemini_model and self.cfg.gemini_model not in model_choices:
            model_choices.insert(0, self.cfg.gemini_model)
        self.gemini_model_combo.addItems(model_choices)
        self.gemini_model_combo.setCurrentText(self.cfg.gemini_model)
        api_box.addLayout(self._form_row("Gemini Model", self.gemini_model_combo))

        self.llm_provider_combo = QComboBox()
        provider_options = [("Gemini (Cloud)", "gemini"), ("Ollama (Local)", "ollama")]
        for label, key in provider_options:
            self.llm_provider_combo.addItem(label, key)
        p_idx = next(
            (i for i, (_l, k) in enumerate(provider_options) if k == self.cfg.llm_provider), 0
        )
        self.llm_provider_combo.setCurrentIndex(p_idx)
        api_box.addLayout(self._form_row("AI Provider", self.llm_provider_combo))

        self.ollama_url_entry = QLineEdit(self.cfg.ollama_base_url)
        api_box.addLayout(self._form_row("Ollama URL", self.ollama_url_entry))

        ollama_model_row = QHBoxLayout()
        ollama_model_row.setSpacing(6)
        self.ollama_model_combo = QComboBox()
        self.ollama_model_combo.setEditable(True)
        self.ollama_model_combo.addItem(self.cfg.ollama_model)
        self.ollama_model_combo.setCurrentText(self.cfg.ollama_model)
        ollama_model_row.addWidget(self.ollama_model_combo, 1)
        self.ollama_refresh_btn = QPushButton("↻")
        self.ollama_refresh_btn.setFixedWidth(36)
        self.ollama_refresh_btn.setToolTip("Refresh pulled Ollama models")
        self.ollama_refresh_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.ollama_refresh_btn.clicked.connect(self._refresh_ollama_models)
        ollama_model_row.addWidget(self.ollama_refresh_btn)
        ollama_model_wrap = QWidget()
        ollama_model_wrap.setLayout(ollama_model_row)
        ollama_model_row.setContentsMargins(0, 0, 0, 0)
        api_box.addLayout(self._form_row("Ollama Model", ollama_model_wrap))

        self.ollama_vision_combo = QComboBox()
        self.ollama_vision_combo.setEditable(True)
        self.ollama_vision_combo.addItem("")
        if self.cfg.ollama_vision_model:
            self.ollama_vision_combo.addItem(self.cfg.ollama_vision_model)
        self.ollama_vision_combo.setCurrentText(self.cfg.ollama_vision_model)
        self.ollama_vision_combo.setToolTip("Optional local vision model (e.g. moondream, qwen2.5vl:3b)")
        api_box.addLayout(self._form_row("Ollama Vision", self.ollama_vision_combo))

        self.ollama_status_label = self._label("Checking Ollama…", "tiny")
        api_box.addWidget(self.ollama_status_label)

        self.cb_local_nlu = QCheckBox("Fast Local Brain (zero-LLM commands)")
        self.cb_local_nlu.setChecked(self.cfg.local_nlu_enabled)
        self.cb_local_nlu.toggled.connect(
            lambda checked: self.cfg.apply({"local_nlu_enabled": bool(checked)})
        )
        api_box.addWidget(self.cb_local_nlu)

        self.cb_fallback_gemini = QCheckBox("Backup: fallback to Gemini if Ollama is offline")
        self.cb_fallback_gemini.setChecked(self.cfg.fallback_to_gemini)
        self.cb_fallback_gemini.toggled.connect(
            lambda checked: self.cfg.apply({"fallback_to_gemini": bool(checked)})
        )
        api_box.addWidget(self.cb_fallback_gemini)
        save_row = QHBoxLayout()
        save_row.addStretch(1)
        save_btn = QPushButton("Save API Settings")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(self._save_api_settings)
        save_row.addWidget(save_btn)
        api_box.addLayout(save_row)

        traits_box = self._settings_section(lay, "Personality & Fluency")
        humor_row = QHBoxLayout()
        humor_row.setSpacing(8)
        self.humor_slider = QSlider(Qt.Orientation.Horizontal)
        self.humor_slider.setRange(0, 100)
        self.humor_slider.setValue(int(self.cfg.humor_level))
        self.humor_value_label = self._label(f"{int(self.cfg.humor_level)}%", "tiny")
        self.humor_value_label.setFixedWidth(40)
        self.humor_slider.valueChanged.connect(self._on_humor_slider_changed)
        humor_row.addWidget(self.humor_slider, 1)
        humor_row.addWidget(self.humor_value_label)
        humor_wrap = QWidget()
        humor_wrap.setLayout(humor_row)
        humor_row.setContentsMargins(0, 0, 0, 0)
        traits_box.addLayout(self._form_row("Humor / Wit", humor_wrap))

        dir_row = QHBoxLayout()
        dir_row.setSpacing(8)
        self.directness_slider = QSlider(Qt.Orientation.Horizontal)
        self.directness_slider.setRange(0, 100)
        self.directness_slider.setValue(int(self.cfg.directness_level))
        self.directness_value_label = self._label(f"{int(self.cfg.directness_level)}%", "tiny")
        self.directness_value_label.setFixedWidth(40)
        self.directness_slider.valueChanged.connect(self._on_directness_slider_changed)
        dir_row.addWidget(self.directness_slider, 1)
        dir_row.addWidget(self.directness_value_label)
        dir_wrap = QWidget()
        dir_wrap.setLayout(dir_row)
        dir_row.setContentsMargins(0, 0, 0, 0)
        traits_box.addLayout(self._form_row("Directness", dir_wrap))
        traits_box.addWidget(
            self._label(
                "You can also adjust these by voice, e.g. 'set humor to 75%' or 'speak faster'.",
                "muted",
                wrap=True,
            )
        )
        self.cb_sentinel = QCheckBox("Proactive System Sentinel (battery & RAM alerts)")
        self.cb_sentinel.setToolTip(
            "Proactive System Sentinel — warns when battery is low or memory usage is high."
        )
        self.cb_sentinel.setChecked(self.cfg.sentinel_enabled)
        self.cb_sentinel.toggled.connect(
            lambda checked: self.cfg.apply({"sentinel_enabled": bool(checked)})
        )
        traits_box.addWidget(self.cb_sentinel)

        cam_box = self._settings_section(lay, "Camera & Face Recognition")
        self.cb_face_auto_greet = QCheckBox("Auto-greet recognized faces on camera")
        self.cb_face_auto_greet.setToolTip(
            "Speak a greeting when the camera recognises a known face (with cooldown)."
        )
        self.cb_face_auto_greet.setChecked(self.cfg.face_auto_greet)
        self.cb_face_auto_greet.toggled.connect(
            lambda checked: self.cfg.apply({"face_auto_greet": bool(checked)})
        )
        cam_box.addWidget(self.cb_face_auto_greet)

        self.cb_face_ask_unknown = QCheckBox("Ask unknown faces for name (Voice Chat only)")
        self.cb_face_ask_unknown.setToolTip(
            "Only asks unknown faces for their name when Voice Chat is actively listening."
        )
        self.cb_face_ask_unknown.setChecked(self.cfg.face_ask_unknown)
        self.cb_face_ask_unknown.toggled.connect(
            lambda checked: self.cfg.apply({"face_ask_unknown": bool(checked)})
        )
        cam_box.addWidget(self.cb_face_ask_unknown)
        cam_box.addWidget(
            self._label(
                "Camera recognition still works quietly in the background and for 'who am I?' / 'remember my face'.",
                "muted",
                wrap=True,
            )
        )

        theme_box = self._settings_section(lay, "Appearance")
        self.theme_menu = QComboBox()
        self.theme_menu.addItems([t["name"] for t in THEMES.values()])
        self.theme_menu.setCurrentText(THEMES[self.cfg.theme]["name"])
        self.theme_menu.textActivated.connect(self._on_theme_selected)
        theme_box.addLayout(self._form_row("Theme", self.theme_menu))

        l2d_box = self._settings_section(lay, "Live2D Character")
        self.live2d_model_combo = QComboBox()
        self.live2d_model_combo.currentIndexChanged.connect(self._on_live2d_model_selected)
        l2d_box.addLayout(self._form_row("Active Model", self.live2d_model_combo))
        self._refresh_live2d_model_combo(select_path=self._resolve_initial_live2d_model())

        btn_row = QHBoxLayout()
        browse_btn = QPushButton("Browse .model3.json…")
        browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        browse_btn.clicked.connect(self._browse_live2d_model)
        btn_row.addWidget(browse_btn)

        self.live2d_dl_btn = QPushButton("Download Starter (Mao)")
        self.live2d_dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.live2d_dl_btn.clicked.connect(self._download_starter_live2d)
        btn_row.addWidget(self.live2d_dl_btn)
        btn_row.addStretch(1)
        l2d_box.addLayout(btn_row)

        self.cb_l2d_eye = QCheckBox("Eye && Cursor Tracking")
        self.cb_l2d_eye.setChecked(self.cfg.live2d_eye_tracking)
        self.cb_l2d_eye.toggled.connect(self._on_live2d_eye_toggled)
        l2d_box.addWidget(self.cb_l2d_eye)

        self.cb_l2d_idle = QCheckBox("Idle Live Activities")
        self.cb_l2d_idle.setChecked(self.cfg.live2d_idle_activities)
        self.cb_l2d_idle.toggled.connect(self._on_live2d_idle_toggled)
        l2d_box.addWidget(self.cb_l2d_idle)

        self.cb_l2d_lip = QCheckBox("Audio Lip-Sync (Piper TTS)")
        self.cb_l2d_lip.setChecked(self.cfg.live2d_lip_sync)
        self.cb_l2d_lip.toggled.connect(self._on_live2d_lip_toggled)
        l2d_box.addWidget(self.cb_l2d_lip)

        self.cb_l2d_backdrop = QCheckBox("Mystical Stage Backdrop")
        self.cb_l2d_backdrop.setChecked(self.cfg.live2d_backdrop)
        self.cb_l2d_backdrop.toggled.connect(self._on_live2d_backdrop_toggled)
        l2d_box.addWidget(self.cb_l2d_backdrop)

        self.l2d_accessories_wrap = QWidget()
        acc_lay = QHBoxLayout(self.l2d_accessories_wrap)
        acc_lay.setContentsMargins(0, 2, 0, 2)
        acc_lay.setSpacing(12)
        acc_caption = self._label("Accessories", "muted")
        acc_caption.setFixedWidth(96)
        acc_lay.addWidget(acc_caption)
        self.l2d_accessories_checks_lay = QHBoxLayout()
        self.l2d_accessories_checks_lay.setSpacing(12)
        acc_lay.addLayout(self.l2d_accessories_checks_lay)
        acc_lay.addStretch(1)
        l2d_box.addWidget(self.l2d_accessories_wrap)
        self.l2d_accessory_cbs: dict[str, QCheckBox] = {}
        self._refresh_live2d_accessory_toggles(self._resolve_initial_live2d_model())

        self.l2d_outfit_wrap = QWidget()
        outfit_lay = QHBoxLayout(self.l2d_outfit_wrap)
        outfit_lay.setContentsMargins(0, 2, 0, 2)
        outfit_lay.setSpacing(12)
        outfit_caption = self._label("Outfit", "muted")
        outfit_caption.setFixedWidth(96)
        outfit_lay.addWidget(outfit_caption)
        self.cb_l2d_gothic_outfit = QCheckBox("Gothic (theme-matched)")
        self.cb_l2d_gothic_outfit.setToolTip(
            "Recolored gothic outfit that automatically matches the active app theme"
        )
        self.cb_l2d_gothic_outfit.toggled.connect(self._on_live2d_outfit_toggled)
        outfit_lay.addWidget(self.cb_l2d_gothic_outfit)
        outfit_lay.addStretch(1)
        l2d_box.addWidget(self.l2d_outfit_wrap)
        self._outfit_model_key = ""
        self._refresh_live2d_outfit_toggle(self._resolve_initial_live2d_model())

        l2d_box.addWidget(
            self._label(
                f"Drop any Cubism 3/4 Live2D model folder into '{LIVE2D_MODELS_DIR}/' "
                "or click Browse to load your own Live2D model.",
                "muted",
                wrap=True,
            )
        )

        sys_box = self._settings_section(lay, "System")
        sys_box.addWidget(
            self._label(
                "Use the power icons at the bottom of the left sidebar to shut down, "
                "restart, or sleep this computer.",
                "muted",
                wrap=True,
            )
        )
        lay.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _refresh_ollama_models(self) -> None:
        url = (
            self.ollama_url_entry.text().strip()
            if hasattr(self, "ollama_url_entry")
            else self.cfg.ollama_base_url
        ) or self.cfg.ollama_base_url

        def worker() -> None:
            running, models = list_ollama_models(url)
            self._emit("sig_ollama_models", running, models)

        threading.Thread(target=worker, daemon=True).start()

    def _on_ollama_models_loaded(self, running: bool, models: list) -> None:
        if not hasattr(self, "ollama_status_label"):
            return
        if running:
            self.ollama_status_label.setText(f"Ollama running ({len(models)} model(s)) ✓")
            cur_text = self.ollama_model_combo.currentText().strip() or self.cfg.ollama_model
            self.ollama_model_combo.blockSignals(True)
            self.ollama_model_combo.clear()
            for name in models:
                self.ollama_model_combo.addItem(name)
            if cur_text and cur_text not in models:
                self.ollama_model_combo.insertItem(0, cur_text)
            self.ollama_model_combo.setCurrentText(cur_text)
            self.ollama_model_combo.blockSignals(False)

            cur_vis = self.ollama_vision_combo.currentText().strip()
            self.ollama_vision_combo.blockSignals(True)
            self.ollama_vision_combo.clear()
            self.ollama_vision_combo.addItem("")
            for name in models:
                self.ollama_vision_combo.addItem(name)
            if cur_vis and cur_vis not in models:
                self.ollama_vision_combo.addItem(cur_vis)
            self.ollama_vision_combo.setCurrentText(cur_vis)
            self.ollama_vision_combo.blockSignals(False)
        else:
            self.ollama_status_label.setText("Ollama offline")

    def _save_api_settings(self) -> None:
        vals = {k: e.text().strip() for k, e in self.settings_entries.items()}
        if hasattr(self, "gemini_model_combo"):
            model = self.gemini_model_combo.currentText().strip()
            if model:
                vals["gemini_model"] = model
        if hasattr(self, "llm_provider_combo"):
            provider = self.llm_provider_combo.currentData()
            if provider:
                vals["llm_provider"] = str(provider)
        if hasattr(self, "ollama_url_entry"):
            vals["ollama_base_url"] = self.ollama_url_entry.text().strip()
        if hasattr(self, "ollama_model_combo"):
            vals["ollama_model"] = self.ollama_model_combo.currentText().strip()
        if hasattr(self, "ollama_vision_combo"):
            vals["ollama_vision_model"] = self.ollama_vision_combo.currentText().strip()
        self.cfg.apply(vals)
        self.greeting_label.setText(f"Hello {self.cfg.user_name}…  ♡")
        self.append_message("system", "⚙ Settings saved.")
        self._refresh_ollama_models()

    def _on_theme_selected(self, display_name: str) -> None:
        key = next((k for k, v in THEMES.items() if v["name"] == display_name), self.cfg.theme)
        self.accent = THEMES[key]["accent"]
        self.accent2 = THEMES[key]["accent2"]
        self.cfg.apply({"theme": key})
        self._apply_theme()

    def _toggle_live2d_compact(self, compact: bool) -> None:
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.set_compact(compact)
        if hasattr(self, "live2d_wrap"):
            self.live2d_wrap.updateGeometry()
            self.centralWidget().layout().activate()
        self.cfg.apply({"live2d_compact": bool(compact)})

    def _refresh_live2d_model_combo(self, select_path: str | None = None) -> None:
        if not hasattr(self, "live2d_model_combo"):
            return
        self.live2d_model_combo.blockSignals(True)
        self.live2d_model_combo.clear()
        items = [{"name": "✦ Lunar Sigil (Built-in)", "path": LUNAR_SIGIL_ID}]
        items.extend(discover_live2d_models(LIVE2D_MODELS_DIR))
        known_paths = {it["path"] for it in items}
        if (
            select_path
            and not is_lunar_sigil_path(select_path)
            and os.path.exists(select_path)
            and str(Path(select_path).resolve()) not in known_paths
        ):
            items.append(
                {
                    "name": f"{Path(select_path).parent.name} (custom)",
                    "path": str(Path(select_path).resolve()),
                }
            )
        for it in items:
            self.live2d_model_combo.addItem(it["name"], it["path"])
        if select_path:
            target = (
                LUNAR_SIGIL_ID
                if is_lunar_sigil_path(select_path)
                else str(Path(select_path).resolve())
            )
            for i in range(self.live2d_model_combo.count()):
                if self.live2d_model_combo.itemData(i) == target:
                    self.live2d_model_combo.setCurrentIndex(i)
                    break
        self.live2d_model_combo.blockSignals(False)

    def _refresh_live2d_accessory_toggles(self, model_path: str) -> None:
        if not hasattr(self, "l2d_accessories_wrap"):
            return
        clear_layout(self.l2d_accessories_checks_lay)
        self.l2d_accessory_cbs = {}
        if not model_path or is_lunar_sigil_path(model_path) or not os.path.exists(model_path):
            self.l2d_accessories_wrap.hide()
            return
        parts = parse_model_metadata(model_path).get("toggleable_parts") or []
        if not parts:
            self.l2d_accessories_wrap.hide()
            return
        model_key = self._model_settings_key(model_path)
        hidden = set(self.cfg.live2d_hidden_parts.get(model_key, []))
        for item in parts:
            part_id = item["part_id"]
            cb = QCheckBox(item["label"])
            cb.setChecked(part_id not in hidden)
            cb.toggled.connect(
                lambda checked, mk=model_key, pid=part_id: self._on_live2d_accessory_toggled(
                    mk, pid, checked
                )
            )
            self.l2d_accessories_checks_lay.addWidget(cb)
            self.l2d_accessory_cbs[item["key"]] = cb
        self.l2d_accessories_wrap.show()

    def _on_live2d_accessory_toggled(self, model_key: str, part_id: str, visible: bool) -> None:
        if not model_key:
            return
        updated = {k: list(v) for k, v in self.cfg.live2d_hidden_parts.items() if isinstance(v, list)}
        current = list(updated.get(model_key, []))
        if visible:
            current = [p for p in current if p != part_id]
        elif part_id not in current:
            current.append(part_id)
        if current:
            updated[model_key] = current
        else:
            updated.pop(model_key, None)
        self.cfg.apply({"live2d_hidden_parts": updated})
        self.live2d_stage.set_part_visible(part_id, visible)

    def _refresh_live2d_outfit_toggle(self, model_path: str) -> None:
        if not hasattr(self, "l2d_outfit_wrap"):
            return
        model_key = self._model_settings_key(model_path)
        self._outfit_model_key = model_key
        if (
            not model_path
            or is_lunar_sigil_path(model_path)
            or not os.path.exists(model_path)
            or not parse_model_metadata(model_path).get("has_gothic_outfit")
        ):
            self.l2d_outfit_wrap.hide()
            return
        self.cb_l2d_gothic_outfit.blockSignals(True)
        self.cb_l2d_gothic_outfit.setChecked(
            self.cfg.live2d_outfits.get(model_key, "original") == "gothic"
        )
        self.cb_l2d_gothic_outfit.blockSignals(False)
        self.l2d_outfit_wrap.show()

    def _on_live2d_outfit_toggled(self, checked: bool) -> None:
        if not self._outfit_model_key:
            return
        mode = "gothic" if checked else "original"
        updated = dict(self.cfg.live2d_outfits)
        updated[self._outfit_model_key] = mode
        self.cfg.apply({"live2d_outfits": updated})
        self.live2d_stage.set_outfit_mode(mode)

    def _on_live2d_model_selected(self, index: int) -> None:
        if index < 0:
            return
        path = self.live2d_model_combo.itemData(index)
        if path and (is_lunar_sigil_path(path) or os.path.exists(path)):
            self.cfg.apply({"live2d_model": path})
            mk = self._model_settings_key(path)
            self.live2d_stage.set_outfit_mode(
                self.cfg.live2d_outfits.get(mk, "original"), reload_if_loaded=False
            )
            self.live2d_stage.set_hidden_parts(self.cfg.live2d_hidden_parts.get(mk, []))
            self.live2d_stage.load_model(path)
            self._refresh_live2d_accessory_toggles(path)
            self._refresh_live2d_outfit_toggle(path)

    def _browse_live2d_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Live2D Model",
            LIVE2D_MODELS_DIR,
            "Live2D Model (*.model3.json);;All Files (*)",
        )
        if path:
            resolved = str(Path(path).resolve())
            self.cfg.apply({"live2d_model": resolved})
            self._refresh_live2d_model_combo(select_path=resolved)
            mk = self._model_settings_key(resolved)
            self.live2d_stage.set_outfit_mode(
                self.cfg.live2d_outfits.get(mk, "original"), reload_if_loaded=False
            )
            self.live2d_stage.set_hidden_parts(self.cfg.live2d_hidden_parts.get(mk, []))
            self.live2d_stage.load_model(resolved)
            self._refresh_live2d_accessory_toggles(resolved)
            self._refresh_live2d_outfit_toggle(resolved)

    def _download_starter_live2d(self) -> None:
        self.live2d_dl_btn.setEnabled(False)
        self.live2d_dl_btn.setText("Downloading…")

        def worker() -> None:
            path = ensure_starter_model(LIVE2D_MODELS_DIR)
            self._emit("sig_live2d_model_ready", path or "")

        threading.Thread(target=worker, daemon=True).start()

    def _on_live2d_eye_toggled(self, checked: bool) -> None:
        self.cfg.apply({"live2d_eye_tracking": checked})
        self.live2d_stage.set_eye_tracking(checked)

    def _on_live2d_idle_toggled(self, checked: bool) -> None:
        self.cfg.apply({"live2d_idle_activities": checked})
        self.live2d_stage.set_idle_activities_enabled(checked)

    def _on_live2d_lip_toggled(self, checked: bool) -> None:
        self.cfg.apply({"live2d_lip_sync": checked})
        self.live2d_stage.set_lip_sync_enabled(checked)

    def _on_live2d_backdrop_toggled(self, checked: bool) -> None:
        self.cfg.apply({"live2d_backdrop": checked})
        self.live2d_stage.set_backdrop_enabled(checked)

    def _on_live2d_backdrop_changed(self, checked: bool) -> None:
        self.cfg.apply({"live2d_backdrop": checked})
        if hasattr(self, "cb_l2d_backdrop") and self.cb_l2d_backdrop.isChecked() != checked:
            self.cb_l2d_backdrop.blockSignals(True)
            self.cb_l2d_backdrop.setChecked(checked)
            self.cb_l2d_backdrop.blockSignals(False)

    # ---------------- quick actions ----------------
    def qa_ask_anything(self) -> None:
        self._show_page("chat")
        self.chat_entry.setFocus()

    def qa_create_task(self) -> None:
        val, ok = QInputDialog.getText(self, "New Task", "What's the task?")
        val = val.strip()
        if ok and val:
            self.stores.tasks.add(val)
            self.update_overview()
            self.append_message("system", f"✅ Task added: {val}")

    def qa_open_apps(self) -> None:
        show_open_apps_popup(
            self,
            lambda q: launch_app_by_query(q, callbacks=self.ctx.callbacks),
            discover_fn=discover_desktop_apps,
        )

    def qa_toggle_voice(self) -> None:
        voice = self.ctx.voice
        if voice is None:
            return
        voice.voice_listen_active = not voice.voice_listen_active
        self.voice_chat_btn.setChecked(voice.voice_listen_active)
        if voice.voice_listen_active:
            voice.start_voice_loop()

    # ---------------- overview / system info ticking ----------------
    def update_overview(self) -> None:
        pending = self.stores.tasks.pending_count()
        upcoming = self.stores.reminders.upcoming_count()
        msgs_today = self.stores.chat.count_today()
        tts_ready = self.ctx.tts is not None and self.ctx.tts.ready
        ai_ready = (self.cfg.llm_provider == "ollama") or bool(self.cfg.gemini_api_key)
        healthy = ai_ready and tts_ready
        self.overview_values["tasks"].setText(f"{pending} pending")
        self.overview_values["reminders"].setText(f"{upcoming} upcoming")
        self.overview_values["messages"].setText(f"{msgs_today} today")
        system_value = self.overview_values["system"]
        system_value.setText("All good" if healthy else "Check Settings")
        color = "#33d17a" if healthy else "#ff9d4d"
        if color != self._system_color:
            self._system_color = color
            system_value.setStyleSheet(f"color: {color};")

    def _tick_system_info(self) -> None:
        import datetime

        now = datetime.datetime.now()
        self.info_labels["time"].setText(now.strftime("%I:%M %p"))
        self.info_labels["date"].setText(now.strftime("%b %d"))
        mood_map = {
            "idle": "Calm ♡",
            "listening": "Curious ✦",
            "speaking": "Chatty ♪",
            "executing": "Focused ⚡",
            "confirm": "Alert ⚠",
        }
        mood = mood_map.get(self.current_mode, "Calm ♡")
        self.info_labels["mood"].setText(mood)
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.set_mood_text(mood)
        elapsed = int(time.time() - self.start_time)
        h, rem = divmod(elapsed, 3600)
        m, s = divmod(rem, 60)
        uptime = f"{h:02d}:{m:02d}:{s:02d}"
        self.info_labels["uptime"].setText(uptime)
        if hasattr(self, "_time_pill"):
            self._time_pill.setToolTip(f"{now.strftime('%A, %B %d, %Y')}  •  Uptime: {uptime}")
        self.update_overview()

    def _rotate_quote(self) -> None:
        text = f"“{LUNA_QUOTES[self.quote_index % len(LUNA_QUOTES)]}”"
        self.quote_index += 1
        self.quote_label.setText(text)

    # ---------------- popups / modals ----------------
    def show_tasks_popup(self) -> None:
        show_list_popup(
            self,
            "Tasks",
            self.stores.tasks,
            "New task",
            "No tasks yet — add one!",
            self.update_overview,
        )

    def show_reminders_popup(self) -> None:
        open_reminders_popup(self, self.stores.reminders, self.update_overview)

    def _confirm_power(self, action: str) -> None:
        confirm_power_dialog(
            self,
            action,
            lambda act: threading.Thread(
                target=self.ctx.agent.execute_system_action, args=(act,), daemon=True
            ).start(),
        )

    def _confirm_clear_chat(self) -> None:
        if not self.stores.chat.all():
            return
        confirm_clear_chat_dialog(self, self._clear_chat_history)

    def _clear_chat_history(self) -> None:
        self.stores.chat.clear()
        self.home_chat_view.set_history([])
        self.chat_page_view.set_history([])
        self.update_overview()

    def closeEvent(self, event) -> None:
        self._closed = True
        self.ctx.running.clear()
        if self.ctx.tts is not None:
            self.ctx.tts.mute()
            self.ctx.tts.speech_done_event.set()
        if self.ctx.voice is not None:
            self.ctx.voice.stop()
        if self.ctx.scheduler is not None:
            self.ctx.scheduler.stop()
        if self.ctx.vision is not None:
            self.ctx.vision.stop()
        if self.ctx.plugins is not None:
            self.ctx.plugins.shutdown()
        if hasattr(self, "live2d_stage"):
            self.live2d_stage.shutdown()
        logging.info("Luna window closed cleanly.")
        event.accept()
