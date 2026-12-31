"""Luna — mystical AI desktop assistant (thin entrypoint).

Sets required environment flags and imports live2d_stage before any service
loads onnxruntime/OpenCV, then wires AppContext, services, tool registry,
Gemini agent, reminder scheduler, and the PyQt6 dashboard window.
"""

from __future__ import annotations

import logging
import os
import sys

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("ORT_LOG_SEVERITY_LEVEL", "3")

# IMPORTANT: Import live2d_stage BEFORE piper/onnxruntime to avoid a Linux C++
# symbol conflict where onnxruntime loaded first causes live2d DetectVersion
# std::bad_alloc.
from live2d_stage import compute_rms_envelope

from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from luna_core.brain.agent import LunaAgent
from luna_core.brain.plugins import PluginManager
from luna_core.brain.registry import ToolRegistry
from luna_core.brain.scheduler import Scheduler
from luna_core.config import AppConfig, setup_logging
from luna_core.context import AppContext
from luna_core.services.stt import VoiceService
from luna_core.services.tts import PiperTTSService
from luna_core.services.vision import FaceRecognitionService
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.ui.main_window import LunaApp
from luna_core.ui.theme import UI_FONT_FAMILIES, build_palette


def _log_uncaught_exception(exc_type, exc_value, exc_tb) -> None:
    # PyQt6 aborts the process on an unhandled exception inside a slot; log instead.
    logging.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_tb))


def create_app_context(
    data_dir: str = "data",
    models_dir: str = "models",
    voices_dir: str = "voices",
    faces_dir: str = "faces",
) -> AppContext:
    """Build and wire all non-UI services into an AppContext."""
    cfg = AppConfig(
        data_dir=data_dir,
        models_dir=models_dir,
        voices_dir=voices_dir,
        faces_dir=faces_dir,
    )
    stores = DataStores(cfg)
    ctx = AppContext(cfg, stores)

    tts = PiperTTSService(ctx, envelope_fn=compute_rms_envelope)
    tts.init()
    if not tts.ready:
        logging.warning(
            "Piper TTS unavailable — check internet access on first run (needed to "
            "download the voice model) and that 'piper-tts' is installed."
        )
    ctx.tts = tts

    ctx.voice = VoiceService(ctx)

    vision = FaceRecognitionService(ctx)
    vision.init()
    if not vision.ready:
        logging.warning(
            "Face detection/recognition models unavailable — check ./models download."
        )
    ctx.vision = vision

    registry = ToolRegistry()
    register_builtin_tools(registry, ctx)
    ctx.registry = registry

    plugin_manager = PluginManager(ctx, registry)
    plugin_manager.load_all()
    ctx.plugins = plugin_manager

    ctx.agent = LunaAgent(ctx, registry)
    ctx.scheduler = Scheduler(ctx)
    return ctx


def main() -> int:
    setup_logging("luna.log")
    sys.excepthook = _log_uncaught_exception

    ctx = create_app_context()

    qt_app = QApplication(sys.argv)
    qt_app.setStyle("Fusion")
    ui_font = QFont()
    ui_font.setFamilies(UI_FONT_FAMILIES)
    qt_app.setFont(ui_font)
    qt_app.setPalette(build_palette(ctx.config.theme))

    window = LunaApp(ctx)
    window.show()
    if not ctx.stores.chat.all():
        window.append_message(
            "luna",
            f"Hello {ctx.config.user_name}! I'm Luna, your mystical assistant. Type below or "
            "tap the mic whenever you're ready — or turn on Voice Chat for hands-free conversation.",
        )

    face_thread = ctx.vision.start()
    ctx.scheduler.start()
    try:
        exit_code = qt_app.exec()
    except Exception as e:
        logging.critical(f"Main window loop crashed: {e}")
        exit_code = 1

    ctx.running.clear()
    ctx.scheduler.stop()
    ctx.voice.stop()
    ctx.vision.stop()
    if ctx.plugins is not None:
        ctx.plugins.shutdown()
    if face_thread is not None:
        face_thread.join(timeout=3)  # let the camera loop release the webcam before Qt tears down
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
