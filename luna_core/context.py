"""Application context and thread-safe UI callback contract (Qt-free)."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable


def _noop(*_args: Any, **_kwargs: Any) -> None:
    return None


@dataclass
class UICallbacks:
    """Callbacks invoked by backend services; UI binds these to Qt signals."""

    append_message: Callable[[str, str], None] = _noop
    set_mode: Callable[[str], None] = _noop
    set_status: Callable[[str], None] = _noop
    set_face_status: Callable[[str], None] = _noop
    set_voice_chat_active: Callable[[bool], None] = _noop
    set_voice_status: Callable[[str], None] = _noop
    set_wake_status: Callable[[str], None] = _noop
    start_lip_sync: Callable[[Any, int], None] = _noop
    stop_lip_sync: Callable[[], None] = _noop
    trigger_live2d_greet: Callable[[str], None] = _noop
    trigger_live2d_emotion: Callable[[str], None] = _noop
    refresh_data: Callable[[], None] = _noop
    capture_screen: Callable[[], bytes | None] = lambda: None
    get_clipboard: Callable[[], str | None] = lambda: None
    set_clipboard: Callable[[str], bool] = lambda _text: False


class AppContext:
    """Shared runtime container connecting config, stores, callbacks, and services."""

    def __init__(
        self,
        config: Any,
        stores: Any,
        callbacks: UICallbacks | None = None,
    ) -> None:
        self.config = config
        self.stores = stores
        self.callbacks: UICallbacks = callbacks if callbacks is not None else UICallbacks()
        self.running = threading.Event()
        self.running.set()
        self.interaction_ctx = threading.local()
        self.last_file_dir: str | None = None
        self.last_file_kind: str | None = None

        # Service references wired during startup
        self.tts: Any = None
        self.voice: Any = None
        self.vision: Any = None
        self.registry: Any = None
        self.agent: Any = None
        self.scheduler: Any = None
        self.plugins: Any = None
