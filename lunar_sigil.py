"""Procedural 60 FPS fantasy centerpiece for Luna: Arcane Lunar Sigil.

Renders a gothic celestial centerpiece tailored to Luna's moonlit rose balcony
stage using pure vector PyQt6 QPainter / QPainterPath (zero external model
downloads and zero Unicode font dependencies).

Features:
- Cached cover-cropped gothic moonlit backdrop (with velvet gradient fallback)
- Multi-layered ethereal aura glow reacting to theme accent, mood, and voice
- Outer gothic filigree ring with 8 crisp vector moon phases (CW, parallax)
- Counter-rotating 8-point astral star & 12 geometric vector runes (CCW)
- 48-ray harmonic starlight corona driven by Piper TTS RMS lip-sync envelope
- Slender glowing crescent moon cradling a pulsing 4-point celestial star-gem
- Drifting glowing rose petals, twinkling stardust motes, and spell bursts
- Full API parity with Live2DCanvas (modes, moods, cursor parallax, zoom/pan)
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRadialGradient,
)
from PyQt6.QtWidgets import QWidget

LUNAR_SIGIL_ID = "__lunar_sigil__"
_BACKDROP_FILES = ("gothic_moonlit_rose_balcony.png", "luna_banner.png")
THEME_BACKDROP_FILES: dict[str, str] = {
    "amethyst": "gothic_moonlit_rose_balcony.png",
    "crimson": "crimson_moon_gothic_balcony.png",
    "emerald": "emerald_moonlit_gothic_castle.png",
    "frost": "frostlit_gothic_moonlit_balcony.png",
}
_MASCOT_FILE = "luna_mascot.png"
_MASCOT_BG_RGB = (14.0, 11.0, 32.0)


def is_lunar_sigil_path(path: str | None) -> bool:
    return bool(path and str(path).strip() == LUNAR_SIGIL_ID)


_MOOD_PRESETS: dict[str, dict[str, tuple[int, int, int] | None]] = {
    "Moonlight": {
        "primary": None,  # Uses active theme accent
        "secondary": (212, 224, 255),
        "petal": (218, 128, 172),
        "moon": (244, 246, 255),
    },
    "Astral Rose": {
        "primary": (228, 84, 134),
        "secondary": (255, 214, 152),
        "petal": (246, 110, 148),
        "moon": (255, 240, 244),
    },
    "Starlight Cyan": {
        "primary": (84, 212, 246),
        "secondary": (214, 244, 255),
        "petal": (146, 224, 255),
        "moon": (236, 250, 255),
    },
    "Eclipse Gold": {
        "primary": (244, 188, 92),
        "secondary": (182, 132, 255),
        "petal": (252, 198, 112),
        "moon": (255, 245, 214),
    },
    "Twilight Violet": {
        "primary": (164, 116, 248),
        "secondary": (222, 182, 255),
        "petal": (214, 138, 228),
        "moon": (244, 238, 255),
    },
}
_MOOD_NAMES = list(_MOOD_PRESETS.keys())


def _lerp_rgb(a: tuple[float, float, float], b: tuple[float, float, float], t: float) -> tuple[float, float, float]:
    t = max(0.0, min(1.0, t))
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t)


def _qcolor(rgb: tuple[float, float, float], alpha: float) -> QColor:
    return QColor(
        max(0, min(255, int(rgb[0]))),
        max(0, min(255, int(rgb[1]))),
        max(0, min(255, int(rgb[2]))),
        max(0, min(255, int(alpha))),
    )


def find_backdrop_path(theme: str | None = None) -> Path | None:
    assets_dir = Path(__file__).resolve().parent / "assets"
    if theme:
        fname = THEME_BACKDROP_FILES.get(str(theme).strip().lower())
        if fname:
            p = assets_dir / fname
            if p.exists():
                return p
    for fname in _BACKDROP_FILES:
        p = assets_dir / fname
        if p.exists():
            return p
    return None


_find_backdrop_path = find_backdrop_path


def _find_mascot_path() -> Path | None:
    p = Path(__file__).resolve().parent / "assets" / _MASCOT_FILE
    return p if p.exists() else None


def _draw_vector_rune(painter: QPainter, idx: int, r: float) -> None:
    """Draw a delicate geometric celestial rune centered at (0, 0) within radius r.
    100% vector QPainterPath — zero font/Unicode dependency."""
    s = r
    k = idx % 12
    path = QPainterPath()
    if k == 0:
        path.moveTo(0, -s); path.lineTo(0, s)
        path.moveTo(-s * 0.6, -s * 0.25); path.lineTo(0, -s * 0.75); path.lineTo(s * 0.6, -s * 0.25)
    elif k == 1:
        path.moveTo(0, -s); path.lineTo(s * 0.58, 0); path.lineTo(0, s); path.lineTo(-s * 0.58, 0); path.closeSubpath()
        path.moveTo(0, -s * 0.4); path.lineTo(0, s * 0.4)
    elif k == 2:
        path.moveTo(-s * 0.55, -s * 0.85); path.lineTo(s * 0.55, 0); path.lineTo(-s * 0.55, s * 0.85)
        path.moveTo(0, -s); path.lineTo(0, s)
    elif k == 3:
        path.moveTo(-s * 0.6, -s * 0.75); path.lineTo(s * 0.6, s * 0.75)
        path.moveTo(s * 0.6, -s * 0.75); path.lineTo(-s * 0.6, s * 0.75)
        path.moveTo(0, -s * 0.95); path.lineTo(0, -s * 0.55)
    elif k == 4:
        path.moveTo(0, -s); path.lineTo(s * 0.6, s * 0.65); path.lineTo(-s * 0.6, s * 0.65); path.closeSubpath()
        path.moveTo(-s * 0.5, 0); path.lineTo(s * 0.5, 0)
    elif k == 5:
        path.moveTo(-s * 0.5, -s); path.lineTo(-s * 0.5, s)
        path.moveTo(-s * 0.5, -s * 0.7); path.lineTo(s * 0.55, -s * 0.2); path.lineTo(-s * 0.5, s * 0.35)
    elif k == 6:
        path.addEllipse(QPointF(0, -s * 0.32), s * 0.42, s * 0.42)
        path.moveTo(0, s * 0.1); path.lineTo(0, s)
        path.moveTo(-s * 0.5, s * 0.55); path.lineTo(s * 0.5, s * 0.55)
    elif k == 7:
        path.moveTo(0, -s); path.lineTo(0, s)
        path.moveTo(-s * 0.65, -s * 0.2); path.lineTo(s * 0.65, -s * 0.2)
        path.moveTo(-s * 0.42, s * 0.45); path.lineTo(s * 0.42, s * 0.45)
    elif k == 8:
        path.moveTo(-s * 0.55, -s * 0.8); path.lineTo(0, 0); path.lineTo(-s * 0.55, s * 0.8)
        path.moveTo(s * 0.55, -s * 0.8); path.lineTo(0, 0); path.lineTo(s * 0.55, s * 0.8)
    elif k == 9:
        path.moveTo(0, -s); path.lineTo(s * 0.5, -s * 0.35); path.lineTo(0, s * 0.3); path.lineTo(-s * 0.5, -s * 0.35); path.closeSubpath()
        path.moveTo(0, s * 0.3); path.lineTo(0, s)
    elif k == 10:
        path.moveTo(-s * 0.55, -s * 0.9); path.lineTo(-s * 0.55, s * 0.9)
        path.moveTo(s * 0.55, -s * 0.9); path.lineTo(s * 0.55, s * 0.9)
        path.moveTo(-s * 0.55, 0); path.lineTo(s * 0.55, 0)
        path.moveTo(-s * 0.25, -s * 0.55); path.lineTo(s * 0.25, -s * 0.55)
    else:
        path.moveTo(0, -s); path.lineTo(s * 0.55, s * 0.2); path.lineTo(0, s)
        path.moveTo(0, -s); path.lineTo(-s * 0.55, s * 0.2); path.lineTo(0, s)
        path.moveTo(-s * 0.2, 0); path.lineTo(s * 0.2, 0)
    painter.drawPath(path)


def _draw_moon_phase(painter: QPainter, phase_idx: int, r: float, lit_rgb: tuple[float, float, float], rim_rgb: tuple[float, float, float], alpha: float) -> None:
    """Draw one of the 8 lunar phase medallions centered at (0, 0)."""
    # Subtle dark medallion backing
    painter.setPen(QPen(_qcolor(rim_rgb, alpha * 0.55), 1.0))
    painter.setBrush(QColor(12, 10, 28, int(alpha * 0.85)))
    painter.drawEllipse(QPointF(0, 0), r, r)

    inner_r = r * 0.84
    if inner_r <= 0.5:
        return

    phase = phase_idx % 8
    painter.save()
    clip = QPainterPath()
    clip.addEllipse(QPointF(0, 0), inner_r, inner_r)
    painter.setClipPath(clip)
    painter.setPen(Qt.PenStyle.NoPen)

    lit = _qcolor(lit_rgb, alpha * 0.95)
    dark = QColor(14, 12, 32, int(alpha * 0.9))

    if phase == 0:
        # New moon: tiny silver inner ring hint
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_qcolor(rim_rgb, alpha * 0.35), 0.9))
        painter.drawEllipse(QPointF(0, 0), inner_r * 0.72, inner_r * 0.72)
    elif phase == 4:
        # Full moon (crisp flat 2D pearl fill)
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
    elif phase == 1:
        # Waxing crescent
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
        painter.setBrush(dark)
        painter.drawEllipse(QPointF(-inner_r * 0.48, 0), inner_r * 0.98, inner_r * 1.05)
    elif phase == 2:
        # First quarter (right half lit)
        painter.setBrush(lit)
        painter.drawRect(QRectF(0, -inner_r, inner_r, inner_r * 2))
    elif phase == 3:
        # Waxing gibbous
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
        painter.setBrush(dark)
        painter.drawEllipse(QPointF(-inner_r * 0.85, 0), inner_r * 0.55, inner_r * 1.1)
    elif phase == 5:
        # Waning gibbous
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
        painter.setBrush(dark)
        painter.drawEllipse(QPointF(inner_r * 0.85, 0), inner_r * 0.55, inner_r * 1.1)
    elif phase == 6:
        # Last quarter (left half lit)
        painter.setBrush(lit)
        painter.drawRect(QRectF(-inner_r, -inner_r, inner_r, inner_r * 2))
    elif phase == 7:
        # Waning crescent
        painter.setBrush(lit)
        painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
        painter.setBrush(dark)
        painter.drawEllipse(QPointF(inner_r * 0.48, 0), inner_r * 0.98, inner_r * 1.05)
    painter.restore()


class LunarSigilCanvas(QWidget):
    """60 FPS gothic celestial Arcane Lunar Sigil widget for Luna's stage."""

    sig_interacted = pyqtSignal(str)
    sig_model_loaded = pyqtSignal(str, dict)
    sig_model_error = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(210, 380)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)

        self._active = True
        self._shut_down = False
        self._time = 0.0
        self._last_ts = time.monotonic()

        # Backdrop cache
        self._theme_name: str = "amethyst"
        self._backdrop_enabled = True
        self._backdrop_src: QPixmap | None = None
        bp = find_backdrop_path(self._theme_name)
        if bp is not None:
            pm = QPixmap(str(bp))
            if not pm.isNull():
                self._backdrop_src = pm
        self._backdrop_cache: QPixmap | None = None
        self._backdrop_cache_size: tuple[int, int] = (0, 0)

        # Use the procedural crescent moon & celestial star-gem centerpiece (no mascot bust)
        self._mascot_src: QPixmap | None = None
        self._mascot_cache: QPixmap | None = None
        self._mascot_cache_diam: int = 0

        # Theme & mood colors
        self._accent_rgb: tuple[float, float, float] = (147.0, 112.0, 219.0)
        self._expr_index = 0
        self._expr_fadeout_ts = 0.0
        self._primary_cur: tuple[float, float, float] = self._accent_rgb
        self._secondary_cur: tuple[float, float, float] = (212.0, 224.0, 255.0)
        self._petal_cur: tuple[float, float, float] = (218.0, 128.0, 172.0)
        self._moon_cur: tuple[float, float, float] = (244.0, 246.0, 255.0)

        # Mode / energy state
        self._mode = "idle"
        self._aura_target = 0.0
        self._aura_pulse = 0.0
        self._energy = 0.0
        self._surge = 0.0
        self._outer_angle = 0.0
        self._mid_angle = 0.0
        self._inner_angle = 0.0

        # Cursor tracking API kept as no-op so the sigil stays centered and still
        self.cursor_tracking = False
        self._ambient_target = (0.0, 0.0)
        self._look_x = 0.0
        self._look_y = 0.0

        # View framing
        self._scale = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._panning = False
        self._pan_start = None

        # Lip-sync envelope
        self.lip_sync_enabled = True
        self._lip_envelope: list[float] = []
        self._lip_fps = 30
        self._lip_start_ts = 0.0
        self._lip_value = 0.0

        # Particles: drifting stardust motes & rose petals
        rng = random.Random(2026)
        self._motes = [
            {
                "x": rng.uniform(-0.95, 0.95),
                "y": rng.uniform(-0.95, 0.95),
                "vx": rng.uniform(-0.015, 0.015),
                "vy": rng.uniform(-0.055, -0.016),
                "r": rng.uniform(1.1, 2.8),
                "phase": rng.uniform(0.0, math.tau),
                "freq": rng.uniform(1.2, 3.0),
                "depth": rng.uniform(0.35, 1.0),
            }
            for _ in range(28)
        ]
        self._petals = [
            {
                "x": rng.uniform(-0.92, 0.92),
                "y": rng.uniform(-0.95, 0.95),
                "vx": rng.uniform(-0.025, 0.025),
                "vy": rng.uniform(-0.052, -0.022),
                "size": rng.uniform(5.5, 11.5),
                "rot": rng.uniform(0.0, math.tau),
                "vrot": rng.uniform(-0.9, 0.9),
                "sway_phase": rng.uniform(0.0, math.tau),
                "sway_amp": rng.uniform(0.02, 0.055),
                "alpha": rng.uniform(0.38, 0.78),
            }
            for _ in range(11)
        ]

        # Active spell ripples & burst sparks
        self._ripples: list[dict] = []
        self._sparks: list[dict] = []

        self._render_timer = QTimer(self)
        self._render_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._render_timer.timeout.connect(self._on_tick)
        self._render_timer.start(16)

    # ---------------- Live2DCanvas-compatible API ----------------
    @property
    def metadata(self) -> dict:
        return {
            "expressions": list(_MOOD_NAMES),
            "motions": {"Idle": 1, "TapBody": 1},
            "hit_areas": ["Head", "Body"],
        }

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if self._shut_down:
            return
        if self._active:
            self._last_ts = time.monotonic()
            if not self._render_timer.isActive():
                self._render_timer.start(16)
        else:
            self._render_timer.stop()

    def load_model(self, model_path: str = LUNAR_SIGIL_ID) -> None:
        self._spawn_spell_burst(0.0, 0.0, count=14, ripple_scale=0.95)
        self.sig_model_loaded.emit(LUNAR_SIGIL_ID, self.metadata)
        self.update()

    def set_cursor_tracking(self, enabled: bool) -> None:
        # No-op: Arcane Lunar Sigil stays grounded in the center
        self.cursor_tracking = False

    def set_lip_sync_enabled(self, enabled: bool) -> None:
        self.lip_sync_enabled = bool(enabled)
        if not self.lip_sync_enabled:
            self.stop_lip_sync()

    def start_lip_sync(self, envelope: list[float], fps: int = 30) -> None:
        if not self.lip_sync_enabled or not envelope:
            return
        self._lip_envelope = list(envelope)
        self._lip_fps = max(1, int(fps))
        self._lip_start_ts = time.monotonic()

    def stop_lip_sync(self) -> None:
        self._lip_envelope = []
        self._lip_value = 0.0

    def set_accent_rgb(self, r: float, g: float, b: float) -> None:
        self._accent_rgb = (max(0.0, min(255.0, r * 255.0)), max(0.0, min(255.0, g * 255.0)), max(0.0, min(255.0, b * 255.0)))

    def set_aura_pulse(self, strength: float) -> None:
        self._aura_target = max(0.0, min(1.0, float(strength)))

    def set_ambient_target(self, x: float, y: float) -> None:
        # No-op: Arcane Lunar Sigil stays grounded in the center
        self._ambient_target = (0.0, 0.0)

    def set_theme(self, theme: str) -> None:
        key = (theme or "amethyst").strip().lower()
        if key == self._theme_name and self._backdrop_src is not None:
            return
        self._theme_name = key
        bp = find_backdrop_path(key)
        if bp is not None:
            pm = QPixmap(str(bp))
            if not pm.isNull():
                self._backdrop_src = pm
        self._backdrop_cache = None
        self._backdrop_cache_size = (0, 0)
        self.update()

    def set_backdrop_enabled(self, enabled: bool) -> None:
        self._backdrop_enabled = bool(enabled)
        self.update()

    def set_mode_visual(self, mode: str) -> None:
        self._mode = mode or "idle"
        if self._mode in ("executing", "confirm"):
            self._spawn_spell_burst(0.0, 0.0, count=12, ripple_scale=0.8)

    def set_zoom(self, scale: float) -> None:
        self._scale = max(0.4, min(2.2, float(scale)))
        self.update()

    def set_offset(self, dx: float, dy: float) -> None:
        self._offset_x = max(-1.0, min(1.0, float(dx)))
        self._offset_y = max(-1.0, min(1.0, float(dy)))
        self.update()

    def reset_view(self) -> None:
        self._scale = 1.0
        self._offset_x = 0.0
        self._offset_y = 0.0
        self._spawn_spell_burst(0.0, 0.0, count=10, ripple_scale=0.7)
        self.update()

    def set_expression(self, name: str, fadeout_ms: float = -1.0) -> bool:
        if name not in _MOOD_PRESETS:
            return False
        self._expr_index = _MOOD_NAMES.index(name)
        self._expr_fadeout_ts = (time.monotonic() + fadeout_ms / 1000.0) if fadeout_ms > 0 else 0.0
        self._spawn_spell_burst(0.0, 0.0, count=12, ripple_scale=0.85)
        return True

    def set_random_expression(self, fadeout_ms: float = -1.0) -> str | None:
        candidates = [m for i, m in enumerate(_MOOD_NAMES) if i != self._expr_index]
        choice = random.choice(candidates) if candidates else _MOOD_NAMES[0]
        self.set_expression(choice, fadeout_ms=fadeout_ms)
        return choice

    def cycle_expression(self) -> str | None:
        self._expr_index = (self._expr_index + 1) % len(_MOOD_NAMES)
        self._expr_fadeout_ts = 0.0
        name = _MOOD_NAMES[self._expr_index]
        self._spawn_spell_burst(0.0, 0.0, count=14, ripple_scale=0.9)
        return name

    def reset_expression(self) -> None:
        self._expr_index = 0
        self._expr_fadeout_ts = 0.0

    def trigger_semantic_motion(self, bucket: str, force: bool = True, priority_override: int | None = None) -> bool:
        if bucket == "idle":
            self._surge = max(self._surge, 0.25)
            self._ripples.append({"x": 0.0, "y": 0.0, "age": 0.0, "life": 1.6, "max_r": 0.72})
            return True
        intensity = 1.0 if bucket in ("action", "greet") else 0.72
        self._surge = max(self._surge, intensity)
        self._spawn_spell_burst(0.0, 0.0, count=22 if force else 12, ripple_scale=1.05 if force else 0.8)
        return True

    def shutdown(self) -> None:
        if self._shut_down:
            return
        self._shut_down = True
        self._render_timer.stop()

    # ---------------- simulation ----------------
    def _spawn_spell_burst(self, nx: float, ny: float, count: int = 16, ripple_scale: float = 0.9) -> None:
        self._ripples.append({"x": nx, "y": ny, "age": 0.0, "life": 1.15, "max_r": 0.85 * ripple_scale})
        for _ in range(count):
            ang = random.uniform(0.0, math.tau)
            spd = random.uniform(0.18, 0.62) * ripple_scale
            self._sparks.append({
                "x": nx + math.cos(ang) * 0.04,
                "y": ny + math.sin(ang) * 0.04,
                "vx": math.cos(ang) * spd,
                "vy": math.sin(ang) * spd,
                "age": 0.0,
                "life": random.uniform(0.55, 1.15),
                "size": random.uniform(1.8, 4.2),
            })
        if len(self._sparks) > 120:
            self._sparks = self._sparks[-120:]
        if len(self._ripples) > 10:
            self._ripples = self._ripples[-10:]

    def _target_palette(self) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        mood_name = _MOOD_NAMES[self._expr_index % len(_MOOD_NAMES)]
        preset = _MOOD_PRESETS[mood_name]
        primary = preset["primary"] if preset["primary"] is not None else self._accent_rgb
        secondary = preset["secondary"] or (212, 224, 255)
        petal = preset["petal"] or (218, 128, 172)
        moon = preset["moon"] or (244, 246, 255)

        if self._mode == "listening":
            primary = _lerp_rgb(primary, (86, 224, 255), 0.45)
        elif self._mode == "executing":
            primary = _lerp_rgb(primary, (255, 200, 96), 0.50)
            secondary = _lerp_rgb(secondary, (255, 232, 168), 0.45)
        elif self._mode == "confirm":
            primary = _lerp_rgb(primary, (255, 132, 92), 0.55)
        return (primary, secondary, petal, moon)

    def _current_lip_value(self) -> float:
        if not self.lip_sync_enabled or not self._lip_envelope:
            self._lip_value *= 0.80
            return self._lip_value if self._lip_value > 0.008 else 0.0
        elapsed = time.monotonic() - self._lip_start_ts
        idx = int(elapsed * self._lip_fps)
        if idx >= len(self._lip_envelope):
            self._lip_envelope = []
            self._lip_value *= 0.80
            return self._lip_value if self._lip_value > 0.008 else 0.0
        target = float(self._lip_envelope[idx])
        self._lip_value += (target - self._lip_value) * 0.48
        return self._lip_value

    def _on_tick(self) -> None:
        if self._shut_down or not self._active:
            return
        now = time.monotonic()
        dt = max(0.001, min(0.05, now - self._last_ts))
        self._last_ts = now
        self._time += dt

        if self._expr_fadeout_ts > 0 and now >= self._expr_fadeout_ts:
            self._expr_index = 0
            self._expr_fadeout_ts = 0.0

        # Smooth palette transitions
        tp, ts, tpet, tmoon = self._target_palette()
        blend = min(1.0, dt * 3.8)
        self._primary_cur = _lerp_rgb(self._primary_cur, tp, blend)
        self._secondary_cur = _lerp_rgb(self._secondary_cur, ts, blend)
        self._petal_cur = _lerp_rgb(self._petal_cur, tpet, blend)
        self._moon_cur = _lerp_rgb(self._moon_cur, tmoon, blend)

        # Energy & aura
        lip = self._current_lip_value()
        mode_energy = {
            "idle": 0.0,
            "listening": 0.35,
            "speaking": 0.55,
            "executing": 1.0,
            "confirm": 0.65,
        }.get(self._mode, 0.0)
        self._energy += (mode_energy - self._energy) * min(1.0, dt * 4.0)
        self._aura_pulse += (self._aura_target - self._aura_pulse) * min(1.0, dt * 4.0)
        self._surge = max(0.0, self._surge - dt * 1.15)

        # Counter-rotating celestial rings
        speed_mult = 1.0 + self._energy * 2.1 + self._surge * 2.4 + lip * 0.85
        self._outer_angle = (self._outer_angle + dt * 5.2 * speed_mult) % 360.0
        self._mid_angle = (self._mid_angle - dt * 9.6 * speed_mult) % 360.0
        self._inner_angle = (self._inner_angle + dt * 14.0 * speed_mult) % 360.0

        # Keep sigil centered and still (no mouse-following drift)
        self._look_x = 0.0
        self._look_y = 0.0

        # Drift stardust motes
        drift_mult = 1.0 + self._energy * 0.65 + self._surge * 0.9
        for m in self._motes:
            m["x"] += m["vx"] * dt * drift_mult
            m["y"] += m["vy"] * dt * drift_mult
            if m["y"] < -1.08:
                m["y"] = 1.08
                m["x"] = random.uniform(-0.96, 0.96)
            if m["x"] < -1.05:
                m["x"] = 1.05
            elif m["x"] > 1.05:
                m["x"] = -1.05

        # Drift rose petals
        for p in self._petals:
            p["x"] += (p["vx"] + math.sin(self._time * 0.9 + p["sway_phase"]) * p["sway_amp"]) * dt * drift_mult
            p["y"] += p["vy"] * dt * drift_mult
            p["rot"] += p["vrot"] * dt
            if p["y"] < -1.12:
                p["y"] = 1.12
                p["x"] = random.uniform(-0.92, 0.92)
            if p["x"] < -1.1:
                p["x"] = 1.1
            elif p["x"] > 1.1:
                p["x"] = -1.1

        # Update ripples & sparks
        if self._ripples:
            for rp in self._ripples:
                rp["age"] += dt
            self._ripples = [rp for rp in self._ripples if rp["age"] < rp["life"]]
        if self._sparks:
            for sp in self._sparks:
                sp["age"] += dt
                sp["x"] += sp["vx"] * dt
                sp["y"] += sp["vy"] * dt
                sp["vx"] *= max(0.0, 1.0 - dt * 1.9)
                sp["vy"] *= max(0.0, 1.0 - dt * 1.9)
            self._sparks = [sp for sp in self._sparks if sp["age"] < sp["life"]]

        self.update()

    # ---------------- mouse interaction ----------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            w = max(1, self.width())
            h = max(1, self.height())
            base_r = min(w, h) * 0.36 * self._scale
            cx = w * 0.5 + self._offset_x * w * 0.35
            cy = h * 0.48 + self._offset_y * h * 0.35
            dx = event.position().x() - cx
            dy = event.position().y() - cy
            dist = math.hypot(dx, dy)
            nx = dx / max(1.0, base_r)
            ny = dy / max(1.0, base_r)
            self._surge = max(self._surge, 0.95)
            self._spawn_spell_burst(nx, ny, count=20, ripple_scale=0.95)
            area = "Head" if dist <= base_r * 0.52 else "Body"
            self.sig_interacted.emit(area)
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self._panning = True
            self._pan_start = (event.position(), self._offset_x, self._offset_y)
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            start_pos, ox0, oy0 = self._pan_start
            dx = (event.position().x() - start_pos.x()) / max(1.0, self.width() * 0.35)
            dy = (event.position().y() - start_pos.y()) / max(1.0, self.height() * 0.35)
            self.set_offset(ox0 + dx, oy0 + dy)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton and self._panning:
            self._panning = False
            self._pan_start = None
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        delta = event.angleDelta().y()
        if delta != 0:
            self.set_zoom(self._scale + (0.08 if delta > 0 else -0.08))
            event.accept()
            return
        super().wheelEvent(event)

    # ---------------- backdrop helper ----------------
    def _ensure_backdrop_cache(self, w: int, h: int) -> QPixmap | None:
        if not self._backdrop_enabled or self._backdrop_src is None or w <= 0 or h <= 0:
            return None
        if self._backdrop_cache is not None and self._backdrop_cache_size == (w, h):
            return self._backdrop_cache
        scaled = self._backdrop_src.scaled(
            w, h,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        sx = max(0, (scaled.width() - w) // 2)
        sy = max(0, (scaled.height() - h) // 2)
        self._backdrop_cache = scaled.copy(sx, sy, w, h)
        self._backdrop_cache_size = (w, h)
        return self._backdrop_cache

    def _ensure_mascot_cache(self, diam: int) -> QPixmap | None:
        if self._mascot_src is None or diam <= 0:
            return None
        if self._mascot_cache is not None and abs(self._mascot_cache_diam - diam) <= 2:
            return self._mascot_cache
        self._mascot_cache = self._mascot_src.scaled(
            diam, diam,
            Qt.AspectRatioMode.KeepAspectRatioByExpanding,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._mascot_cache_diam = diam
        return self._mascot_cache

    # ---------------- rendering ----------------
    def paintEvent(self, _event) -> None:
        w = self.width()
        h = self.height()
        if w <= 0 or h <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        t = self._time
        lip = self._lip_value

        primary = self._primary_cur
        secondary = self._secondary_cur
        petal_rgb = self._petal_cur
        moon_rgb = self._moon_cur

        # 1. Backdrop (gothic balcony cover-crop or dark velvet nocturnal sky)
        bg_pm = self._ensure_backdrop_cache(w, h)
        if bg_pm is not None:
            painter.drawPixmap(0, 0, bg_pm)
            # Subtle gothic vignette so the luminous sigil pops crisply
            vign = QRadialGradient(QPointF(w * 0.5, h * 0.48), max(w, h) * 0.68)
            vign.setColorAt(0.0, QColor(10, 8, 24, 90))
            vign.setColorAt(0.55, QColor(10, 8, 24, 128))
            vign.setColorAt(1.0, QColor(6, 5, 16, 195))
            painter.fillRect(0, 0, w, h, vign)
        else:
            bg_grad = QRadialGradient(QPointF(w * 0.5, h * 0.46), max(w, h) * 0.72)
            bg_grad.setColorAt(0.0, QColor(28, 20, 56))
            bg_grad.setColorAt(0.55, QColor(14, 12, 34))
            bg_grad.setColorAt(1.0, QColor(7, 6, 18))
            painter.fillRect(0, 0, w, h, bg_grad)

        # Base geometry (steady center, no idle breathing bob or pulse)
        cx = w * 0.5 + self._offset_x * w * 0.35
        cy = h * 0.48 + self._offset_y * h * 0.35
        base_r = min(w, h) * 0.345 * self._scale

        # Listening pulls rings gently inward; speaking/executing expands luminously
        listen_pull = -0.055 if self._mode == "listening" else 0.0
        pulse_scale = 1.0 + listen_pull + lip * 0.055 + self._surge * 0.045
        r_sigil = base_r * pulse_scale

        # 2. Ethereal outer aura glow
        aura_strength = 0.62 + 0.22 * self._aura_pulse + 0.25 * lip + 0.16 * self._energy + 0.20 * self._surge
        aura_r = r_sigil * (1.72 + 0.18 * lip + 0.12 * self._surge)
        aura = QRadialGradient(QPointF(cx, cy), aura_r)
        aura.setColorAt(0.0, _qcolor(primary, min(210.0, 96.0 * aura_strength)))
        aura.setColorAt(0.32, _qcolor(primary, min(140.0, 48.0 * aura_strength)))
        aura.setColorAt(0.65, _qcolor(secondary, min(80.0, 18.0 * aura_strength)))
        aura.setColorAt(1.0, QColor(0, 0, 0, 0))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(aura)
        painter.drawEllipse(QPointF(cx, cy), aura_r, aura_r)

        # Back stardust motes
        self._draw_motes(painter, w, h, t, secondary, front=False)

        # 3. Outer celestial filigree ring + 8 Moon Phase medallions (CW)
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(self._outer_angle)
        outer_r = r_sigil * 1.02
        outer_r2 = r_sigil * 0.91

        # Solid deep nocturnal 2D crest base + bold dark-ink anime silhouette contour
        base_indigo = _lerp_rgb((14.0, 11.0, 32.0), primary, 0.14)
        painter.setPen(QPen(QColor(7, 5, 18, 240), 3.6))
        painter.setBrush(_qcolor(base_indigo, 240))
        painter.drawEllipse(QPointF(0, 0), outer_r, outer_r)

        # Bold filled 2D plum/accent moon-phase band
        outer_band = QPainterPath()
        outer_band.setFillRule(Qt.FillRule.OddEvenFill)
        outer_band.addEllipse(QPointF(0, 0), outer_r, outer_r)
        outer_band.addEllipse(QPointF(0, 0), outer_r2, outer_r2)
        band_rgb = _lerp_rgb((24.0, 18.0, 52.0), primary, 0.34)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(band_rgb, 238))
        painter.drawPath(outer_band)

        # Crisp metallic 2D double filigree lines
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_qcolor(secondary, 232), 2.0))
        painter.drawEllipse(QPointF(0, 0), outer_r, outer_r)
        painter.setPen(QPen(_qcolor(primary, 218), 1.4))
        painter.drawEllipse(QPointF(0, 0), outer_r2, outer_r2)

        # 24 delicate filigree ticks (8 major compass points with diamonds)
        for i in range(24):
            ang_deg = i * 15.0
            painter.save()
            painter.rotate(ang_deg)
            if i % 3 == 0:
                # Major compass spike + tiny diamond
                painter.setPen(QPen(_qcolor(secondary, 185), 1.25))
                painter.drawLine(QPointF(0, -outer_r2 + 2), QPointF(0, -outer_r - r_sigil * 0.055))
                d = r_sigil * 0.022
                diam = QPainterPath()
                diam.moveTo(0, -outer_r - d * 2.1)
                diam.lineTo(d * 0.72, -outer_r - d * 1.1)
                diam.lineTo(0, -outer_r - d * 0.1)
                diam.lineTo(-d * 0.72, -outer_r - d * 1.1)
                diam.closeSubpath()
                painter.setBrush(_qcolor(moon_rgb, 195))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawPath(diam)
            else:
                painter.setPen(QPen(_qcolor(secondary, 105), 0.9))
                painter.drawLine(QPointF(0, -outer_r2), QPointF(0, -outer_r + 2))
            painter.restore()

        # 8 Moon Phase medallions evenly spaced between major ticks
        moon_med_r = max(5.2, r_sigil * 0.068)
        orbit_moon_r = (outer_r + outer_r2) * 0.5
        for phase_idx in range(8):
            ang = math.radians(phase_idx * 45.0 + 22.5)
            mx = math.sin(ang) * orbit_moon_r
            my = -math.cos(ang) * orbit_moon_r
            painter.save()
            painter.translate(mx, my)
            painter.rotate(-self._outer_angle)  # keep moon phase upright relative to screen
            _draw_moon_phase(painter, phase_idx, moon_med_r, moon_rgb, secondary, 250.0)
            painter.restore()
        painter.restore()

        # 4. Middle counter-rotating 8-point astral star & 12 vector runes (CCW)
        painter.save()
        painter.translate(cx, cy)
        painter.rotate(self._mid_angle)
        mid_r = r_sigil * 0.80
        rune_r = r_sigil * 0.71
        star_r = r_sigil * 0.62

        # Bold filled 2D rune band backing & darker midnight star backing
        mid_fill = _lerp_rgb((16.0, 12.0, 38.0), primary, 0.18)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(mid_fill, 242))
        painter.drawEllipse(QPointF(0, 0), mid_r, mid_r)
        star_back = _lerp_rgb((12.0, 9.0, 30.0), primary, 0.12)
        painter.setBrush(_qcolor(star_back, 244))
        painter.drawEllipse(QPointF(0, 0), star_r, star_r)

        # Inscribed 8-point gothic star (bold two-tone flat 2D cel fills + double borders)
        sq_colors = (
            _lerp_rgb((26.0, 18.0, 58.0), primary, 0.45),
            _lerp_rgb((36.0, 24.0, 74.0), primary, 0.56),
        )
        sq_alphas = (236, 230)
        for sq_idx, sq_rot in enumerate((0.0, 45.0)):
            painter.save()
            painter.rotate(sq_rot)
            sq_half = star_r * 0.7071
            sq = QPainterPath()
            sq.addRect(QRectF(-sq_half, -sq_half, sq_half * 2, sq_half * 2))
            painter.setBrush(_qcolor(sq_colors[sq_idx], sq_alphas[sq_idx]))
            painter.setPen(QPen(_qcolor(secondary if sq_idx == 1 else primary, 200 + 40 * self._energy), 1.6))
            painter.drawPath(sq)
            sq_in = sq_half * 0.915
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_qcolor(secondary, 125 + 35 * self._energy), 0.85))
            painter.drawRect(QRectF(-sq_in, -sq_in, sq_in * 2, sq_in * 2))
            painter.restore()

        # Crisp 2D 4-point diamond stars at the 8 star vertices
        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(8):
            ang = math.radians(i * 45.0)
            vx, vy = math.sin(ang) * star_r, -math.cos(ang) * star_r
            dr = r_sigil * 0.026 * (1.0 + 0.18 * math.sin(t * 2.5 + i))
            dw = dr * 0.36
            painter.save()
            painter.translate(vx, vy)
            painter.rotate(i * 45.0)
            ds = QPainterPath()
            ds.moveTo(0, -dr); ds.lineTo(dw, -dw); ds.lineTo(dr, 0); ds.lineTo(dw, dw)
            ds.lineTo(0, dr); ds.lineTo(-dw, dw); ds.lineTo(-dr, 0); ds.lineTo(-dw, -dw)
            ds.closeSubpath()
            painter.setBrush(_qcolor(moon_rgb, 235))
            painter.drawPath(ds)
            painter.restore()

        # Delicate concentric rune track
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_qcolor(secondary, 105), 1.0))
        painter.drawEllipse(QPointF(0, 0), mid_r, mid_r)
        painter.setPen(QPen(_qcolor(primary, 120 + 50 * self._energy), 1.15))
        painter.drawEllipse(QPointF(0, 0), star_r, star_r)

        # 12 delicate vector-drawn geometric runes
        rune_size = max(4.5, r_sigil * 0.044)
        rune_pen = QPen(_qcolor(secondary, 185 + 55 * (self._energy + lip * 0.6)), 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(rune_pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for i in range(12):
            ang_deg = i * 30.0
            painter.save()
            painter.rotate(ang_deg)
            painter.translate(0, -rune_r)
            _draw_vector_rune(painter, i, rune_size)
            painter.restore()
        painter.restore()

        # 5. Voice-reactive harmonic starlight corona (48 radial rays)
        painter.save()
        painter.translate(cx, cy)
        corona_base = r_sigil * 0.45
        num_rays = 48
        for i in range(num_rays):
            ang = (i / num_rays) * math.tau + self._inner_angle * 0.012
            wave = (
                0.55 * math.sin(ang * 4.0 + t * 2.6)
                + 0.45 * math.sin(ang * 7.0 - t * 3.8)
            )
            voice_amp = lip * (0.19 + 0.14 * (0.5 + 0.5 * wave))
            idle_amp = 0.032 + 0.022 * (0.5 + 0.5 * math.sin(ang * 6.0 + t * 1.9))
            exec_amp = 0.050 * (self._energy + self._surge) * (0.5 + 0.5 * wave)
            ray_len = r_sigil * (idle_amp + voice_amp + exec_amp)
            is_major = (i % 6 == 0)
            if is_major:
                ray_len += r_sigil * 0.042
            r0 = corona_base
            r1 = corona_base + ray_len
            ca, sa = math.sin(ang), -math.cos(ang)
            col = secondary if is_major else primary
            alpha = 155 + 90 * min(1.0, lip * 1.4 + self._surge * 0.6) if is_major else 105 + 115 * min(1.0, lip * 1.6 + self._energy * 0.4)
            painter.setPen(QPen(_qcolor(col, alpha), 2.0 if is_major else 1.25, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(ca * r0, sa * r0), QPointF(ca * r1, sa * r1))

        # Deep opaque starry midnight inner sanctuary disc (exact match to mascot bg)
        has_mascot = self._mascot_src is not None
        disc_rgb = _MASCOT_BG_RGB if has_mascot else _lerp_rgb((10.0, 8.0, 26.0), primary, 0.12)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(_qcolor(disc_rgb, 255 if has_mascot else 248))
        painter.drawEllipse(QPointF(0, 0), corona_base, corona_base)

        if has_mascot:
            inner_r = corona_base * 0.89
            bloom_scale = 1.0 + lip * 0.025 + self._surge * 0.02
            draw_diam = max(16, int(round(inner_r * 2.0 * bloom_scale)))
            m_pm = self._ensure_mascot_cache(draw_diam)
            if m_pm is not None:
                painter.save()
                clip = QPainterPath()
                clip.addEllipse(QPointF(0, 0), inner_r, inner_r)
                painter.setClipPath(clip)
                painter.drawPixmap(
                    QRectF(-m_pm.width() * 0.5, -m_pm.height() * 0.5, m_pm.width(), m_pm.height()),
                    m_pm,
                    QRectF(0, 0, m_pm.width(), m_pm.height()),
                )
                # Subtle voice/mode accent rim glow inside the frame when active
                rim_a = 18.0 + 70.0 * min(1.0, lip * 1.15 + self._energy * 0.55 + self._surge * 0.5)
                if rim_a > 20.0:
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(_qcolor(primary, rim_a), max(3.0, inner_r * 0.085)))
                    painter.drawEllipse(QPointF(0, 0), inner_r, inner_r)
                painter.restore()

        # Subtle constellation pin-stars around the sanctuary disc margin
        painter.save()
        painter.rotate(self._inner_angle * 0.25)
        for si in range(8):
            sang = math.radians(si * 45.0 + (18.0 if si % 2 else 6.0))
            sdist = corona_base * ((0.81 if si % 2 == 0 else 0.74) if has_mascot else (0.76 if si % 2 == 0 else 0.64))
            sx, sy = math.sin(sang) * sdist, -math.cos(sang) * sdist
            sr = max(1.2, r_sigil * (0.011 if si % 2 == 0 else 0.008))
            sa = 145 + 85 * (0.5 + 0.5 * math.sin(t * 2.1 + si * 1.3))
            painter.setBrush(_qcolor(moon_rgb, sa))
            painter.drawEllipse(QPointF(sx, sy), sr, sr)
        painter.restore()

        # Crisp 2D double concentric grimoire sanctuary rings
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(_qcolor(primary, 200 + 45 * lip), 2.0))
        painter.drawEllipse(QPointF(0, 0), corona_base, corona_base)
        dash_pen = QPen(_qcolor(secondary, 175 + 45 * lip), 1.0, Qt.PenStyle.DashLine)
        dash_pen.setDashPattern([4.0, 4.0])
        painter.setPen(dash_pen)
        painter.drawEllipse(QPointF(0, 0), corona_base * 0.93, corona_base * 0.93)
        painter.setPen(QPen(_qcolor(moon_rgb, 225 + 30 * lip), 1.35))
        painter.drawEllipse(QPointF(0, 0), corona_base * 0.89, corona_base * 0.89)
        painter.restore()

        # 6. Fallback crescent moon & 4-point star when no mascot image is present
        if not has_mascot:
            painter.save()
            painter.translate(cx, cy)
            painter.rotate(-22.0)

            cres_r = r_sigil * 0.305 * (1.0 + lip * 0.04 + self._surge * 0.03)
            outer_circle = QPainterPath()
            outer_circle.addEllipse(QPointF(0, 0), cres_r, cres_r)
            cut_circle = QPainterPath()
            cut_circle.addEllipse(QPointF(cres_r * 0.36, -cres_r * 0.14), cres_r * 0.84, cres_r * 0.84)
            crescent = outer_circle.subtracted(cut_circle)

            # Bold dark-ink outer cel border + crisp flat pearl-silver fill
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(10, 7, 24, 210), 2.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(crescent)
            painter.setBrush(_qcolor(moon_rgb, 255))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(crescent)

            # Flat 2D anime cel-shadow band along the crescent's inner curve
            shadow_offset = QPainterPath()
            shadow_offset.addEllipse(QPointF(cres_r * 0.22, -cres_r * 0.08), cres_r * 0.88, cres_r * 0.88)
            cel_shadow = crescent.intersected(shadow_offset)
            painter.setBrush(_qcolor(primary, 85))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawPath(cel_shadow)

            # Sharp white outer rim highlight
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(255, 255, 255, 245), 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(crescent)

            # Crisp 2D 4-point celestial star cradled in the crescent hollow
            painter.translate(cres_r * 0.28, -cres_r * 0.10)
            painter.rotate(22.0)
            star_gem_r = r_sigil * (0.125 + 0.042 * lip + 0.030 * self._surge)

            # Crisp small 2D concentric halo ring around the star
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_qcolor(primary, 155 + 55 * lip), 1.2))
            painter.drawEllipse(QPointF(0, 0), star_gem_r * 0.72, star_gem_r * 0.72)

            # Diagonal crisp 2D sparkle lines
            d_r = star_gem_r * 0.62
            painter.setPen(QPen(_qcolor(secondary, 220), 1.15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            painter.drawLine(QPointF(-d_r * 0.707, -d_r * 0.707), QPointF(d_r * 0.707, d_r * 0.707))
            painter.drawLine(QPointF(-d_r * 0.707, d_r * 0.707), QPointF(d_r * 0.707, -d_r * 0.707))

            # Bold crisp white 2D 4-point star with dark-ink outer halo
            star4 = QPainterPath()
            waist = star_gem_r * 0.24
            pts = [
                QPointF(0, -star_gem_r),
                QPointF(waist, -waist),
                QPointF(star_gem_r, 0),
                QPointF(waist, waist),
                QPointF(0, star_gem_r),
                QPointF(-waist, waist),
                QPointF(-star_gem_r, 0),
                QPointF(-waist, -waist),
            ]
            star4.moveTo(pts[0])
            for pt in pts[1:]:
                star4.lineTo(pt)
            star4.closeSubpath()
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor(10, 7, 24, 210), 2.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            painter.drawPath(star4)
            painter.setBrush(QColor(255, 255, 255, 255))
            painter.setPen(QPen(_qcolor(primary, 185), 1.0))
            painter.drawPath(star4)
            painter.restore()

        # 7. Active spell ripples & sparks
        for rp in self._ripples:
            p = rp["age"] / rp["life"]
            ease = 1.0 - (1.0 - p) * (1.0 - p)
            rx = cx + rp["x"] * base_r
            ry = cy + rp["y"] * base_r
            rr = base_r * (0.14 + rp["max_r"] * ease)
            alpha = (1.0 - p) * 195.0
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(_qcolor(secondary, alpha), max(0.8, 3.2 * (1.0 - p))))
            painter.drawEllipse(QPointF(rx, ry), rr, rr)

        painter.setPen(Qt.PenStyle.NoPen)
        for sp in self._sparks:
            p = sp["age"] / sp["life"]
            alpha = (1.0 - p) * 240.0
            sx = cx + sp["x"] * base_r
            sy = cy + sp["y"] * base_r
            sz = sp["size"] * (1.0 - p * 0.55)
            painter.setBrush(_qcolor(moon_rgb if p < 0.35 else primary, alpha))
            painter.drawEllipse(QPointF(sx, sy), sz, sz)

        # Front stardust motes & drifting glowing rose petals
        self._draw_motes(painter, w, h, t, moon_rgb, front=True)
        self._draw_petals(painter, w, h, petal_rgb, secondary)

    def _draw_motes(self, painter: QPainter, w: int, h: int, t: float, rgb: tuple[float, float, float], front: bool) -> None:
        painter.setPen(Qt.PenStyle.NoPen)
        for m in self._motes:
            if (m["depth"] >= 0.65) != front:
                continue
            px = (m["x"] * 0.5 + 0.5) * w
            py = (m["y"] * 0.5 + 0.5) * h
            twinkle = 0.35 + 0.65 * (0.5 + 0.5 * math.sin(t * m["freq"] + m["phase"]))
            alpha = twinkle * (195.0 if front else 115.0)
            r = m["r"] * (0.85 + 0.35 * twinkle)
            painter.setBrush(_qcolor(rgb, alpha))
            if front:
                # Tiny crisp 2D 4-point anime sparkle
                sr = r * 2.1
                sw = sr * 0.28
                sp = QPainterPath()
                sp.moveTo(px, py - sr); sp.lineTo(px + sw, py - sw); sp.lineTo(px + sr, py); sp.lineTo(px + sw, py + sw)
                sp.lineTo(px, py + sr); sp.lineTo(px - sw, py + sw); sp.lineTo(px - sr, py); sp.lineTo(px - sw, py - sw)
                sp.closeSubpath()
                painter.drawPath(sp)
            else:
                painter.drawEllipse(QPointF(px, py), r, r)

    def _draw_petals(self, painter: QPainter, w: int, h: int, petal_rgb: tuple[float, float, float], rim_rgb: tuple[float, float, float]) -> None:
        for p in self._petals:
            px = (p["x"] * 0.5 + 0.5) * w
            py = (p["y"] * 0.5 + 0.5) * h
            sz = p["size"]
            painter.save()
            painter.translate(px, py)
            painter.rotate(math.degrees(p["rot"]))
            petal = QPainterPath()
            petal.moveTo(0, -sz)
            petal.cubicTo(sz * 0.85, -sz * 0.35, sz * 0.72, sz * 0.75, 0, sz)
            petal.cubicTo(-sz * 0.72, sz * 0.75, -sz * 0.85, -sz * 0.35, 0, -sz)
            painter.setBrush(_qcolor(petal_rgb, p["alpha"] * 205))
            painter.setPen(QPen(_qcolor(rim_rgb, p["alpha"] * 175), 0.9))
            painter.drawPath(petal)
            painter.restore()
