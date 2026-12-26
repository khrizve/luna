"""Live2D character stage for Luna (PyQt6 + live2d-py 1.1.x OpenGL backend).

Provides:
- Starter model downloader (official Live2D Cubism sample 'Mao')
- Recursive discovery & .model3.json metadata parsing
- Audio RMS lip-sync envelope extraction from Piper WAV files
- Live2DCanvas (QOpenGLWidget): 60 FPS rendering, eye/cursor tracking,
  idle ambient gaze, audio-driven lip-sync, zoom/pan, and click hit-testing
- Live2DCharacterStage (QFrame): docked side panel with live autonomous
  activities, mode reactions, greeting reactions, and interactive controls
"""

from __future__ import annotations

import datetime
import json
import logging
import math
import os
import random
import sys
import tempfile
import threading
import time
import wave
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

import requests
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout,
)

from lunar_sigil import LUNAR_SIGIL_ID, LunarSigilCanvas, find_backdrop_path, is_lunar_sigil_path

try:
    import numpy as np
    _NUMPY_AVAILABLE = True
except ImportError:
    _NUMPY_AVAILABLE = False

try:
    from OpenGL import GL as _GL
    from PIL import Image as _PILImage
    _BACKDROP_GL_AVAILABLE = _NUMPY_AVAILABLE
except Exception:
    _GL = None
    _PILImage = None
    _BACKDROP_GL_AVAILABLE = False

_stdio_lock = threading.Lock()


@contextmanager
def _suppress_c_output(stdout: bool = False, stderr: bool = False):
    with _stdio_lock:
        saved = {}
        devnull_fd = None
        try:
            if stdout:
                sys.stdout.flush()
            if stderr:
                sys.stderr.flush()
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            for flag, fd in ((stdout, 1), (stderr, 2)):
                if flag:
                    saved[fd] = os.dup(fd)
                    os.dup2(devnull_fd, fd)
        except OSError:
            pass
        try:
            yield
        finally:
            try:
                if stdout:
                    sys.stdout.flush()
                if stderr:
                    sys.stderr.flush()
            except OSError:
                pass
            for fd, orig in saved.items():
                try:
                    os.dup2(orig, fd)
                    os.close(orig)
                except OSError:
                    pass
            if devnull_fd is not None:
                try:
                    os.close(devnull_fd)
                except OSError:
                    pass


try:
    with _suppress_c_output(stdout=True, stderr=True):
        import live2d
    live2d.enableLog(False)
    _LIVE2D_AVAILABLE = True
except Exception as _exc:
    live2d = None
    _LIVE2D_AVAILABLE = False
    logging.warning(f"live2d-py unavailable — Live2D stage running in fallback mode: {_exc}")

# ------------------------------------------------------------
# Model paths & official Live2D 'Mao' starter model
# ------------------------------------------------------------
LIVE2D_MODELS_DIR = "models/live2d"
MAO_BASE_URL = "https://raw.githubusercontent.com/Live2D/CubismWebSamples/develop/Samples/Resources/Mao/"
MAO_FILES = (
    "Mao.moc3",
    "Mao.model3.json",
    "Mao.physics3.json",
    "Mao.pose3.json",
    "Mao.cdi3.json",
    "Mao.2048/texture_00.png",
    "expressions/exp_01.exp3.json",
    "expressions/exp_02.exp3.json",
    "expressions/exp_03.exp3.json",
    "expressions/exp_04.exp3.json",
    "expressions/exp_05.exp3.json",
    "expressions/exp_06.exp3.json",
    "expressions/exp_07.exp3.json",
    "expressions/exp_08.exp3.json",
    "motions/mtn_01.motion3.json",
    "motions/mtn_02.motion3.json",
    "motions/mtn_03.motion3.json",
    "motions/mtn_04.motion3.json",
    "motions/sample_01.motion3.json",
    "motions/special_01.motion3.json",
    "motions/special_02.motion3.json",
    "motions/special_03.motion3.json",
)

# Matching Luna's PANEL_BG (#0e0e26)
_BG_RGB = (14 / 255.0, 14 / 255.0, 38 / 255.0, 1.0)
_BACKDROP_FILES = ("gothic_moonlit_rose_balcony.png", "luna_banner.png")

_BACKDROP_VERT_SRC = """
#version 120
attribute vec2 a_pos;
varying vec2 v_uv;
void main() {
    v_uv = a_pos * 0.5 + 0.5;
    gl_Position = vec4(a_pos, 0.0, 1.0);
}
"""

_BACKDROP_FRAG_SRC = """
#version 120
varying vec2 v_uv;
uniform sampler2D u_tex;
uniform float u_hasTex;
uniform float u_useBanner;
uniform float u_time;
uniform vec2 u_uvScale;
uniform vec2 u_uvOffset;
uniform vec3 u_accent;
uniform float u_pulse;
uniform vec2 u_res;
uniform float u_texAspect;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453123);
}

void main() {
    // Deep night gradient base
    vec3 topCol = vec3(0.032, 0.028, 0.105);
    vec3 botCol = vec3(0.055, 0.042, 0.155);
    vec3 col = mix(botCol, topCol, v_uv.y);

    // Optional backdrop: full-bleed aspect-cover for landscape art; feathered portrait wings for vertical art on wide stages
    if (u_hasTex > 0.5 && u_useBanner > 0.5) {
        float winAspect = u_res.x / max(u_res.y, 1.0);
        if (winAspect <= u_texAspect || u_texAspect >= 1.1) {
            vec2 suv = vec2(v_uv.x, 1.0 - v_uv.y) * u_uvScale + u_uvOffset;
            vec3 tex = texture2D(u_tex, clamp(suv, 0.0, 1.0)).rgb;
            col = mix(col, tex * 0.88, 0.94);
        } else {
            // Subtle vertical moonlit mist in the side wings (no stretched duplicate artwork)
            float edgeGlow = exp(-pow((v_uv.x - 0.5) * 1.9, 2.0));
            col += vec3(0.09, 0.04, 0.19) * edgeGlow * (0.45 + 0.55 * (1.0 - v_uv.y));

            // Crisp full-height portrait artwork centered behind the Live2D character
            float span = u_texAspect / max(winAspect, 0.001);
            float leftEdge = 0.5 - span * 0.5;
            float localX = (v_uv.x - leftEdge) / max(span, 0.001);
            float feather = smoothstep(0.0, 0.24, localX) * smoothstep(1.0, 0.76, localX);
            if (feather > 0.001) {
                vec3 centerTex = texture2D(u_tex, vec2(clamp(localX, 0.0, 1.0), 1.0 - v_uv.y)).rgb;
                col = mix(col, centerTex * 0.88, feather * 0.96);
            }
        }
    }

    // Soft radial aura behind the character
    vec2 center = vec2(0.5, 0.56);
    vec2 aspect = vec2(u_res.x / max(u_res.y, 1.0), 1.0);
    float dist = length((v_uv - center) * aspect);
    float halo = exp(-dist * dist * 5.2);
    float breathe = 0.85 + 0.15 * sin(u_time * 1.4);
    float auraStrength = (0.14 + 0.24 * u_pulse) * breathe;
    col += u_accent * halo * auraStrength;

    // Gentle twinkling starfield in the upper two thirds
    vec2 grid = floor(v_uv * vec2(26.0, 44.0));
    vec2 local = fract(v_uv * vec2(26.0, 44.0)) - 0.5;
    float rnd = hash(grid);
    if (rnd > 0.94 && v_uv.y > 0.22) {
        vec2 jitter = vec2(hash(grid + 1.3), hash(grid + 7.1)) - 0.5;
        float sd = length(local - jitter * 0.55);
        float twinkle = 0.45 + 0.55 * sin(u_time * (1.5 + rnd * 2.5) + rnd * 40.0);
        float star = smoothstep(0.11, 0.0, sd) * twinkle * smoothstep(0.22, 0.75, v_uv.y);
        col += vec3(0.88, 0.86, 1.0) * star * 0.85;
    }

    // Soft edge vignette so the Live2D character pops cleanly
    float vig = smoothstep(1.05, 0.28, length((v_uv - vec2(0.5, 0.5)) * vec2(1.18, 1.05)));
    col *= mix(0.68, 1.0, vig);

    gl_FragColor = vec4(col, 1.0);
}
"""


def _hex_to_rgb_f(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return (0.58, 0.44, 0.86)
    try:
        return (int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)
    except ValueError:
        return (0.58, 0.44, 0.86)


def _find_backdrop_image(theme: str | None = None) -> str | None:
    p = find_backdrop_path(theme)
    return str(p.resolve()) if p is not None else None


class _BackdropRenderer:
    """Self-contained OpenGL #version 120 fullscreen atmospheric backdrop."""

    def __init__(self):
        self._program = 0
        self._vbo = 0
        self._tex = 0
        self._tex_size = (1, 1)
        self._has_tex = False
        self._pos_loc = -1
        self._uniforms: dict[str, int] = {}
        self._start_ts = time.monotonic()
        self._theme_name: str = "amethyst"
        self._dirty_tex: bool = False

    def set_theme(self, theme: str) -> None:
        key = (theme or "amethyst").strip().lower()
        if key != self._theme_name:
            self._theme_name = key
            self._dirty_tex = True

    def init_gl(self) -> bool:
        if not _BACKDROP_GL_AVAILABLE:
            return False
        import ctypes
        try:
            vs = _GL.glCreateShader(_GL.GL_VERTEX_SHADER)
            _GL.glShaderSource(vs, _BACKDROP_VERT_SRC)
            _GL.glCompileShader(vs)
            if not _GL.glGetShaderiv(vs, _GL.GL_COMPILE_STATUS):
                logging.debug(f"Backdrop vertex shader error: {_GL.glGetShaderInfoLog(vs)}")
                _GL.glDeleteShader(vs)
                return False

            fs = _GL.glCreateShader(_GL.GL_FRAGMENT_SHADER)
            _GL.glShaderSource(fs, _BACKDROP_FRAG_SRC)
            _GL.glCompileShader(fs)
            if not _GL.glGetShaderiv(fs, _GL.GL_COMPILE_STATUS):
                logging.debug(f"Backdrop fragment shader error: {_GL.glGetShaderInfoLog(fs)}")
                _GL.glDeleteShader(vs)
                _GL.glDeleteShader(fs)
                return False

            prog = _GL.glCreateProgram()
            _GL.glAttachShader(prog, vs)
            _GL.glAttachShader(prog, fs)
            _GL.glLinkProgram(prog)
            _GL.glDeleteShader(vs)
            _GL.glDeleteShader(fs)
            if not _GL.glGetProgramiv(prog, _GL.GL_LINK_STATUS):
                logging.debug(f"Backdrop program link error: {_GL.glGetProgramInfoLog(prog)}")
                _GL.glDeleteProgram(prog)
                return False

            self._program = prog
            self._pos_loc = _GL.glGetAttribLocation(prog, "a_pos")
            for u in ("u_tex", "u_hasTex", "u_useBanner", "u_time", "u_uvScale", "u_uvOffset", "u_accent", "u_pulse", "u_res", "u_texAspect"):
                self._uniforms[u] = _GL.glGetUniformLocation(prog, u)

            quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
            self._vbo = int(_GL.glGenBuffers(1))
            _GL.glBindBuffer(_GL.GL_ARRAY_BUFFER, self._vbo)
            _GL.glBufferData(_GL.GL_ARRAY_BUFFER, quad.nbytes, quad, _GL.GL_STATIC_DRAW)
            _GL.glBindBuffer(_GL.GL_ARRAY_BUFFER, 0)

            self._load_banner_texture()
            _ = ctypes  # keep imported for draw()
            return True
        except Exception as e:
            logging.debug(f"Backdrop init_gl failed: {e}")
            self.release_gl()
            return False

    def _load_banner_texture(self) -> None:
        img_path = _find_backdrop_image(self._theme_name)
        if not img_path or _PILImage is None:
            self._dirty_tex = False
            return
        try:
            if self._tex:
                _GL.glDeleteTextures(1, [self._tex])
                self._tex = 0
            img = _PILImage.open(img_path).convert("RGB")
            # Keep portrait backdrops crisp up to 2048px
            max_dim = 2048
            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim))
            data = np.asarray(img, dtype=np.uint8)
            h, w, _ = data.shape
            self._tex = int(_GL.glGenTextures(1))
            _GL.glBindTexture(_GL.GL_TEXTURE_2D, self._tex)
            _GL.glTexParameteri(_GL.GL_TEXTURE_2D, _GL.GL_TEXTURE_MIN_FILTER, _GL.GL_LINEAR)
            _GL.glTexParameteri(_GL.GL_TEXTURE_2D, _GL.GL_TEXTURE_MAG_FILTER, _GL.GL_LINEAR)
            _GL.glTexParameteri(_GL.GL_TEXTURE_2D, _GL.GL_TEXTURE_WRAP_S, _GL.GL_CLAMP_TO_EDGE)
            _GL.glTexParameteri(_GL.GL_TEXTURE_2D, _GL.GL_TEXTURE_WRAP_T, _GL.GL_CLAMP_TO_EDGE)
            _GL.glPixelStorei(_GL.GL_UNPACK_ALIGNMENT, 1)
            _GL.glTexImage2D(_GL.GL_TEXTURE_2D, 0, _GL.GL_RGB, w, h, 0, _GL.GL_RGB, _GL.GL_UNSIGNED_BYTE, data)
            _GL.glBindTexture(_GL.GL_TEXTURE_2D, 0)
            self._tex_size = (w, h)
            self._has_tex = True
        except Exception as e:
            logging.debug(f"Backdrop texture load failed: {e}")
            self._has_tex = False
        finally:
            self._dirty_tex = False

    def draw(self, width: int, height: int, accent_rgb: tuple[float, float, float], pulse: float, use_banner: bool) -> None:
        if not self._program or not self._vbo or width <= 0 or height <= 0:
            return
        if self._dirty_tex:
            self._load_banner_texture()
        import ctypes
        try:
            _GL.glDisable(_GL.GL_DEPTH_TEST)
            _GL.glDisable(_GL.GL_BLEND)
            _GL.glUseProgram(self._program)

            # Center aspect-cover UV transform so the moon, crescent, castle, and balcony frame symmetrically.
            tw, th = self._tex_size
            tex_aspect = tw / max(th, 1.0)
            win_aspect = width / max(height, 1.0)
            if win_aspect < tex_aspect:
                uv_sx = win_aspect / tex_aspect
                uv_sy = 1.0
                uv_ox = (1.0 - uv_sx) * 0.5
                uv_oy = 0.0
            else:
                uv_sx = 1.0
                uv_sy = tex_aspect / win_aspect
                uv_ox = 0.0
                uv_oy = (1.0 - uv_sy) * 0.82

            _GL.glActiveTexture(_GL.GL_TEXTURE0)
            _GL.glBindTexture(_GL.GL_TEXTURE_2D, self._tex if self._has_tex else 0)
            _GL.glUniform1i(self._uniforms["u_tex"], 0)
            _GL.glUniform1f(self._uniforms["u_hasTex"], 1.0 if self._has_tex else 0.0)
            _GL.glUniform1f(self._uniforms["u_useBanner"], 1.0 if use_banner else 0.0)
            _GL.glUniform1f(self._uniforms["u_time"], float(time.monotonic() - self._start_ts))
            _GL.glUniform2f(self._uniforms["u_uvScale"], uv_sx, uv_sy)
            _GL.glUniform2f(self._uniforms["u_uvOffset"], uv_ox, uv_oy)
            _GL.glUniform3f(self._uniforms["u_accent"], accent_rgb[0], accent_rgb[1], accent_rgb[2])
            _GL.glUniform1f(self._uniforms["u_pulse"], float(pulse))
            _GL.glUniform2f(self._uniforms["u_res"], float(width), float(height))
            _GL.glUniform1f(self._uniforms["u_texAspect"], float(tex_aspect))

            _GL.glBindBuffer(_GL.GL_ARRAY_BUFFER, self._vbo)
            _GL.glEnableVertexAttribArray(self._pos_loc)
            _GL.glVertexAttribPointer(self._pos_loc, 2, _GL.GL_FLOAT, _GL.GL_FALSE, 0, ctypes.c_void_p(0))
            _GL.glDrawArrays(_GL.GL_TRIANGLE_STRIP, 0, 4)

            # Restore clean GL state for live2d's renderer
            _GL.glDisableVertexAttribArray(self._pos_loc)
            _GL.glBindBuffer(_GL.GL_ARRAY_BUFFER, 0)
            _GL.glBindTexture(_GL.GL_TEXTURE_2D, 0)
            _GL.glUseProgram(0)
            _GL.glEnable(_GL.GL_BLEND)
        except Exception as e:
            logging.debug(f"Backdrop draw error: {e}")

    def release_gl(self) -> None:
        if not _BACKDROP_GL_AVAILABLE:
            return
        try:
            if self._tex:
                _GL.glDeleteTextures(1, [self._tex])
                self._tex = 0
            if self._vbo:
                _GL.glDeleteBuffers(1, [self._vbo])
                self._vbo = 0
            if self._program:
                _GL.glDeleteProgram(self._program)
                self._program = 0
        except Exception:
            pass
        self._has_tex = False

_MODE_COLORS = {
    "idle": "#9370db",
    "listening": "#00e5ff",
    "speaking": "#ff69b4",
    "executing": "#ffd76a",
    "confirm": "#ff4d4d",
}

_DAY_ACTIVITIES = [
    ("Stargazing…", "Idle", (-0.35, 0.35)),
    ("Studying a grimoire…", "Idle", (0.15, -0.35)),
    ("Practicing arcane charms…", "TapBody", (0.0, 0.15)),
    ("Daydreaming…", "Idle", (0.4, 0.25)),
    ("Humming softly…", "Idle", (-0.2, 0.0)),
    ("Checking your schedule…", "Idle", (-0.3, -0.25)),
]

_NIGHT_ACTIVITIES = [
    ("Keeping night watch…", "Idle", (0.25, 0.3)),
    ("Getting a little sleepy…", "Idle", (0.0, -0.2)),
    ("Listening to the moonlight…", "Idle", (-0.35, 0.4)),
    ("Resting by the lamp…", "Idle", (0.2, -0.1)),
]

_PROCEDURAL_EXPRESSION_NAMES = (
    "curious", "happy", "playful", "surprised", "shy", "wink", "sleepy",
)
_PROCEDURAL_EXPRESSIONS: dict[str, dict[str, float]] = {
    "curious": {
        "ParamBrowLY": 0.45, "ParamBrowRY": -0.15,
        "ParamBrowLAngle": 0.20, "ParamBrowRAngle": -0.20,
        "ParamMouthForm": 0.20,
    },
    "happy": {
        "ParamEyeLSmile": 0.85, "ParamEyeRSmile": 0.85,
        "ParamMouthForm": 0.90, "ParamCheek": 0.35,
        "ParamBrowLY": 0.25, "ParamBrowRY": 0.25,
    },
    "playful": {
        "ParamEyeLSmile": 0.65, "ParamEyeRSmile": 0.65,
        "ParamMouthForm": 0.75, "ParamMouthOpenY": 0.22,
        "ParamCheek": 0.55, "ParamBrowLY": 0.30, "ParamBrowRY": -0.10,
    },
    "surprised": {
        "ParamBrowLY": 0.85, "ParamBrowRY": 0.85,
        "ParamMouthForm": -0.20, "ParamMouthOpenY": 0.45,
        "ParamEyeLOpen": 1.0, "ParamEyeROpen": 1.0,
    },
    "shy": {
        "ParamCheek": 1.0, "ParamEyeLSmile": 0.45, "ParamEyeRSmile": 0.45,
        "ParamBrowLY": -0.20, "ParamBrowRY": -0.20,
        "ParamBrowLAngle": 0.45, "ParamBrowRAngle": 0.45,
        "ParamMouthForm": 0.35,
    },
    "wink": {
        "ParamEyeROpen": 0.0, "ParamEyeLSmile": 0.60, "ParamEyeRSmile": 1.0,
        "ParamMouthForm": 0.85, "ParamCheek": 0.45,
        "ParamBrowRY": -0.25, "ParamBrowLY": 0.20,
    },
    "sleepy": {
        "ParamEyeLOpen": 0.45, "ParamEyeROpen": 0.45,
        "ParamBrowLY": -0.35, "ParamBrowRY": -0.35,
        "ParamMouthForm": -0.15,
    },
}
_PROCEDURAL_EXPR_PARAM_IDS = tuple(sorted({
    pid for preset in _PROCEDURAL_EXPRESSIONS.values() for pid in preset
}))

# Module-level flag so live2d.init() / glInit() are managed cleanly across widgets.
_live2d_initialized = False
_live2d_gl_ready = False


def is_live2d_available() -> bool:
    return _LIVE2D_AVAILABLE


def ensure_starter_model(
    models_dir: str = LIVE2D_MODELS_DIR,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> str | None:
    """Download the official Live2D Cubism sample 'Mao' model if missing.

    Returns the absolute path to Mao.model3.json, or None on failure.
    """
    mao_dir = Path(models_dir) / "Mao"
    mao_dir.mkdir(parents=True, exist_ok=True)
    total = len(MAO_FILES)

    for idx, rel_path in enumerate(MAO_FILES, start=1):
        dest = mao_dir / rel_path
        if dest.exists() and dest.stat().st_size > 0:
            if progress_cb:
                progress_cb(idx, total, rel_path)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        url = MAO_BASE_URL + rel_path
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            tmp = dest.with_suffix(dest.suffix + ".part")
            with open(tmp, "wb") as f:
                f.write(resp.content)
            tmp.replace(dest)
            logging.info(f"Downloaded Live2D asset: {rel_path}")
        except Exception as e:
            logging.error(f"Failed downloading Live2D asset {url}: {e}")
            return None
        if progress_cb:
            progress_cb(idx, total, rel_path)

    model_json = mao_dir / "Mao.model3.json"
    return str(model_json.resolve()) if model_json.exists() else None


def discover_live2d_models(models_dir: str = LIVE2D_MODELS_DIR) -> list[dict]:
    """Recursively scan models_dir for *.model3.json files."""
    root = Path(models_dir)
    if not root.exists():
        return []
    found: list[dict] = []
    for path in sorted(root.rglob("*.model3.json")):
        found.append({
            "name": path.parent.name,
            "path": str(path.resolve()),
        })
    found.sort(key=lambda it: it["name"].lower())
    return found


_ACCESSORY_PART_RULES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("tails", "Tails", ("尻尾", "しっぽ", "tail", "sipo")),
    ("glasses", "Glasses", ("メガネ", "眼鏡", "めがね", "glass")),
    ("ears", "Ears", ("ケモミミ", "けもみみ", "獣耳", "狐耳", "猫耳", "犬耳", "兎耳", "kemonomimi", "animal_ear", "fox_ear", "cat_ear", "bunny_ear")),
)


def resolve_outfit_texture(model_json_path: str | None, outfit_mode: str, theme: str) -> str | None:
    if str(outfit_mode).strip().lower() != "gothic" or not model_json_path:
        return None
    outfits_dir = Path(model_json_path).parent / "outfits"
    if not outfits_dir.is_dir():
        return None
    tkey = (theme or "amethyst").strip().lower()
    for candidate in (outfits_dir / f"gothic_{tkey}.png", outfits_dir / "gothic_amethyst.png"):
        if candidate.is_file():
            return str(candidate.resolve())
    found = sorted(outfits_dir.glob("gothic_*.png"))
    return str(found[0].resolve()) if found else None


def _write_temp_outfit_model_json(model_json_path: str, texture_path: str) -> str:
    base = Path(model_json_path).resolve().parent
    with open(model_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    def _abs(val: str) -> str:
        p = Path(val)
        return str(p if p.is_absolute() else (base / p).resolve())

    refs = data.get("FileReferences") or {}
    for key in ("Moc", "Physics", "DisplayInfo", "Pose", "UserData"):
        if isinstance(refs.get(key), str) and refs[key]:
            refs[key] = _abs(refs[key])
    if isinstance(refs.get("Expressions"), list):
        for expr in refs["Expressions"]:
            if isinstance(expr, dict) and isinstance(expr.get("File"), str) and expr["File"]:
                expr["File"] = _abs(expr["File"])
    if isinstance(refs.get("Motions"), dict):
        for items in refs["Motions"].values():
            if isinstance(items, list):
                for m in items:
                    if isinstance(m, dict) and isinstance(m.get("File"), str) and m["File"]:
                        m["File"] = _abs(m["File"])
    refs["Textures"] = [str(Path(texture_path).resolve())]
    data["FileReferences"] = refs

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(data, tmp)
        return tmp.name


def parse_model_metadata(model_json_path: str) -> dict:
    """Parse a Cubism 3/4 .model3.json file for lip-sync IDs, expressions, motions, hit areas."""
    meta = {
        "lip_sync_ids": ["ParamMouthOpenY", "ParamA"],
        "eye_blink_ids": [],
        "expressions": [],
        "motions": {},
        "motion_lookup": {},
        "hit_areas": [],
        "hidden_parts": [],
        "toggleable_parts": [],
        "has_gothic_outfit": False,
        "scale": None,
        "offset_y": None,
    }
    try:
        with open(model_json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logging.error(f"Failed parsing model metadata {model_json_path}: {e}")
        return meta

    for grp in data.get("Groups", []) or []:
        if grp.get("Name") == "LipSync" and grp.get("Ids"):
            meta["lip_sync_ids"] = list(grp["Ids"])
        elif grp.get("Name") == "EyeBlink" and grp.get("Ids"):
            meta["eye_blink_ids"] = list(grp["Ids"])

    refs = data.get("FileReferences", {}) or {}
    meta["expressions"] = [
        e["Name"] for e in (refs.get("Expressions") or []) if isinstance(e, dict) and e.get("Name")
    ]
    motions = refs.get("Motions") or {}
    lookup: dict[str, list[tuple[str, int]]] = {
        "idle": [], "head": [], "body": [], "greet": [], "action": [],
    }
    if isinstance(motions, dict):
        meta["motions"] = {
            k: len(v) for k, v in motions.items() if isinstance(v, list) and len(v) > 0
        }
        for grp_name, items in motions.items():
            if not isinstance(items, list):
                continue
            g_low = grp_name.lower()
            for idx, item in enumerate(items):
                file_path = item.get("File", "") if isinstance(item, dict) else ""
                stem = Path(file_path).stem.lower()
                if stem.endswith(".motion3"):
                    stem = stem[:-8]
                ref = (grp_name, idx)
                if (g_low == "idle" or stem.startswith("idle")) and "touch_idle" not in stem:
                    lookup["idle"].append(ref)
                if "head" in g_low or "head" in stem:
                    lookup["head"].append(ref)
                if any(tok in g_low or tok in stem for tok in ("body", "tap", "main_", "touch_special")):
                    lookup["body"].append(ref)
                if any(tok in g_low or tok in stem for tok in ("login", "home", "wedding", "complete")):
                    lookup["greet"].append(ref)
                if any(tok in g_low or tok in stem for tok in ("special", "main_", "effect", "complete", "tapbody")):
                    lookup["action"].append(ref)
    meta["motion_lookup"] = {k: v for k, v in lookup.items() if v}
    meta["hit_areas"] = [
        h.get("Name", "") for h in (data.get("HitAreas") or []) if isinstance(h, dict) and h.get("Name")
    ]
    cdi_rel = refs.get("DisplayInfo")
    if isinstance(cdi_rel, str) and cdi_rel:
        cdi_path = Path(model_json_path).parent / cdi_rel
        if cdi_path.exists():
            try:
                with open(cdi_path, "r", encoding="utf-8") as f:
                    cdi = json.load(f)
                seen_keys: set[str] = set()
                for part in cdi.get("Parts") or []:
                    if not isinstance(part, dict) or not part.get("Id"):
                        continue
                    hay = f"{part.get('Name', '')} {part.get('Id', '')}".lower()
                    for key, label, tokens in _ACCESSORY_PART_RULES:
                        if key not in seen_keys and any(tok in hay for tok in tokens):
                            seen_keys.add(key)
                            meta["toggleable_parts"].append({
                                "key": key,
                                "label": label,
                                "part_id": str(part["Id"]),
                            })
            except Exception as e:
                logging.debug(f"Failed parsing DisplayInfo {cdi_path}: {e}")
    overrides_path = Path(model_json_path).parent / "luna_overrides.json"
    if overrides_path.exists():
        try:
            with open(overrides_path, "r", encoding="utf-8") as f:
                ov = json.load(f)
            if isinstance(ov.get("hidden_parts"), list):
                meta["hidden_parts"] = [str(p) for p in ov["hidden_parts"]]
            if isinstance(ov.get("scale"), (int, float)):
                meta["scale"] = float(ov["scale"])
            if isinstance(ov.get("offset_y"), (int, float)):
                meta["offset_y"] = float(ov["offset_y"])
        except Exception as e:
            logging.debug(f"Failed reading {overrides_path}: {e}")
    meta["has_gothic_outfit"] = resolve_outfit_texture(model_json_path, "gothic", "amethyst") is not None
    return meta


# ------------------------------------------------------------
# Audio RMS lip-sync envelope extraction
# ------------------------------------------------------------
def compute_rms_envelope(wav_path: str, fps: int = 30) -> list[float]:
    """Extract a smoothed [0.0, 1.0] loudness envelope from a 16-bit PCM WAV file."""
    if not wav_path or not os.path.exists(wav_path) or fps <= 0:
        return []
    try:
        with wave.open(wav_path, "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except Exception as e:
        logging.debug(f"compute_rms_envelope failed for {wav_path}: {e}")
        return []

    if not raw or sample_rate <= 0:
        return []

    chunk_size = max(1, sample_rate // fps)

    if _NUMPY_AVAILABLE and sample_width == 2:
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            usable = (len(samples) // channels) * channels
            samples = samples[:usable].reshape(-1, channels).mean(axis=1)
        if len(samples) == 0:
            return []
        n_chunks = int(np.ceil(len(samples) / chunk_size))
        rms_vals = []
        for i in range(n_chunks):
            seg = samples[i * chunk_size:(i + 1) * chunk_size]
            if seg.size == 0:
                continue
            rms_vals.append(float(np.sqrt(np.mean(seg * seg))))
        if not rms_vals:
            return []
        peak = max(float(np.percentile(rms_vals, 95)), 0.06)
    else:
        # Pure-Python fallback for 16-bit PCM
        import math
        import struct
        if sample_width != 2:
            return []
        total_samples = len(raw) // 2
        ints = struct.unpack(f"<{total_samples}h", raw)
        if channels > 1:
            mono = [
                sum(ints[i:i + channels]) / (channels * 32768.0)
                for i in range(0, total_samples - channels + 1, channels)
            ]
        else:
            mono = [v / 32768.0 for v in ints]
        if not mono:
            return []
        rms_vals = []
        for i in range(0, len(mono), chunk_size):
            seg = mono[i:i + chunk_size]
            rms_vals.append(math.sqrt(sum(x * x for x in seg) / len(seg)))
        sorted_rms = sorted(rms_vals)
        p95 = sorted_rms[min(len(sorted_rms) - 1, int(0.95 * len(sorted_rms)))]
        peak = max(p95, 0.06)

    envelope: list[float] = []
    prev = 0.0
    for val in rms_vals:
        norm = min(1.0, max(0.0, val / peak))
        if norm < 0.05:
            norm = 0.0
        # Faster attack so plosives pop; softer release so mouth closes naturally.
        alpha = 0.55 if norm > prev else 0.35
        smoothed = prev + alpha * (norm - prev)
        if smoothed < 0.03:
            smoothed = 0.0
        envelope.append(round(smoothed, 4))
        prev = smoothed
    return envelope


# ------------------------------------------------------------
# OpenGL Live2D Canvas
# ------------------------------------------------------------
class Live2DCanvas(QOpenGLWidget):
    """60 FPS OpenGL widget hosting a single live2d.Model instance."""

    DEFAULT_SCALE = 1.0

    sig_interacted = pyqtSignal(str)
    sig_model_loaded = pyqtSignal(str, dict)
    sig_model_error = pyqtSignal(str)

    def __init__(self, model_path: str | None = None, parent=None):
        super().__init__(parent)
        self._model_path = model_path
        self._pending_model_path: str | None = None
        self._model = None
        self._gl_initialized = False
        self._connected_ctx = None
        self._shut_down = False
        self._meta = {
            "lip_sync_ids": ["ParamMouthOpenY", "ParamA"],
            "expressions": [],
            "motions": {},
            "hit_areas": [],
        }
        self._expr_index = -1

        # Backdrop state
        self._backdrop = _BackdropRenderer()
        self._backdrop_ready = False
        self._backdrop_enabled = True
        self._accent_rgb = _hex_to_rgb_f("#9370db")
        self._aura_target = 0.0
        self._aura_pulse = 0.0

        # View framing
        self._default_scale = self.DEFAULT_SCALE
        self._default_offset_y = 0.0
        self._scale = self._default_scale
        self._offset_x = 0.0
        self._offset_y = self._default_offset_y
        self._panning = False
        self._pan_start = None
        self._active = False

        # Eye/head tracking
        self.cursor_tracking = True
        self._last_cursor_global = None
        self._last_cursor_move_ts = time.monotonic()
        self._look_x = 0.0  # normalized [-1, 1]
        self._look_y = 0.0  # normalized [-1, 1]
        self._ambient_target = (0.0, 0.0)

        # Lip-sync
        self.lip_sync_enabled = True
        self._lip_envelope: list[float] = []
        self._lip_fps = 30
        self._lip_start_ts = 0.0
        self._lip_value = 0.0

        # Active model cache of valid param IDs & part visibility overrides
        self._param_ids: set[str] = set()
        self._part_index_map: dict[str, int] = {}
        self._user_hidden_parts: set[str] = set()
        self._part_opacity_overrides: dict[int, float] = {}
        self._hidden_part_indices: list[int] = []
        self._theme_name: str = "amethyst"
        self._outfit_mode: str = "original"

        # Procedural animation fallback (for rigs without motions/expressions/blink)
        self._needs_proc_blink = False
        self._needs_proc_expressions = False
        self._needs_proc_motions = False
        self._proc_start_ts = time.monotonic()
        self._last_frame_ts = self._proc_start_ts
        self._blink_start_ts = 0.0
        self._next_blink_ts = self._proc_start_ts + random.uniform(1.8, 3.5)
        self._blink_was_double = False
        self._proc_expr_name: str | None = None
        self._proc_expr_until = 0.0
        self._proc_expr_cur: dict[str, float] = {}
        self._proc_pose_cur: dict[str, float] = {}
        self._proc_gesture: str | None = None
        self._proc_gesture_start = 0.0
        self._proc_gesture_dur = 1.0
        self._proc_gesture_dir = 1.0

        self.setMinimumSize(210, 380)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._render_timer = QTimer(self)
        self._render_timer.timeout.connect(self._on_tick)

    # ---------------- properties / state ----------------
    @property
    def metadata(self) -> dict:
        return self._meta

    @property
    def current_model_path(self) -> str | None:
        return self._model_path

    def set_ambient_target(self, nx: float, ny: float) -> None:
        self._ambient_target = (max(-1.0, min(1.0, nx)), max(-1.0, min(1.0, ny)))

    def set_accent_rgb(self, r: float, g: float, b: float) -> None:
        self._accent_rgb = (float(r), float(g), float(b))

    def set_aura_pulse(self, level: float) -> None:
        self._aura_target = max(0.0, min(1.0, float(level)))

    def set_theme(self, theme: str) -> None:
        key = (theme or "amethyst").strip().lower()
        changed = key != self._theme_name
        self._theme_name = key
        self._backdrop.set_theme(key)
        if (
            changed
            and self._outfit_mode == "gothic"
            and self._gl_initialized
            and self._model_path
            and self._meta.get("has_gothic_outfit")
        ):
            self.load_model(self._model_path)
        else:
            self.update()

    def set_outfit_mode(self, mode: str, reload_if_loaded: bool = True) -> None:
        norm = "gothic" if str(mode).strip().lower() == "gothic" else "original"
        changed = norm != self._outfit_mode
        self._outfit_mode = norm
        if changed and reload_if_loaded and self._gl_initialized and self._model_path:
            self.load_model(self._model_path)

    def set_backdrop_enabled(self, enabled: bool) -> None:
        self._backdrop_enabled = bool(enabled)

    def _sync_part_overrides(self) -> None:
        hidden = set(self._meta.get("hidden_parts") or []) | self._user_hidden_parts
        overrides: dict[int, float] = {}
        for item in self._meta.get("toggleable_parts") or []:
            pid = item.get("part_id")
            if pid in self._part_index_map:
                overrides[self._part_index_map[pid]] = 0.0 if pid in hidden else 1.0
        for pid in hidden:
            if pid in self._part_index_map:
                overrides[self._part_index_map[pid]] = 0.0
        self._part_opacity_overrides = overrides
        self._hidden_part_indices = [idx for idx, op in overrides.items() if op == 0.0]

    def set_hidden_parts(self, part_ids) -> None:
        self._user_hidden_parts = {str(p) for p in (part_ids or [])}
        self._sync_part_overrides()
        self.update()

    def set_part_visible(self, part_id: str, visible: bool) -> None:
        pid = str(part_id)
        if visible:
            self._user_hidden_parts.discard(pid)
        else:
            self._user_hidden_parts.add(pid)
        self._sync_part_overrides()
        self.update()

    def set_cursor_tracking(self, enabled: bool) -> None:
        self.cursor_tracking = bool(enabled)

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

    def set_default_framing(self, scale: float, offset_y: float = 0.0) -> None:
        self._default_scale = max(0.35, min(2.5, float(scale)))
        self._default_offset_y = max(-1.5, min(1.5, float(offset_y)))
        self._scale = self._default_scale
        self._offset_x = 0.0
        self._offset_y = self._default_offset_y
        self._apply_view_transform()

    def reset_view(self) -> None:
        self._scale = self._default_scale
        self._offset_x = 0.0
        self._offset_y = self._default_offset_y
        self._apply_view_transform()

    def set_zoom(self, scale: float) -> None:
        self._scale = max(0.35, min(2.5, scale))
        self._apply_view_transform()

    def set_offset(self, dx: float, dy: float) -> None:
        self._offset_x = max(-1.5, min(1.5, dx))
        self._offset_y = max(-1.5, min(1.5, dy))
        self._apply_view_transform()

    # ---------------- model management ----------------
    def load_model(self, model_path: str) -> None:
        if not _LIVE2D_AVAILABLE:
            self.sig_model_error.emit("live2d-py is not installed.")
            return
        if not model_path or not os.path.exists(model_path):
            self.sig_model_error.emit(f"Model file not found: {model_path}")
            return
        if not self._gl_initialized:
            self._model_path = model_path
            self._pending_model_path = model_path
            return
        self.makeCurrent()
        try:
            self._load_model_on_current_ctx(model_path)
        finally:
            self.doneCurrent()

    def _load_model_on_current_ctx(self, model_path: str) -> None:
        if self._model is not None:
            try:
                self._model.DestroyRenderer()
            except Exception:
                pass
            self._model = None
        try:
            meta = parse_model_metadata(model_path)
            model = live2d.Model()
            tex_override = resolve_outfit_texture(model_path, self._outfit_mode, self._theme_name)
            if tex_override:
                tmp_json = _write_temp_outfit_model_json(model_path, tex_override)
                try:
                    model.LoadModelJson(tmp_json, True)
                finally:
                    try:
                        os.remove(tmp_json)
                    except OSError:
                        pass
            else:
                model.LoadModelJson(model_path, True)
            model.SetAutoBlink(True)
            model.SetAutoBreath(True)
            dpr = max(1.0, float(self.devicePixelRatioF()))
            model.Resize(max(1, int(self.width() * dpr)), max(1, int(self.height() * dpr)))
            self._model = model
            self._model_path = model_path
            self._meta = meta
            self._expr_index = -1
            try:
                self._param_ids = set(model.GetParamIds())
            except Exception:
                self._param_ids = set()
            self._configure_procedural_flags(meta)
            try:
                self._part_index_map = {pname: idx for idx, pname in enumerate(model.GetPartIds())}
            except Exception:
                self._part_index_map = {}
            self._sync_part_overrides()
            for idx, op in self._part_opacity_overrides.items():
                try:
                    model.SetPartOpacity(idx, op)
                except Exception:
                    pass
            auto_scale, auto_offset_y = (self.DEFAULT_SCALE, 0.0)
            if meta.get("scale") is None or meta.get("offset_y") is None:
                auto_scale, auto_offset_y = self._compute_auto_framing(model)
            if meta.get("scale") is not None:
                self._default_scale = max(0.35, min(2.5, float(meta["scale"])))
            else:
                self._default_scale = max(0.35, min(2.5, auto_scale))
            self._scale = self._default_scale
            if meta.get("offset_y") is not None:
                self._default_offset_y = max(-1.5, min(1.5, float(meta["offset_y"])))
            else:
                self._default_offset_y = max(-1.5, min(1.5, auto_offset_y))
            self._offset_y = self._default_offset_y
            self._offset_x = 0.0
            self._apply_view_transform()
            self._start_idle_motion()
            self.sig_model_loaded.emit(model_path, meta)
            logging.info(f"Loaded Live2D model: {model_path}")
        except Exception as e:
            logging.error(f"Failed loading Live2D model {model_path}: {e}")
            self._model = None
            self.sig_model_error.emit(str(e))

    def _compute_auto_framing(self, model) -> tuple[float, float]:
        """Compute (scale, offset_y) so off-center models (e.g. VTuber rigs whose
        origin sits at chest/face height) fit cleanly head-to-toe while leaving
        already centered models (Mao, Haru) at native (1.0, 0.0) framing."""
        try:
            model.SetScale(self.DEFAULT_SCALE)
            model.SetOffset(0.0, 0.0)
            model.Update()
            _, canvas_h = model.GetCanvasSize()
            max_drawable_h = float(canvas_h) * 1.35 if canvas_h and canvas_h > 0 else float("inf")
            sy_base = float(model.GetMvp()[5])
            if sy_base <= 1e-6:
                return (self.DEFAULT_SCALE, 0.0)

            min_y, max_y = float("inf"), float("-inf")
            for idx in range(len(model.GetDrawableIds())):
                verts = model.GetDrawableVertices(idx)
                if not verts:
                    continue
                ys = verts[1::2]
                lo, hi = min(ys), max(ys)
                if (hi - lo) > max_drawable_h:
                    continue
                if lo < min_y:
                    min_y = lo
                if hi > max_y:
                    max_y = hi

            if not (min_y < max_y):
                return (self.DEFAULT_SCALE, 0.0)

            top_ndc = max_y * sy_base
            bot_ndc = min_y * sy_base
            mid_ndc = 0.5 * (top_ndc + bot_ndc)
            if abs(mid_ndc) <= 0.15 and bot_ndc >= -1.08 and top_ndc <= 1.20:
                return (self.DEFAULT_SCALE, 0.0)

            target_h = 1.92
            target_bot = -0.98
            span_ndc = top_ndc - bot_ndc
            scale = max(0.35, min(2.5, min(self.DEFAULT_SCALE, target_h / span_ndc)))
            offset_y = max(-1.5, min(1.5, target_bot - min_y * (sy_base * scale)))
            return (scale, offset_y)
        except Exception as e:
            logging.debug(f"Auto framing skipped: {e}")
            return (self.DEFAULT_SCALE, 0.0)

    def _apply_view_transform(self) -> None:
        if self._model is None:
            return
        try:
            self._model.SetScale(self._scale)
            self._model.SetOffset(self._offset_x, self._offset_y)
        except Exception:
            pass

    def _start_idle_motion(self) -> None:
        if self._model is None:
            return
        self.trigger_semantic_motion("idle", force=False, priority_override=live2d.MotionPriority.IDLE)

    def _configure_procedural_flags(self, meta: dict) -> None:
        self._needs_proc_blink = (not bool(meta.get("eye_blink_ids"))) and bool(
            self._param_ids & {"ParamEyeLOpen", "ParamEyeROpen"}
        )
        self._needs_proc_expressions = not bool(meta.get("expressions"))
        self._needs_proc_motions = not bool(meta.get("motions"))
        now = time.monotonic()
        self._proc_expr_name = None
        self._proc_expr_until = 0.0
        self._proc_expr_cur = {}
        self._proc_pose_cur = {}
        self._proc_gesture = None
        self._blink_start_ts = 0.0
        self._next_blink_ts = now + random.uniform(1.5, 3.0)
        self._blink_was_double = False

    def _start_procedural_gesture(self, bucket: str) -> None:
        now = time.monotonic()
        if bucket == "idle" and self._proc_gesture is not None and (now - self._proc_gesture_start) < self._proc_gesture_dur:
            return
        durations = {"head": 1.2, "body": 1.0, "greet": 1.3, "action": 1.4, "idle": 1.5}
        self._proc_gesture = bucket
        self._proc_gesture_start = now
        self._proc_gesture_dur = durations.get(bucket, 1.0)
        self._proc_gesture_dir = random.choice((-1.0, 1.0))

    def available_expressions(self) -> list[str]:
        exprs = self._meta.get("expressions") or []
        if exprs:
            return list(exprs)
        if self._needs_proc_expressions:
            return list(_PROCEDURAL_EXPRESSION_NAMES)
        return []

    def _apply_procedural_pre_update(self, now: float, dt: float) -> None:
        if self._model is None:
            return
        t = now - self._proc_start_ts

        # Smooth idle sway & gestures saved BEFORE Update(dt) so Drag(), Breath(),
        # and Physics() run once per frame with zero 60 Hz double-physics jitter.
        if self._needs_proc_motions:
            angle_x = 2.4 * math.sin(t * 0.45)
            angle_y = 1.8 * math.sin(t * 0.95 + 0.4)
            angle_z = 4.5 * math.sin(t * 0.65 + 0.6) + 2.0 * math.sin(t * 0.28)
            body_x = 1.8 * math.sin(t * 0.50)
            body_y = 1.2 * math.sin(t * 0.95)
            body_z = 2.6 * math.sin(t * 0.75) + 1.1 * math.sin(t * 0.33)
            tail = 0.25 * math.sin(t * 1.40)

            if self._proc_gesture is not None:
                p = (now - self._proc_gesture_start) / max(0.05, self._proc_gesture_dur)
                if p >= 1.0:
                    self._proc_gesture = None
                else:
                    env = math.sin(math.pi * p)
                    g = self._proc_gesture
                    if g == "head":
                        angle_z += 9.0 * env * math.sin(p * math.pi * 2.0)
                        angle_y += 6.0 * env * math.sin(p * math.pi * 2.0)
                        body_z += 3.5 * env
                    elif g == "body":
                        angle_y -= 8.0 * env
                        body_y += 3.0 * env
                        body_z += 3.0 * env * math.sin(p * math.pi * 2.0)
                    elif g == "greet":
                        angle_y -= 11.0 * env
                        body_y -= 3.5 * env
                        angle_z += 6.0 * env
                    elif g == "action":
                        angle_z += 10.0 * env * math.sin(p * math.pi * 2.0)
                        body_z += 4.5 * env * math.sin(p * math.pi * 2.0)
                        angle_y += 5.0 * env * math.sin(p * math.pi)
                    elif g == "idle":
                        angle_z += 7.0 * env * self._proc_gesture_dir
                        body_z += 2.5 * env * self._proc_gesture_dir

            pose_alpha = min(1.0, dt * 7.5)
            for pid, target in (
                ("ParamAngleX", angle_x),
                ("ParamAngleY", angle_y),
                ("ParamAngleZ", angle_z),
                ("ParamBodyAngleX", body_x),
                ("ParamBodyAngleY", body_y),
                ("ParamBodyAngleZ", body_z),
                ("ParamSIPO", tail),
            ):
                if pid in self._param_ids:
                    cur = self._proc_pose_cur.get(pid, 0.0)
                    cur += (target - cur) * pose_alpha
                    self._proc_pose_cur[pid] = cur
                    self._model.SetSaveParamById(pid, cur, 1.0)

        # Procedural expressions (always write saved value so reset decays cleanly to 0.0)
        expr_eye_l = 1.0
        expr_eye_r = 1.0
        if self._needs_proc_expressions:
            if self._proc_expr_name and self._proc_expr_until > 0.0 and now >= self._proc_expr_until:
                self._proc_expr_name = None
                self._proc_expr_until = 0.0
                self._expr_index = -1
            preset = _PROCEDURAL_EXPRESSIONS.get(self._proc_expr_name) if self._proc_expr_name else None
            alpha = min(1.0, dt * 8.0)
            for pid in _PROCEDURAL_EXPR_PARAM_IDS:
                default_val = 1.0 if pid in ("ParamEyeLOpen", "ParamEyeROpen") else 0.0
                target = preset.get(pid, default_val) if preset else default_val
                cur = self._proc_expr_cur.get(pid, default_val)
                cur += (target - cur) * alpha
                self._proc_expr_cur[pid] = cur
                if pid not in ("ParamEyeLOpen", "ParamEyeROpen") and pid in self._param_ids:
                    self._model.SetSaveParamById(pid, cur, 1.0)
            expr_eye_l = self._proc_expr_cur.get("ParamEyeLOpen", 1.0)
            expr_eye_r = self._proc_expr_cur.get("ParamEyeROpen", 1.0)

        # Procedural blinking (combined with procedural expression eye-open values)
        if self._needs_proc_blink or self._needs_proc_expressions:
            blink_open = 1.0
            if self._needs_proc_blink:
                if now >= self._next_blink_ts:
                    self._blink_start_ts = now
                    if not self._blink_was_double and random.random() < 0.22:
                        self._next_blink_ts = now + 0.24
                        self._blink_was_double = True
                    else:
                        self._next_blink_ts = now + random.uniform(2.4, 5.2)
                        self._blink_was_double = False
                if self._blink_start_ts > 0.0:
                    el = now - self._blink_start_ts
                    if el < 0.06:
                        blink_open = 0.5 * (1.0 + math.cos(math.pi * (el / 0.06)))
                    elif el < 0.08:
                        blink_open = 0.0
                    elif el < 0.16:
                        blink_open = 0.5 * (1.0 - math.cos(math.pi * ((el - 0.08) / 0.08)))
                    else:
                        self._blink_start_ts = 0.0
                        blink_open = 1.0

            eye_l = min(expr_eye_l, blink_open)
            eye_r = min(expr_eye_r, blink_open)
            if "ParamEyeLOpen" in self._param_ids:
                self._model.SetSaveParamById("ParamEyeLOpen", eye_l, 1.0)
            if "ParamEyeROpen" in self._param_ids:
                self._model.SetSaveParamById("ParamEyeROpen", eye_r, 1.0)

    # ---------------- expressions & motions ----------------
    def trigger_semantic_motion(self, bucket: str, force: bool = True, priority_override: int | None = None) -> bool:
        """Play a motion matching a semantic intent ('idle', 'head', 'body', 'greet', 'action')
        across models with standard, lowercase, or empty-string motion group names."""
        if self._model is None or not _LIVE2D_AVAILABLE:
            return False
        if self._needs_proc_motions:
            self._start_procedural_gesture(bucket)
            return True
        lookup = self._meta.get("motion_lookup") or {}
        candidates = lookup.get(bucket) or []
        if not candidates:
            return self.trigger_motion("Idle" if bucket == "idle" else None, force=force)
        grp, idx = random.choice(candidates)
        if priority_override is not None:
            priority = priority_override
        else:
            priority = live2d.MotionPriority.FORCE if force else live2d.MotionPriority.NORMAL
        try:
            self._model.StartMotion(grp, idx, priority)
            return True
        except Exception as e:
            logging.debug(f"trigger_semantic_motion({bucket} -> {grp}:{idx}) failed: {e}")
            return False

    def trigger_motion(self, group: str | None = None, index: int | None = None, force: bool = True) -> bool:
        if self._model is None or not _LIVE2D_AVAILABLE:
            return False
        motions = self._meta.get("motions") or {}
        if not motions:
            return False
        if group is None or group not in motions:
            group = random.choice(list(motions.keys()))
        priority = live2d.MotionPriority.FORCE if force else live2d.MotionPriority.NORMAL
        try:
            if index is not None and 0 <= index < motions[group]:
                self._model.StartMotion(group, index, priority)
            else:
                self._model.StartRandomMotion(group, priority)
            return True
        except Exception as e:
            logging.debug(f"trigger_motion({group}) failed: {e}")
            return False

    def set_expression(self, name: str | None, fadeout_ms: float = -1.0) -> bool:
        if self._model is None:
            return False
        if self._needs_proc_expressions:
            if not name:
                self._proc_expr_name = None
                self._proc_expr_until = 0.0
                self._expr_index = -1
                return True
            if name not in _PROCEDURAL_EXPRESSIONS:
                return False
            self._proc_expr_name = name
            self._proc_expr_until = (time.monotonic() + fadeout_ms / 1000.0) if fadeout_ms > 0 else 0.0
            self._expr_index = _PROCEDURAL_EXPRESSION_NAMES.index(name)
            return True
        try:
            if not name:
                self._model.ResetExpressions()
                self._expr_index = -1
                return True
            exprs = self._meta.get("expressions") or []
            if name not in exprs:
                return False
            self._model.SetExpression(name, fadeout_ms)
            self._expr_index = exprs.index(name)
            return True
        except Exception as e:
            logging.debug(f"set_expression({name}) failed: {e}")
            return False

    def set_random_expression(self, fadeout_ms: float = -1.0) -> str | None:
        if self._model is None:
            return None
        if self._needs_proc_expressions:
            choices = [n for n in _PROCEDURAL_EXPRESSION_NAMES if n != self._proc_expr_name] or list(_PROCEDURAL_EXPRESSION_NAMES)
            choice = random.choice(choices)
            self.set_expression(choice, fadeout_ms=fadeout_ms)
            return choice
        try:
            return self._model.SetRandomExpression(fadeout_ms)
        except Exception:
            return None

    def cycle_expression(self) -> str | None:
        exprs = self.available_expressions()
        if not exprs or self._model is None:
            return None
        self._expr_index += 1
        if self._expr_index >= len(exprs):
            self._expr_index = -1
            self.reset_expression()
            return "default"
        name = exprs[self._expr_index]
        self.set_expression(name)
        return name

    def reset_expression(self) -> None:
        self._proc_expr_name = None
        self._proc_expr_until = 0.0
        if self._model is None:
            return
        try:
            self._model.ResetExpressions()
        except Exception:
            pass
        self._expr_index = -1

    # ---------------- OpenGL lifecycle ----------------
    def _on_context_destroyed(self) -> None:
        global _live2d_gl_ready
        if self._shut_down or not _LIVE2D_AVAILABLE:
            return
        try:
            self.makeCurrent()
            if self._backdrop_ready:
                self._backdrop.release_gl()
                self._backdrop_ready = False
            if self._model is not None:
                try:
                    self._model.DestroyRenderer()
                except Exception:
                    pass
                self._model = None
            if _live2d_gl_ready:
                live2d.glRelease()
                _live2d_gl_ready = False
            self.doneCurrent()
        except Exception as e:
            logging.debug(f"Live2D context teardown warning: {e}")
        self._gl_initialized = False
        self._connected_ctx = None

    def initializeGL(self) -> None:
        global _live2d_initialized, _live2d_gl_ready
        if not _LIVE2D_AVAILABLE or self._shut_down:
            return
        try:
            if not _live2d_initialized:
                live2d.enableLog(False)
                with _suppress_c_output(stdout=True, stderr=True):
                    live2d.init()
                _live2d_initialized = True
            # Qt6 may recreate the QOpenGLWidget context on layout/reparent/hide-show.
            # Release any stale shader/texture backend bound to a previous context first.
            if self._backdrop_ready:
                self._backdrop.release_gl()
                self._backdrop_ready = False
            if _live2d_gl_ready:
                if self._model is not None:
                    try:
                        self._model.DestroyRenderer()
                    except Exception:
                        pass
                    self._model = None
                live2d.glRelease()
                _live2d_gl_ready = False
            with _suppress_c_output(stdout=True, stderr=True):
                live2d.glInit()
            _live2d_gl_ready = True
            self._backdrop_ready = self._backdrop.init_gl()
            self._gl_initialized = True
            ctx = self.context()
            if ctx is not None and ctx is not self._connected_ctx:
                try:
                    ctx.aboutToBeDestroyed.connect(self._on_context_destroyed)
                except Exception:
                    pass
                self._connected_ctx = ctx
        except Exception as e:
            logging.error(f"Live2D OpenGL initialization failed: {e}")
            self.sig_model_error.emit(f"OpenGL init error: {e}")
            return

        target = self._pending_model_path or self._model_path
        self._pending_model_path = None
        if target and os.path.exists(target):
            self._load_model_on_current_ctx(target)

    def resizeGL(self, w: int, h: int) -> None:
        if self._model is None or w <= 0 or h <= 0:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        try:
            self._model.Resize(int(w * dpr), int(h * dpr))
        except Exception:
            pass

    def set_active(self, active: bool) -> None:
        self._active = bool(active)
        if self._shut_down:
            return
        if self._active:
            if not self._render_timer.isActive():
                self._render_timer.start(16)
        else:
            self._render_timer.stop()

    def _on_tick(self) -> None:
        if self._shut_down or not self._active:
            return
        self._update_gaze()
        self.update()

    def _update_gaze(self) -> None:
        w = max(1, self.width())
        h = max(1, self.height())
        now = time.monotonic()

        target_x, target_y = self._ambient_target
        if self.cursor_tracking and self.isVisible():
            gp = QCursor.pos()
            if gp != self._last_cursor_global:
                self._last_cursor_global = gp
                self._last_cursor_move_ts = now
            if now - self._last_cursor_move_ts < 5.0:
                lp = self.mapFromGlobal(gp)
                # Normalize relative to widget center, clamped gently so tracking works across the app window
                target_x = max(-1.0, min(1.0, (lp.x() - w * 0.5) / (w * 1.4)))
                target_y = max(-1.0, min(1.0, (h * 0.35 - lp.y()) / (h * 1.1)))

        # Smooth interpolation
        self._look_x += (target_x - self._look_x) * 0.08
        self._look_y += (target_y - self._look_y) * 0.08

        if self._model is not None:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            px = (0.5 + 0.5 * self._look_x) * w * dpr
            py = (0.5 - 0.5 * self._look_y) * h * dpr
            try:
                self._model.Drag(px, py)
            except Exception:
                pass

    def _current_lip_value(self) -> float:
        if not self.lip_sync_enabled or not self._lip_envelope:
            self._lip_value *= 0.65
            return self._lip_value if self._lip_value > 0.01 else 0.0
        elapsed = time.monotonic() - self._lip_start_ts
        idx = int(elapsed * self._lip_fps)
        if idx >= len(self._lip_envelope):
            self._lip_envelope = []
            self._lip_value *= 0.65
            return self._lip_value if self._lip_value > 0.01 else 0.0
        target = self._lip_envelope[idx]
        self._lip_value += (target - self._lip_value) * 0.6
        return self._lip_value

    def paintGL(self) -> None:
        if not _LIVE2D_AVAILABLE or not self._gl_initialized or self._shut_down:
            return
        try:
            live2d.clearBuffer(*_BG_RGB)
        except Exception:
            return

        # Smooth aura pulse and draw atmospheric backdrop behind the character
        self._aura_pulse += (self._aura_target - self._aura_pulse) * 0.08
        if self._backdrop_ready:
            dpr = max(1.0, float(self.devicePixelRatioF()))
            self._backdrop.draw(
                int(self.width() * dpr),
                int(self.height() * dpr),
                self._accent_rgb,
                self._aura_pulse,
                self._backdrop_enabled,
            )

        if self._model is None:
            return

        try:
            now = time.monotonic()
            dt = max(0.001, min(0.05, now - self._last_frame_ts))
            self._last_frame_ts = now

            # Keep an idle motion running smoothly when no active motion plays
            if not self._needs_proc_motions and self._model.IsMotionFinished():
                self._start_idle_motion()

            self._apply_procedural_pre_update(now, dt)
            self._model.Update(dt)

            # Apply audio-driven lip-sync AFTER Update() & procedural expressions so audio drives mouth opening.
            lip = self._current_lip_value()
            if lip > 0.005 or self._lip_envelope:
                for pid in self._meta.get("lip_sync_ids", []):
                    if not self._param_ids or pid in self._param_ids:
                        self._model.SetParamById(pid, lip, 1.0)

            for pidx, opacity in self._part_opacity_overrides.items():
                self._model.SetPartOpacity(pidx, opacity)

            self._model.Draw()
        except Exception as e:
            logging.debug(f"Live2D paintGL error: {e}")

    # ---------------- mouse interactions ----------------
    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if event.button() == Qt.MouseButton.LeftButton and self._model is not None:
            pos = event.position()
            area = self._hit_test_area(pos.x(), pos.y())
            self.sig_interacted.emit(area)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._panning and self._pan_start is not None:
            cur = event.position()
            dx = (cur.x() - self._pan_start.x()) / max(1.0, float(self.width())) * 2.0
            dy = -(cur.y() - self._pan_start.y()) / max(1.0, float(self.height())) * 2.0
            self._pan_start = cur
            self.set_offset(self._offset_x + dx, self._offset_y + dy)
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
            step = 0.08 if delta > 0 else -0.08
            self.set_zoom(self._scale + step)
            event.accept()
            return
        super().wheelEvent(event)

    def _hit_test_area(self, x: float, y: float) -> str:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._model is not None:
            for area_name in self._meta.get("hit_areas") or []:
                try:
                    if self._model.IsAreaHit(area_name, x * dpr, y * dpr):
                        return area_name
                except Exception:
                    pass
        # Fallback region check: upper ~38% counts as Head
        return "Head" if y < self.height() * 0.38 else "Body"

    # ---------------- cleanup ----------------
    def shutdown(self) -> None:
        global _live2d_initialized, _live2d_gl_ready
        if self._shut_down:
            return
        self._shut_down = True
        self._render_timer.stop()

        if self._connected_ctx is not None:
            try:
                self._connected_ctx.aboutToBeDestroyed.disconnect(self._on_context_destroyed)
            except Exception:
                pass
            self._connected_ctx = None

        if self._gl_initialized and _LIVE2D_AVAILABLE:
            try:
                self.makeCurrent()
                if self._backdrop_ready:
                    self._backdrop.release_gl()
                    self._backdrop_ready = False
                if self._model is not None:
                    try:
                        self._model.DestroyRenderer()
                    except Exception:
                        pass
                    self._model = None
                if _live2d_gl_ready:
                    live2d.glRelease()
                    _live2d_gl_ready = False
                if _live2d_initialized:
                    live2d.dispose()
                    _live2d_initialized = False
                self.doneCurrent()
            except Exception as e:
                logging.debug(f"Live2D shutdown warning: {e}")
        self._gl_initialized = False


# ------------------------------------------------------------
# Docked Center Hero Character Stage (Live2D .model3.json)
# ------------------------------------------------------------
class Live2DCharacterStage(QFrame):
    """Expandable hero companion stage hosting Live2DCanvas (.model3.json rigs),
    atmospheric backdrop, and interactive controls."""

    sig_backdrop_toggled = pyqtSignal(bool)

    def __init__(
        self,
        model_path: str | None = None,
        accent: str = "#9370db",
        accent2: str = "#00e5ff",
        theme: str = "amethyst",
        hidden_parts: list[str] | None = None,
        outfit_mode: str = "original",
        eye_tracking: bool = True,
        idle_activities: bool = True,
        lip_sync: bool = True,
        backdrop_enabled: bool = True,
        compact: bool = False,
        parent=None,
    ):
        super().__init__(parent)
        self.setObjectName("stagePanel")
        self._compact = bool(compact)
        self.setMinimumWidth(420)
        self.setMinimumHeight(520)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._accent = accent
        self._accent2 = accent2
        self._theme = (theme or "amethyst").strip().lower()
        self._hidden_parts = [str(p) for p in (hidden_parts or [])]
        self._outfit_mode = "gothic" if str(outfit_mode).strip().lower() == "gothic" else "original"
        self._mode = "idle"
        self.idle_activities_enabled = bool(idle_activities)
        self._temp_activity_until = 0.0
        self._backdrop_enabled = bool(backdrop_enabled)
        self._load_seq = 0

        self._build_ui(model_path, eye_tracking, lip_sync, backdrop_enabled)
        self._apply_border_color(accent)
        self._schedule_next_activity(initial=True)

    def _build_ui(self, model_path: str | None, eye_tracking: bool, lip_sync: bool, backdrop_enabled: bool) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 10)
        root.setSpacing(8)

        # Header bar
        header = QHBoxLayout()
        header.setContentsMargins(4, 0, 4, 0)
        header.setSpacing(8)
        self.status_dot = QLabel("●")
        self.status_dot.setStyleSheet(f"color: {self._accent}; font-size: 11px;")
        header.addWidget(self.status_dot)

        self.activity_label = QLabel("✦ Awakening…")
        self.activity_label.setObjectName("infoValue")
        header.addWidget(self.activity_label, 1)

        self.mood_badge = QLabel("Calm ♡")
        self.mood_badge.setObjectName("overviewValue")
        header.addWidget(self.mood_badge)

        self._header_sep = QLabel("·")
        self._header_sep.setObjectName("tiny")
        header.addWidget(self._header_sep)

        self.model_tag = QLabel("Live2D")
        self.model_tag.setObjectName("tiny")
        header.addWidget(self.model_tag)
        root.addLayout(header)

        # Dual-backend canvas stack: LunarSigilCanvas (built-in) & lazy Live2DCanvas (.model3.json)
        self.canvas_frame = QFrame()
        self.canvas_frame.setObjectName("inner")
        cf_lay = QVBoxLayout(self.canvas_frame)
        cf_lay.setContentsMargins(2, 2, 2, 2)

        self.canvas_stack = QStackedWidget()
        self.sigil_canvas = LunarSigilCanvas(parent=self.canvas_frame)
        self.sigil_canvas.set_cursor_tracking(eye_tracking)
        self.sigil_canvas.set_lip_sync_enabled(lip_sync)
        self.sigil_canvas.set_accent_rgb(*_hex_to_rgb_f(self._accent))
        self.sigil_canvas.set_theme(self._theme)
        self.sigil_canvas.set_backdrop_enabled(backdrop_enabled)
        self.sigil_canvas.sig_interacted.connect(self._on_canvas_interacted)
        self.sigil_canvas.sig_model_loaded.connect(self._on_model_loaded)
        self.sigil_canvas.sig_model_error.connect(self._on_model_error)
        self.canvas_stack.addWidget(self.sigil_canvas)

        self._gl_canvas_kwargs = {
            "eye_tracking": bool(eye_tracking),
            "lip_sync": bool(lip_sync),
            "backdrop_enabled": bool(backdrop_enabled),
        }
        self.gl_canvas: Live2DCanvas | None = None
        self.canvas = self.sigil_canvas
        cf_lay.addWidget(self.canvas_stack, 1)

        # Eagerly attach the QOpenGLWidget before the main window is shown so
        # Qt6 uses an OpenGLSurface from startup instead of recreating the
        # native window when switching from Lunar Sigil to a Live2D model.
        self._ensure_gl_canvas()

        self.fallback_label = QLabel("")
        self.fallback_label.setObjectName("muted")
        self.fallback_label.setWordWrap(True)
        self.fallback_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.fallback_label.hide()
        cf_lay.addWidget(self.fallback_label)
        root.addWidget(self.canvas_frame, 1)

        self.load_model(model_path or LUNAR_SIGIL_ID)

        # Control buttons
        controls = QHBoxLayout()
        controls.setSpacing(6)
        self.emote_btn = QPushButton("✨ Emote")
        self.emote_btn.setToolTip("Trigger a random emote and motion")
        self.emote_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.emote_btn.clicked.connect(self._on_emote)

        self.mood_btn = QPushButton("🎭 Mood")
        self.mood_btn.setToolTip("Cycle character expressions")
        self.mood_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.mood_btn.clicked.connect(self._on_cycle_mood)

        self.backdrop_btn = QPushButton("🌌 Backdrop")
        self.backdrop_btn.setToolTip("Toggle stage background artwork")
        self.backdrop_btn.setCheckable(True)
        self.backdrop_btn.setChecked(backdrop_enabled)
        self.backdrop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.backdrop_btn.toggled.connect(self._on_backdrop_btn_toggled)

        self.reset_btn = QPushButton("⟳ Reset")
        self.reset_btn.setToolTip("Reset framing and expression")
        self.reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.reset_btn.clicked.connect(self._on_reset_view)

        for btn in (self.emote_btn, self.mood_btn, self.backdrop_btn, self.reset_btn):
            btn.setStyleSheet("padding: 6px 8px; font-size: 11px;")
            controls.addWidget(btn, 1)
        root.addLayout(controls)

        # Subtle hint line
        self.hint_label = QLabel("Click to interact  •  Scroll zoom  •  Right-drag pan")
        self.hint_label.setObjectName("tiny")
        self.hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self.hint_label)

        self._activity_timer = QTimer(self)
        self._activity_timer.setSingleShot(True)
        self._activity_timer.timeout.connect(self._run_idle_activity)

    def _apply_border_color(self, hex_color: str) -> None:
        self.setStyleSheet(
            f"#stagePanel {{ background: #0e0e26; border: 2px solid {hex_color}; border-radius: 20px; }}"
        )

    def _ensure_gl_canvas(self) -> Live2DCanvas | None:
        if not _LIVE2D_AVAILABLE:
            return None
        if self.gl_canvas is None:
            glc = Live2DCanvas(parent=self.canvas_frame)
            glc.set_cursor_tracking(self._gl_canvas_kwargs["eye_tracking"])
            glc.set_lip_sync_enabled(self._gl_canvas_kwargs["lip_sync"])
            glc.set_accent_rgb(*_hex_to_rgb_f(self._accent))
            glc.set_theme(self._theme)
            glc.set_outfit_mode(self._outfit_mode, reload_if_loaded=False)
            glc.set_hidden_parts(self._hidden_parts)
            glc.set_backdrop_enabled(self._backdrop_enabled)
            glc.sig_interacted.connect(self._on_canvas_interacted)
            glc.sig_model_loaded.connect(self._on_model_loaded)
            glc.sig_model_error.connect(self._on_model_error)
            self.canvas_stack.addWidget(glc)
            self.gl_canvas = glc
        return self.gl_canvas

    def _all_canvases(self) -> list:
        out = [self.sigil_canvas]
        if self.gl_canvas is not None:
            out.append(self.gl_canvas)
        return out

    # ---------------- public API ----------------
    def set_theme(self, theme: str) -> None:
        self._theme = (theme or "amethyst").strip().lower()
        for c in self._all_canvases():
            c.set_theme(self._theme)

    def set_outfit_mode(self, mode: str, reload_if_loaded: bool = True) -> None:
        self._outfit_mode = "gothic" if str(mode).strip().lower() == "gothic" else "original"
        if self.gl_canvas is not None:
            self.gl_canvas.set_outfit_mode(self._outfit_mode, reload_if_loaded=reload_if_loaded)

    def set_hidden_parts(self, part_ids) -> None:
        self._hidden_parts = [str(p) for p in (part_ids or [])]
        if self.gl_canvas is not None:
            self.gl_canvas.set_hidden_parts(self._hidden_parts)

    def set_part_visible(self, part_id: str, visible: bool) -> None:
        pid = str(part_id)
        if visible:
            self._hidden_parts = [p for p in self._hidden_parts if p != pid]
        elif pid not in self._hidden_parts:
            self._hidden_parts.append(pid)
        if self.gl_canvas is not None:
            self.gl_canvas.set_part_visible(pid, visible)

    def set_accent(self, accent: str, accent2: str) -> None:
        self._accent = accent
        self._accent2 = accent2
        for c in self._all_canvases():
            c.set_accent_rgb(*_hex_to_rgb_f(accent))
        if self._mode == "idle":
            self.status_dot.setStyleSheet(f"color: {accent}; font-size: 11px;")
            self._apply_border_color(accent)

    def set_compact(self, compact: bool) -> None:
        """Compatibility helper; stage width now expands flexibly via QSplitter."""
        self._compact = bool(compact)
        if self._compact:
            self.emote_btn.setText("✨")
            self.mood_btn.setText("🎭")
            self.backdrop_btn.setText("🌌")
            self.reset_btn.setText("⟳")
            self.hint_label.hide()
            self.mood_badge.hide()
            self._header_sep.hide()
        else:
            self.emote_btn.setText("✨ Emote")
            self.mood_btn.setText("🎭 Mood")
            self.backdrop_btn.setText("🌌 Backdrop")
            self.reset_btn.setText("⟳ Reset")
            self.hint_label.show()
            self.mood_badge.show()
            self._header_sep.show()

    def set_mood_text(self, text: str) -> None:
        self.mood_badge.setText(text)

    def set_backdrop_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._backdrop_enabled = enabled
        if hasattr(self, "backdrop_btn") and self.backdrop_btn.isChecked() != enabled:
            self.backdrop_btn.blockSignals(True)
            self.backdrop_btn.setChecked(enabled)
            self.backdrop_btn.blockSignals(False)
        for c in self._all_canvases():
            c.set_backdrop_enabled(enabled)

    def load_model(self, model_path: str | None) -> None:
        self._load_seq += 1
        seq = self._load_seq
        if not model_path or is_lunar_sigil_path(model_path):
            if self.gl_canvas is not None:
                self.gl_canvas.set_active(False)
            self.fallback_label.hide()
            self.canvas_stack.show()
            self.sigil_canvas.set_active(True)
            self.canvas_stack.setCurrentWidget(self.sigil_canvas)
            self.canvas = self.sigil_canvas
            self.sigil_canvas.load_model(LUNAR_SIGIL_ID)
            return
        if not os.path.exists(model_path):
            self._on_model_error(f"Model file not found: {model_path}")
            return
        glc = self._ensure_gl_canvas()
        if glc is None:
            self._on_model_error("live2d-py is not installed for .model3.json rigs.")
            return
        name = Path(model_path).parent.name
        self.model_tag.setText(name)
        self.activity_label.setText(f"✦ Loading {name}…")
        self.sigil_canvas.set_active(False)
        self.fallback_label.hide()
        self.canvas_stack.show()
        glc.set_active(True)
        self.canvas_stack.setCurrentWidget(glc)
        self.canvas = glc
        if self.isVisible():
            QTimer.singleShot(
                20,
                lambda p=model_path, s=seq, c=glc: c.load_model(p) if self._load_seq == s else None,
            )
        else:
            glc.load_model(model_path)

    def set_eye_tracking(self, enabled: bool) -> None:
        self._gl_canvas_kwargs["eye_tracking"] = bool(enabled)
        for c in self._all_canvases():
            c.set_cursor_tracking(bool(enabled))

    def set_idle_activities_enabled(self, enabled: bool) -> None:
        self.idle_activities_enabled = bool(enabled)
        if enabled:
            self._schedule_next_activity(initial=False)
        else:
            self._activity_timer.stop()

    def set_lip_sync_enabled(self, enabled: bool) -> None:
        self._gl_canvas_kwargs["lip_sync"] = bool(enabled)
        for c in self._all_canvases():
            c.set_lip_sync_enabled(bool(enabled))

    def start_lip_sync(self, envelope: list[float], fps: int = 30) -> None:
        if self.canvas is not None:
            self.canvas.start_lip_sync(envelope, fps)

    def stop_lip_sync(self) -> None:
        if self.canvas is not None:
            self.canvas.stop_lip_sync()

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        color = _MODE_COLORS.get(mode, self._accent)
        self.status_dot.setStyleSheet(f"color: {color}; font-size: 11px;")
        self._apply_border_color(self._accent if mode == "idle" else color)

        if self.canvas is None:
            return

        if hasattr(self.canvas, "set_mode_visual"):
            self.canvas.set_mode_visual(mode)

        if mode == "idle":
            self._temp_activity_until = 0.0
            self.canvas.set_accent_rgb(*_hex_to_rgb_f(self._accent))
            self.canvas.set_aura_pulse(0.0)
            self.activity_label.setText("✦ Calm & watching…")
            self._schedule_next_activity(initial=False)
        elif mode == "listening":
            self.canvas.set_accent_rgb(*_hex_to_rgb_f(color))
            self.canvas.set_aura_pulse(0.85)
            self.activity_label.setText("✦ Listening closely…")
            self.canvas.set_ambient_target(0.0, 0.1)
            self._pick_expression_if_any(index=0, fadeout_ms=4000)
        elif mode == "speaking":
            self.canvas.set_accent_rgb(*_hex_to_rgb_f(color))
            self.canvas.set_aura_pulse(0.85)
            self.activity_label.setText("✦ Speaking ♪")
            self.canvas.set_ambient_target(0.0, 0.05)
            self._pick_expression_if_any(index=1, fadeout_ms=6000)
            self.canvas.trigger_semantic_motion("body", force=False)
        elif mode == "executing":
            self.canvas.set_accent_rgb(*_hex_to_rgb_f(color))
            self.canvas.set_aura_pulse(0.45)
            self.activity_label.setText("✦ Casting a spell…")
            self.canvas.set_ambient_target(0.15, 0.1)
            self._pick_expression_if_any(index=2, fadeout_ms=5000)
            self.canvas.trigger_semantic_motion("action", force=True)
        elif mode == "confirm":
            self.canvas.set_accent_rgb(*_hex_to_rgb_f(color))
            self.canvas.set_aura_pulse(0.6)
            self.activity_label.setText("✦ Awaiting confirmation ⚠")
            self.canvas.set_ambient_target(0.0, 0.0)
            self._pick_expression_if_any(index=3, fadeout_ms=5000)

    def on_user_greeted(self, name: str) -> None:
        self._temp_activity_until = time.monotonic() + 8.0
        self.activity_label.setText(f"✦ Welcome back, {name}! ♡")
        if self.canvas is not None:
            self.canvas.set_ambient_target(0.0, 0.08)
            self._pick_expression_if_any(index=0, fadeout_ms=6000)
            self.canvas.trigger_semantic_motion("greet", force=True)

    def shutdown(self) -> None:
        self._activity_timer.stop()
        for c in self._all_canvases():
            c.shutdown()

    # ---------------- internal slots ----------------
    def _on_backdrop_btn_toggled(self, checked: bool) -> None:
        self._backdrop_enabled = bool(checked)
        if self.canvas is not None:
            self.canvas.set_backdrop_enabled(self._backdrop_enabled)
        self.sig_backdrop_toggled.emit(self._backdrop_enabled)

    def _pick_expression_if_any(self, index: int, fadeout_ms: float = -1.0) -> None:
        if self.canvas is None:
            return
        avail = getattr(self.canvas, "available_expressions", None)
        exprs = avail() if callable(avail) else (self.canvas.metadata.get("expressions") or [])
        if not exprs:
            return
        self.canvas.set_expression(exprs[index % len(exprs)], fadeout_ms=fadeout_ms)

    def _on_model_loaded(self, model_path: str, _meta: dict) -> None:
        self.fallback_label.hide()
        self.canvas_stack.show()
        if is_lunar_sigil_path(model_path):
            self.model_tag.setText("Lunar Sigil")
            self.activity_label.setText("✦ Lunar Sigil awakened ♡")
        else:
            name = Path(model_path).parent.name
            self.model_tag.setText(name)
            self.activity_label.setText(f"✦ {name} is ready ♡")

    def _on_model_error(self, message: str) -> None:
        self.fallback_label.setText(f"Character model not loaded.\n{message}\n\nOpen Settings → Live2D Character to download or pick a model.")
        self.fallback_label.show()
        self.canvas_stack.hide()
        self.activity_label.setText("✦ No model loaded")

    def _on_canvas_interacted(self, area: str) -> None:
        self._temp_activity_until = time.monotonic() + 6.0
        if "head" in area.lower():
            self.activity_label.setText("✦ Hehe~ ♡")
            if self.canvas is not None:
                self.canvas.set_random_expression(fadeout_ms=4500)
                self.canvas.trigger_semantic_motion("head", force=True)
        else:
            self.activity_label.setText("✦ Yes? Need something?")
            if self.canvas is not None:
                self.canvas.trigger_semantic_motion("body", force=True)

    def _on_emote(self) -> None:
        if self.canvas is None:
            return
        self._temp_activity_until = time.monotonic() + 6.0
        self.activity_label.setText("✦ Feeling magical ✨")
        self.canvas.set_random_expression(fadeout_ms=5000)
        self.canvas.trigger_semantic_motion("action", force=True)

    def _on_cycle_mood(self) -> None:
        if self.canvas is None:
            return
        name = self.canvas.cycle_expression()
        if name:
            self._temp_activity_until = time.monotonic() + 5.0
            self.activity_label.setText(f"✦ Mood: {name}")
        else:
            # Models without separate .exp3.json files cycle pleasant character motions instead
            self._temp_activity_until = time.monotonic() + 5.0
            self.canvas.trigger_semantic_motion("body", force=True)
            self.activity_label.setText("✦ Mood shifted ♡")

    def _on_reset_view(self) -> None:
        if self.canvas is None:
            return
        self.canvas.reset_view()
        self.canvas.reset_expression()
        self.activity_label.setText("✦ View reset")

    def _schedule_next_activity(self, initial: bool = False) -> None:
        if not self.idle_activities_enabled:
            return
        delay_ms = random.randint(5000, 9000) if initial else random.randint(16000, 28000)
        self._activity_timer.start(delay_ms)

    def _run_idle_activity(self) -> None:
        if self._mode == "idle" and self.idle_activities_enabled and time.monotonic() >= self._temp_activity_until:
            hour = datetime.datetime.now().hour
            pool = _NIGHT_ACTIVITIES if (hour >= 23 or hour < 5) else _DAY_ACTIVITIES
            label, group, gaze = random.choice(pool)
            self.activity_label.setText(f"✦ {label}")
            if self.canvas is not None:
                self.canvas.set_ambient_target(*gaze)
                if group == "TapBody" and random.random() < 0.65:
                    self.canvas.trigger_semantic_motion("action", force=False)
                else:
                    self.canvas.trigger_semantic_motion("idle", force=False)
                if random.random() < 0.4:
                    self.canvas.set_random_expression(fadeout_ms=7000)
        self._schedule_next_activity(initial=False)
