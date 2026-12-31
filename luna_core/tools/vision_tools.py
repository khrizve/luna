"""Multimodal vision tools: webcam snapshot, screen capture, and local image files (Qt-free)."""

from __future__ import annotations

import base64
import io
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image, ImageGrab

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext

try:
    import cv2

    os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    _CV2_AVAILABLE = True
except ImportError:
    cv2 = None
    _CV2_AVAILABLE = False

_SCREENSHOT_COMMANDS = (
    ("grim", lambda path: ["grim", path]),
    ("scrot", lambda path: ["scrot", path]),
    ("gnome-screenshot", lambda path: ["gnome-screenshot", "-f", path]),
    ("spectacle", lambda path: ["spectacle", "-b", "-n", "-o", path]),
    ("import", lambda path: ["import", "-window", "root", path]),
)


def encode_pil_image_jpeg(
    img: Image.Image,
    max_dim: int = 1280,
    quality: int = 82,
) -> tuple[str, int, int]:
    """Convert a PIL image to RGB, resize if needed, and base64-encode as JPEG."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_dim and max_dim > 0:
        scale = max_dim / float(max(w, h))
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        w, h = rgb.size
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return b64, w, h


def encode_image_bytes_jpeg(
    raw_bytes: bytes,
    max_dim: int = 1280,
    quality: int = 82,
) -> tuple[str, int, int]:
    """Decode raw image bytes via Pillow and re-encode as resized JPEG base64."""
    with Image.open(io.BytesIO(raw_bytes)) as img:
        return encode_pil_image_jpeg(img, max_dim=max_dim, quality=quality)


def capture_webcam_jpeg(
    ctx: AppContext,
    max_dim: int = 1024,
) -> tuple[dict[str, Any] | None, str | None]:
    """Grab a webcam frame from the shared vision stream (or one-shot fallback)."""
    frame = None
    if ctx.vision is not None:
        try:
            frame = ctx.vision.get_shared_frame()
        except Exception as e:
            logging.debug(f"Shared webcam frame unavailable: {e}")

    if frame is None and _CV2_AVAILABLE and cv2 is not None:
        cap = None
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, snap = cap.read()
                if ret:
                    frame = snap
        except Exception as e:
            logging.error(f"One-shot webcam capture failed: {e}")
        finally:
            if cap is not None:
                cap.release()

    if frame is None:
        return None, "Webcam is unavailable or no frame could be captured."

    try:
        rgb_arr = frame[:, :, ::-1]
        img = Image.fromarray(rgb_arr)
        b64, w, h = encode_pil_image_jpeg(img, max_dim=max_dim)
        return (
            {
                "mime_type": "image/jpeg",
                "data": b64,
                "width": w,
                "height": h,
                "label": "Webcam",
            },
            None,
        )
    except Exception as e:
        logging.error(f"Failed encoding webcam frame: {e}")
        return None, f"Failed encoding webcam snapshot: {e}"


def capture_screen_jpeg(
    ctx: AppContext,
    max_dim: int = 1280,
) -> tuple[dict[str, Any] | None, str | None]:
    """Capture the primary desktop screen via UI callback, Pillow ImageGrab, or CLI fallback."""
    # 1. Preferred: Qt UI callback (works cleanly with desktop compositor)
    try:
        raw = ctx.callbacks.capture_screen()
        if raw:
            b64, w, h = encode_image_bytes_jpeg(raw, max_dim=max_dim)
            return (
                {
                    "mime_type": "image/jpeg",
                    "data": b64,
                    "width": w,
                    "height": h,
                    "label": "Screenshot",
                },
                None,
            )
    except Exception as e:
        logging.debug(f"UI capture_screen callback failed: {e}")

    # 2. Pillow ImageGrab fallback
    try:
        grabbed = ImageGrab.grab()
        if grabbed is not None:
            b64, w, h = encode_pil_image_jpeg(grabbed, max_dim=max_dim)
            return (
                {
                    "mime_type": "image/jpeg",
                    "data": b64,
                    "width": w,
                    "height": h,
                    "label": "Screenshot",
                },
                None,
            )
    except Exception as e:
        logging.debug(f"ImageGrab failed: {e}")

    # 3. Linux CLI screenshot tools fallback
    for tool_name, cmd_builder in _SCREENSHOT_COMMANDS:
        if not shutil.which(tool_name):
            continue
        fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            res = subprocess.run(
                cmd_builder(tmp_path),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=8,
            )
            if res.returncode == 0 and os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 0:
                with Image.open(tmp_path) as img:
                    b64, w, h = encode_pil_image_jpeg(img, max_dim=max_dim)
                return (
                    {
                        "mime_type": "image/jpeg",
                        "data": b64,
                        "width": w,
                        "height": h,
                        "label": "Screenshot",
                    },
                    None,
                )
        except Exception as e:
            logging.debug(f"Screenshot tool '{tool_name}' failed: {e}")
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    return (
        None,
        "Could not capture the screen. Try attaching a screenshot image file or installing grim/scrot.",
    )


def load_image_file_jpeg(
    path: str,
    max_dim: int = 1280,
) -> tuple[dict[str, Any] | None, str | None]:
    """Load a local image file from disk and encode as resized JPEG base64."""
    expanded = os.path.expanduser(str(path or "").strip())
    if not expanded or not os.path.isfile(expanded):
        return None, f"Image file not found: {path}"
    try:
        with Image.open(expanded) as img:
            b64, w, h = encode_pil_image_jpeg(img, max_dim=max_dim)
        return (
            {
                "mime_type": "image/jpeg",
                "data": b64,
                "width": w,
                "height": h,
                "label": Path(expanded).name,
            },
            None,
        )
    except Exception as e:
        logging.error(f"Failed reading image '{expanded}': {e}")
        return None, f"Could not open image file: {e}"


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="capture_webcam",
        description=(
            "Capture a live snapshot from the webcam so you can see the user, "
            "objects they are holding, or text shown to the camera."
        ),
        parameters={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for taking the webcam snapshot.",
                },
            },
        },
    )
    def capture_webcam(reason: str = "") -> dict[str, Any]:
        _ = reason
        img, err = capture_webcam_jpeg(ctx)
        if err or img is None:
            return {"captured": False, "error": err or "Webcam capture failed."}
        return {
            "captured": True,
            "source": "webcam",
            "width": img["width"],
            "height": img["height"],
            "_inline_images": [{"mime_type": img["mime_type"], "data": img["data"]}],
        }

    @registry.tool(
        name="capture_screen",
        description=(
            "Capture a screenshot of the user's desktop screen so you can explain errors, "
            "summarize content, or inspect what they are currently looking at."
        ),
        parameters={
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for taking the screenshot.",
                },
            },
        },
    )
    def capture_screen(reason: str = "") -> dict[str, Any]:
        _ = reason
        img, err = capture_screen_jpeg(ctx)
        if err or img is None:
            return {"captured": False, "error": err or "Screen capture failed."}
        return {
            "captured": True,
            "source": "screen",
            "width": img["width"],
            "height": img["height"],
            "_inline_images": [{"mime_type": img["mime_type"], "data": img["data"]}],
        }

    @registry.tool(
        name="inspect_image_file",
        description="Load and visually inspect a local image file on disk.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Absolute or ~-relative path to the image file.",
                },
            },
            "required": ["path"],
        },
    )
    def inspect_image_file(path: str) -> dict[str, Any]:
        img, err = load_image_file_jpeg(path)
        if err or img is None:
            return {"captured": False, "error": err or "Image load failed."}
        return {
            "captured": True,
            "source": path,
            "width": img["width"],
            "height": img["height"],
            "_inline_images": [{"mime_type": img["mime_type"], "data": img["data"]}],
        }
