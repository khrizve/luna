"""Unit tests for multimodal vision tools and Gemini inlineData wiring."""

from __future__ import annotations

import base64
import io
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.tools.vision_tools import (
    capture_screen_jpeg,
    capture_webcam_jpeg,
    encode_pil_image_jpeg,
    load_image_file_jpeg,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


def _make_png_bytes(size=(200, 100), color=(40, 120, 220)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


class TestVisionTools(unittest.TestCase):
    def _make_ctx(self, tmp: str, capture_cb=None) -> tuple[AppContext, list[tuple[str, str]]]:
        messages: list[tuple[str, str]] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        cfg.apply({"gemini_api_key": "test-key", "speak_chat_replies": False})
        callbacks = UICallbacks(
            append_message=lambda role, text: messages.append((role, text)),
            capture_screen=capture_cb if capture_cb is not None else (lambda: None),
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages

    def test_encode_pil_image_jpeg_resizes(self):
        big = Image.new("RGBA", (2000, 1000), (255, 0, 0, 255))
        b64, w, h = encode_pil_image_jpeg(big, max_dim=1000)
        self.assertEqual((w, h), (1000, 500))
        decoded = base64.b64decode(b64)
        with Image.open(io.BytesIO(decoded)) as out:
            self.assertEqual(out.format, "JPEG")
            self.assertEqual(out.size, (1000, 500))

    def test_capture_webcam_jpeg_with_shared_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            fake_vision = MagicMock()
            # Synthetic BGR frame (100x160)
            fake_vision.get_shared_frame.return_value = np.zeros((100, 160, 3), dtype=np.uint8)
            ctx.vision = fake_vision

            img, err = capture_webcam_jpeg(ctx)
            self.assertIsNone(err)
            self.assertIsNotNone(img)
            self.assertEqual(img["mime_type"], "image/jpeg")
            self.assertEqual((img["width"], img["height"]), (160, 100))
            self.assertEqual(img["label"], "Webcam")

    def test_capture_screen_jpeg_uses_callback(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = _make_png_bytes((320, 180))
            ctx, _ = self._make_ctx(tmp, capture_cb=lambda: png)
            img, err = capture_screen_jpeg(ctx)
            self.assertIsNone(err)
            self.assertIsNotNone(img)
            self.assertEqual((img["width"], img["height"]), (320, 180))
            self.assertEqual(img["label"], "Screenshot")

    def test_load_image_file_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sample.png")
            with open(path, "wb") as f:
                f.write(_make_png_bytes((240, 120)))

            img, err = load_image_file_jpeg(path)
            self.assertIsNone(err)
            self.assertEqual(img["label"], "sample.png")
            self.assertEqual((img["width"], img["height"]), (240, 120))

            missing, missing_err = load_image_file_jpeg(os.path.join(tmp, "nope.png"))
            self.assertIsNone(missing)
            self.assertIn("not found", missing_err.lower())

    def test_agent_tool_call_strips_inline_images_and_sends_inline_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            png = _make_png_bytes((160, 90))
            ctx, _ = self._make_ctx(tmp, capture_cb=lambda: png)
            responses = [
                _FakeResponse(
                    200,
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [
                                        {
                                            "functionCall": {
                                                "name": "capture_screen",
                                                "args": {"reason": "user asked what is on screen"},
                                            }
                                        }
                                    ],
                                }
                            }
                        ]
                    },
                ),
                _FakeResponse(
                    200,
                    {
                        "candidates": [
                            {
                                "content": {
                                    "role": "model",
                                    "parts": [{"text": "I see a blue test rectangle."}],
                                }
                            }
                        ]
                    },
                ),
            ]
            with patch("luna_core.brain.agent.requests.post", side_effect=responses) as mock_post:
                reply = ctx.agent.ask_gemini("Look at my screen")

            self.assertEqual(reply, "I see a blue test rectangle.")
            second_parts = mock_post.call_args_list[1].kwargs["json"]["contents"][-1]["parts"]
            fn_resp = second_parts[0]["functionResponse"]["response"]
            self.assertTrue(fn_resp["ok"])
            self.assertNotIn("_inline_images", fn_resp["result"])
            self.assertEqual(second_parts[1]["inlineData"]["mimeType"], "image/jpeg")
            self.assertTrue(len(second_parts[1]["inlineData"]["data"]) > 20)

    def test_agent_handle_input_with_attached_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)
            b64, w, h = encode_pil_image_jpeg(Image.new("RGB", (64, 64), (10, 200, 30)))
            attached = [{"mime_type": "image/jpeg", "data": b64, "width": w, "height": h, "label": "Test"}]

            fake_resp = _FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "It is a green square."}],
                            }
                        }
                    ]
                },
            )
            with patch("luna_core.brain.agent.requests.post", return_value=fake_resp) as mock_post:
                ctx.agent.handle_input("", images=attached)

            first_parts = mock_post.call_args_list[0].kwargs["json"]["contents"][0]["parts"]
            self.assertEqual(first_parts[0]["text"], "What do you see in this image?")
            self.assertEqual(first_parts[1]["inlineData"]["mimeType"], "image/jpeg")
            self.assertEqual(messages[-1], ("luna", "It is a green square."))


if __name__ == "__main__":
    unittest.main()
