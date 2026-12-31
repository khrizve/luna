"""Unit tests for PC control tools, local file tools, and confirmation-gated run_shell."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools
from luna_core.tools.files import read_local_text_file, search_local_files, write_local_note
from luna_core.tools.pc_control import (
    collect_system_stats,
    read_clipboard_text,
    run_volume_action,
    write_clipboard_text,
)


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class TestPCAndFiles(unittest.TestCase):
    def _make_ctx(self, tmp: str) -> tuple[AppContext, list[tuple[str, str]], dict]:
        messages: list[tuple[str, str]] = []
        clip = {"text": "hello clip"}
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
            get_clipboard=lambda: clip["text"],
            set_clipboard=lambda t: (clip.__setitem__("text", t) or True),
        )
        ctx = AppContext(cfg, DataStores(cfg), callbacks)
        reg = ToolRegistry()
        register_builtin_tools(reg, ctx)
        ctx.registry = reg
        ctx.agent = LunaAgent(ctx, reg)
        return ctx, messages, clip

    def test_volume_wpctl_actions(self):
        with patch(
            "luna_core.tools.pc_control.shutil.which",
            side_effect=lambda cmd: "/usr/bin/wpctl" if cmd == "wpctl" else None,
        ):
            with patch(
                "luna_core.tools.pc_control._run_cmd",
                return_value=(0, "Volume: 0.65 [MUTED]", ""),
            ) as mock_run:
                res_get = run_volume_action("get")
                self.assertTrue(res_get["ok"])
                self.assertEqual(res_get["volume_percent"], 65)
                self.assertTrue(res_get["muted"])

                self.assertTrue(run_volume_action("set", level=150)["ok"])
                self.assertEqual(
                    mock_run.call_args.args[0],
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "100%"],
                )
                self.assertTrue(run_volume_action("up", step=15)["ok"])
                self.assertEqual(
                    mock_run.call_args.args[0],
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "15%+"],
                )
                self.assertTrue(run_volume_action("down", step=5)["ok"])
                self.assertEqual(
                    mock_run.call_args.args[0],
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "5%-"],
                )
                self.assertTrue(run_volume_action("mute")["ok"])
                self.assertEqual(
                    mock_run.call_args.args[0],
                    ["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"],
                )

    def test_system_stats(self):
        stats = collect_system_stats()
        self.assertIn("os", stats)
        self.assertGreaterEqual(stats["cpu_cores"], 1)
        self.assertIn("disk_total_gb", stats)
        self.assertIn("ram_total_gb", stats)

    def test_clipboard_via_callbacks(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, clip = self._make_ctx(tmp)
            self.assertEqual(read_clipboard_text(ctx), {"ok": True, "text": "hello clip", "truncated": False})
            res_w = write_clipboard_text(ctx, "copied value")
            self.assertTrue(res_w["ok"])
            self.assertEqual(clip["text"], "copied value")

    def test_file_search_read_and_write_note(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, ".git"))
            os.makedirs(os.path.join(tmp, "node_modules"))
            os.makedirs(os.path.join(tmp, "sub"))
            good = os.path.join(tmp, "sub", "notes_alpha.md")
            with open(good, "w", encoding="utf-8") as f:
                f.write("Hello Luna note")
            with open(os.path.join(tmp, ".git", "notes_hidden.md"), "w", encoding="utf-8") as f:
                f.write("skip me")
            with open(os.path.join(tmp, "node_modules", "notes_nm.md"), "w", encoding="utf-8") as f:
                f.write("skip me")
            binary_path = os.path.join(tmp, "blob.bin")
            with open(binary_path, "wb") as f:
                f.write(b"\x00\x01\x02binary")

            found = search_local_files("notes_", directory=tmp)
            self.assertEqual(found["count"], 1)
            self.assertEqual(found["matches"][0]["path"], good)

            read_ok = read_local_text_file(good)
            self.assertTrue(read_ok["ok"])
            self.assertEqual(read_ok["content"], "Hello Luna note")

            read_bin = read_local_text_file(binary_path)
            self.assertFalse(read_bin["ok"])
            self.assertIn("binary", read_bin["error"].lower())

            note_res = write_local_note(tmp, "../../escape/my_idea", "First line")
            self.assertTrue(note_res["saved"])
            saved_path = Path(note_res["path"])
            self.assertEqual(saved_path.parent, (Path(tmp) / "notes").resolve())
            self.assertEqual(saved_path.name, "my_idea.md")

            write_local_note(tmp, "my_idea.md", "Second line", append=True)
            self.assertEqual(saved_path.read_text(encoding="utf-8"), "First line\nSecond line")

    def test_create_local_file_and_folder_safety_and_autonumber(self):
        from luna_core.tools.files import create_local_file, create_local_folder

        with tempfile.TemporaryDirectory() as fake_home:
            home = Path(fake_home).resolve()
            r1 = create_local_file(directory="downloads folder", base_home=home)
            self.assertTrue(r1["created"])
            self.assertEqual(Path(r1["path"]), home / "Downloads" / "new_file.txt")
            self.assertFalse(r1["auto_renamed"])

            r2 = create_local_file(directory="Downloads", base_home=home)
            self.assertTrue(r2["created"])
            self.assertEqual(Path(r2["path"]), home / "Downloads" / "new_file_2.txt")
            self.assertTrue(r2["auto_renamed"])

            f1 = create_local_folder(name="Projects", directory="downloads folder", base_home=home)
            self.assertTrue(f1["created"])
            self.assertEqual(Path(f1["path"]), home / "Downloads" / "Projects")

            f_dup = create_local_folder(name="Projects", directory="Downloads", base_home=home)
            self.assertFalse(f_dup["created"])
            self.assertTrue(f_dup["already_exists"])

            g1 = create_local_folder(name="", directory="Downloads", base_home=home)
            g2 = create_local_folder(name="", directory="Downloads", base_home=home)
            self.assertEqual(Path(g1["path"]).name, "New Folder")
            self.assertEqual(Path(g2["path"]).name, "New Folder 2")

            # Security: reject directory outside base_home
            bad = create_local_file(filename="pwn.txt", directory="/etc", base_home=home)
            self.assertFalse(bad["created"])
            self.assertIn("home directory", bad["error"].lower())

            bad_dir = create_local_folder(name="oops", directory="../outside", base_home=home)
            self.assertFalse(bad_dir["created"])
            self.assertIn("home directory", bad_dir["error"].lower())

    def test_run_shell_requires_confirmation_cancel_and_confirm(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages, _ = self._make_ctx(tmp)
            shell_call = _FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "run_shell",
                                            "args": {"command": "echo luna_shell_ok"},
                                        }
                                    }
                                ],
                            }
                        }
                    ]
                },
            )
            ask_confirm = _FakeResponse(
                200,
                {
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [{"text": "Should I run echo luna_shell_ok?"}],
                            }
                        }
                    ]
                },
            )

            # 1. Request and cancel
            with patch("luna_core.brain.agent.requests.post", side_effect=[shell_call, ask_confirm]):
                ctx.agent.ask_gemini("run echo luna_shell_ok")
            self.assertEqual(ctx.agent.pending_confirmation["name"], "run_shell")
            ctx.agent.handle_input("cancel")
            self.assertIsNone(ctx.agent.pending_confirmation)
            self.assertTrue(any("action cancelled" in m[1].lower() for m in messages))

            # 2. Request and confirm -> executes shell command
            with patch("luna_core.brain.agent.requests.post", side_effect=[shell_call, ask_confirm]):
                ctx.agent.ask_gemini("run echo luna_shell_ok")
            ctx.agent.handle_input("yes")
            self.assertIsNone(ctx.agent.pending_confirmation)
            self.assertTrue(any("luna_shell_ok" in m[1] for m in messages))


if __name__ == "__main__":
    unittest.main()
