"""Unit tests for ToolRegistry and LunaAgent."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from luna_core.brain.agent import LunaAgent
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools import register_builtin_tools


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class TestToolRegistry(unittest.TestCase):
    def test_decorator_schema_and_execute(self):
        reg = ToolRegistry()

        @reg.tool(
            name="add_numbers",
            description="Add two integers.",
            parameters={
                "type": "object",
                "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                "required": ["a", "b"],
            },
        )
        def add_numbers(a: int, b: int) -> int:
            return a + b

        decls = reg.to_gemini_declarations()
        self.assertEqual(len(decls), 1)
        self.assertEqual(decls[0]["functionDeclarations"][0]["name"], "add_numbers")
        self.assertEqual(reg.execute("add_numbers", {"a": 2, "b": 3}), {"ok": True, "result": 5})
        self.assertFalse(reg.execute("missing", {})["ok"])
        self.assertFalse(reg.execute("add_numbers", {"wrong": 1})["ok"])


class TestLunaAgent(unittest.TestCase):
    def _make_ctx(self, tmp: str, api_key: str = "test-key") -> tuple[AppContext, list[tuple[str, str]]]:
        messages: list[tuple[str, str]] = []
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            load_bootstrap=False,
        )
        if api_key:
            cfg.apply({"gemini_api_key": api_key, "user_name": "Rizve"})
        stores = DataStores(cfg)
        callbacks = UICallbacks(append_message=lambda role, text: messages.append((role, text)))
        ctx = AppContext(cfg, stores, callbacks)
        registry = ToolRegistry()
        register_builtin_tools(registry, ctx)
        ctx.registry = registry
        ctx.agent = LunaAgent(ctx, registry)
        return ctx, messages

    def test_fast_path_commands(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)
            self.assertTrue(ctx.agent.handle_input("what time is it"))
            self.assertTrue(any("current time" in m[1].lower() for m in messages))

            self.assertFalse(ctx.agent.handle_input("stop listening"))
            self.assertFalse(ctx.agent.handle_input("goodbye"))

    def test_confirmation_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)
            ctx.agent.handle_input("shutdown")
            self.assertEqual(ctx.agent.pending_system_action, "shutdown")
            ctx.agent.handle_input("cancel")
            self.assertIsNone(ctx.agent.pending_system_action)
            self.assertTrue(any("cancelled" in m[1].lower() for m in messages))

            ctx.agent.handle_input("restart")
            with patch.object(ctx.agent, "execute_system_action") as mock_exec:
                ctx.agent.handle_input("yes")
                mock_exec.assert_called_once_with("restart")
            self.assertIsNone(ctx.agent.pending_system_action)

            # Word-boundary checks: "yesterday" must not confirm; "know" must not cancel
            ctx.agent.handle_input("sleep")
            self.assertFalse(ctx.agent.handle_confirmation("yesterday I slept"))
            self.assertEqual(ctx.agent.pending_system_action, "sleep")
            self.assertFalse(ctx.agent.handle_confirmation("I know that"))
            self.assertEqual(ctx.agent.pending_system_action, "sleep")
            self.assertTrue(ctx.agent.handle_confirmation("nope cancel"))
            self.assertIsNone(ctx.agent.pending_system_action)

    def test_voice_confirmation_auto_listens(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _, = self._make_ctx(tmp)
            mock_voice = MagicMock()
            ctx.voice = mock_voice

            # 1. Confirm with "yeah"
            mock_voice.listen_confirmation.return_value = "yeah"
            with patch.object(ctx.agent, "execute_system_action") as mock_exec:
                ctx.agent.handle_input("laptop sleep", from_voice=True)
                mock_voice.listen_confirmation.assert_called()
                mock_exec.assert_called_once_with("sleep")
            self.assertIsNone(ctx.agent.pending_confirmation)

            # 2. Cancel on "no"
            mock_voice.listen_confirmation.reset_mock()
            mock_voice.listen_confirmation.return_value = "no"
            with patch.object(ctx.agent, "execute_system_action") as mock_exec:
                ctx.agent.handle_input("restart", from_voice=True)
                mock_exec.assert_not_called()
            self.assertIsNone(ctx.agent.pending_confirmation)

            # 3. Silence auto-cancels after 2 attempts
            mock_voice.listen_confirmation.reset_mock()
            mock_voice.listen_confirmation.return_value = ""
            with patch.object(ctx.agent, "execute_system_action") as mock_exec:
                ctx.agent.handle_input("shutdown", from_voice=True)
                self.assertEqual(mock_voice.listen_confirmation.call_count, 2)
                mock_exec.assert_not_called()
            self.assertIsNone(ctx.agent.pending_confirmation)

    def test_open_youtube_opens_website_directly_even_online(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp, api_key="test-key")
            with patch("luna_core.tools.media.webbrowser.open") as mock_web:
                with patch("luna_core.tools.apps.launch_app_by_query") as mock_app:
                    ctx.agent.handle_input("open YouTube")
            mock_web.assert_called_once_with("https://www.youtube.com")
            mock_app.assert_not_called()

    def test_build_contents_merges_and_dedups(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            ctx.stores.chat.append("luna", "Welcome!")  # leading model msg should be dropped
            ctx.stores.chat.append("user", "Hello")
            ctx.stores.chat.append("user", "Still there?")
            ctx.stores.chat.append("luna", "Yes I am.")
            ctx.stores.chat.append("user", "add milk to tasks")

            contents = ctx.agent._build_contents("add milk to tasks")
            self.assertEqual([c["role"] for c in contents], ["user", "model", "user"])
            self.assertIn("Still there?", contents[0]["parts"][0]["text"])
            self.assertEqual(contents[-1]["parts"][0]["text"], "add milk to tasks")

    def test_gemini_function_calling_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            ctx.stores.chat.append("user", "add buy coffee to my tasks")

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
                                                "name": "add_task",
                                                "args": {"text": "buy coffee"},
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
                                    "parts": [{"text": "Added buy coffee to your tasks."}],
                                }
                            }
                        ]
                    },
                ),
            ]
            with patch("luna_core.brain.agent.requests.post", side_effect=responses) as mock_post:
                reply = ctx.agent.ask_gemini("add buy coffee to my tasks")

            self.assertEqual(reply, "Added buy coffee to your tasks.")
            self.assertEqual(mock_post.call_count, 2)
            self.assertEqual(ctx.stores.tasks.pending_count(), 1)
            self.assertEqual(ctx.stores.tasks.all()[0]["text"], "buy coffee")

            # Verify second request included functionResponse
            second_payload = mock_post.call_args_list[1].kwargs["json"]
            last_parts = second_payload["contents"][-1]["parts"]
            self.assertEqual(last_parts[0]["functionResponse"]["name"], "add_task")
            self.assertTrue(last_parts[0]["functionResponse"]["response"]["ok"])

    def test_confirm_gated_tool_does_not_execute_immediately(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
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
                                                "name": "power_action",
                                                "args": {"action": "shutdown"},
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
                                    "parts": [
                                        {"text": "Are you sure you want to shut down?"}
                                    ],
                                }
                            }
                        ]
                    },
                ),
            ]
            with patch("luna_core.brain.agent.requests.post", side_effect=responses) as mock_post:
                with patch.object(ctx.agent, "execute_system_action") as mock_exec:
                    reply = ctx.agent.ask_gemini("please shut down my computer")
                    mock_exec.assert_not_called()

            self.assertEqual(ctx.agent.pending_system_action, "shutdown")
            self.assertIn("shut down", reply.lower())
            second_payload = mock_post.call_args_list[1].kwargs["json"]
            resp_obj = second_payload["contents"][-1]["parts"][0]["functionResponse"]["response"]
            self.assertTrue(resp_obj["needs_confirmation"])

    def test_multi_tool_single_turn_and_casing_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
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
                                                "name": "add_task",
                                                "args": {"text": "Buy Milk"},
                                            }
                                        },
                                        {
                                            "functionCall": {
                                                "name": "add_reminder",
                                                "args": {"text": "Check Build", "due_in_minutes": 10},
                                            }
                                        },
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
                                    "parts": [{"text": "Added Buy Milk and set a reminder."}],
                                }
                            }
                        ]
                    },
                ),
            ]
            with patch("luna_core.brain.agent.requests.post", side_effect=responses) as mock_post:
                reply = ctx.agent.ask_gemini("Add Buy Milk and remind me in 10 minutes to Check Build")

            self.assertEqual(reply, "Added Buy Milk and set a reminder.")
            self.assertEqual(ctx.stores.tasks.all()[0]["text"], "Buy Milk")
            self.assertEqual(ctx.stores.reminders.all()[0]["text"], "Check Build")
            first_user_text = mock_post.call_args_list[0].kwargs["json"]["contents"][0]["parts"][0]["text"]
            self.assertIn("Buy Milk", first_user_text)
            second_parts = mock_post.call_args_list[1].kwargs["json"]["contents"][-1]["parts"]
            self.assertEqual(len(second_parts), 2)

    def test_display_vs_spoken_separation_and_toggle(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp)
            mock_tts = MagicMock()
            mock_tts.start_stream.return_value.has_spoken = False
            ctx.tts = mock_tts
            rich_reply = "Here is a helper.\n```python\ndef hi():\n    return 'yo'\n```"

            with patch.object(ctx.agent, "ask_gemini", return_value=rich_reply):
                ctx.agent.handle_input("Write hi function", from_voice=False)

            self.assertEqual(messages[-1], ("luna", rich_reply))
            mock_tts.speak.assert_called_once()
            spoken_arg = mock_tts.speak.call_args.args[0]
            self.assertIn("Here is a helper.", spoken_arg)
            self.assertIn("I've put the code in the chat.", spoken_arg)
            self.assertNotIn("return 'yo'", spoken_arg)
            self.assertFalse(mock_tts.speak.call_args.kwargs.get("log_to_chat", True))

            # Turning speak_chat_replies off skips TTS for typed chat, keeps voice speaking
            mock_tts.reset_mock()
            ctx.config.apply({"speak_chat_replies": False})
            with patch.object(ctx.agent, "ask_gemini", return_value="Short text reply."):
                ctx.agent.handle_input("Hello again", from_voice=False)
            mock_tts.speak.assert_not_called()

            with patch.object(ctx.agent, "ask_gemini", return_value="Spoken voice reply."):
                ctx.agent.handle_input("Hello by voice", from_voice=True)
            mock_tts.speak.assert_called_once_with("Spoken voice reply.", log_to_chat=False)

    def test_smart_routing_online_and_offline_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, messages = self._make_ctx(tmp, api_key="test-key")
            # Online: non-local time query and "open calculator" go to Gemini
            with patch.object(ctx.agent, "ask_gemini", return_value="It's 9 PM in Tokyo.") as mock_ask:
                ctx.agent.handle_input("What time is it in Tokyo?")
                mock_ask.assert_called_once_with(
                    "What time is it in Tokyo?", from_voice=False, images=None, on_token=None
                )

            ctx.config.apply({"local_nlu_enabled": False})
            with patch.object(ctx.agent, "ask_gemini", return_value="Opened calculator.") as mock_ask:
                ctx.agent.handle_input("Open calculator")
                mock_ask.assert_called_once_with(
                    "Open calculator", from_voice=False, images=None, on_token=None
                )
            ctx.config.apply({"local_nlu_enabled": True})

            # Online: exact local clock query stays fast-path
            with patch.object(ctx.agent, "ask_gemini") as mock_ask:
                ctx.agent.handle_input("what time is it")
                mock_ask.assert_not_called()
            self.assertTrue(any("current time" in m[1].lower() for m in messages))

            # Offline (no API key): "open youtube" falls back to local web browsing handler
            with tempfile.TemporaryDirectory() as tmp_off:
                ctx_off, _ = self._make_ctx(tmp_off, api_key="")
                with patch("luna_core.tools.media.webbrowser.open") as mock_open:
                    ctx_off.agent.handle_input("open youtube")
                    mock_open.assert_called_once_with("https://www.youtube.com")

    def test_personal_tools_dedup_and_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx, _ = self._make_ctx(tmp)
            reg = ctx.registry

            res1 = reg.execute("save_memory", {"text": "Lives in Dhaka"})
            self.assertTrue(res1["ok"])
            self.assertFalse(res1["result"]["already_known"])

            res2 = reg.execute("save_memory", {"text": "  lives in dhaka  "})
            self.assertTrue(res2["ok"])
            self.assertTrue(res2["result"]["already_known"])
            self.assertEqual(len(ctx.stores.memories.all()), 1)

            self.assertTrue(reg.execute("delete_memory", {"query": "dhaka"})["result"]["deleted"])
            self.assertEqual(len(ctx.stores.memories.all()), 0)

            reg.execute("add_task", {"text": "Write tests"})
            self.assertTrue(reg.execute("delete_task", {"query": "write"})["result"]["deleted"])

            reg.execute("add_reminder", {"text": "Drink water", "due_in_minutes": 5})
            self.assertTrue(reg.execute("complete_reminder", {"query": "water"})["result"]["completed"])
            reg.execute("add_reminder", {"text": "Stretch", "due_in_minutes": 10})
            self.assertTrue(reg.execute("delete_reminder", {"query": "stretch"})["result"]["deleted"])


if __name__ == "__main__":
    unittest.main()
