"""Unit tests for live web tools, YouTube summarizer, Python plugins, and stdio MCP loader."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from luna_core.brain.plugins import PluginManager
from luna_core.brain.registry import ToolRegistry
from luna_core.config import AppConfig
from luna_core.context import AppContext, UICallbacks
from luna_core.storage import DataStores
from luna_core.tools.web import (
    _parse_subtitle_text,
    extract_readable_text,
    fetch_webpage_content,
    search_live_web_info,
    summarize_youtube_video,
)


class _FakeResp:
    def __init__(self, status_code: int = 200, payload=None, text: str = "", headers=None, url: str = ""):
        self.status_code = status_code
        self._payload = payload
        self.text = text
        self.headers = headers or {}
        self.url = url
        self.encoding = "utf-8"

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, chunk_size: int = 16384):
        _ = chunk_size
        yield self.text.encode("utf-8")

    def json(self):
        return self._payload


class TestWebAndPlugins(unittest.TestCase):
    def _make_ctx(self, tmp: str, api_key: str = "test-key") -> AppContext:
        cfg = AppConfig(
            data_dir=os.path.join(tmp, "data"),
            models_dir=os.path.join(tmp, "models"),
            voices_dir=os.path.join(tmp, "voices"),
            faces_dir=os.path.join(tmp, "faces"),
            plugins_dir=os.path.join(tmp, "plugins"),
            load_bootstrap=False,
        )
        if api_key:
            cfg.apply({"gemini_api_key": api_key})
        return AppContext(cfg, DataStores(cfg), UICallbacks())

    def test_extract_readable_text(self):
        html = """
        <html><head><title>Luna Docs</title><style>body{color:red}</style></head>
        <body>
            <script>alert('hidden')</script>
            <h1>Welcome</h1>
            <p>Hello   <b>world</b>!</p>
            <div>Second line</div>
        </body></html>
        """
        title, text = extract_readable_text(html)
        self.assertEqual(title, "Luna Docs")
        self.assertIn("Welcome", text)
        self.assertIn("Hello world!", text)
        self.assertIn("Second line", text)
        self.assertNotIn("alert", text)
        self.assertNotIn("color:red", text)

    def test_fetch_webpage_blocks_non_http_and_parses_html(self):
        blocked = fetch_webpage_content("file:///etc/passwd")
        self.assertFalse(blocked["ok"])
        self.assertIn("scheme", blocked["error"].lower())

        fake = _FakeResp(
            200,
            text="<html><head><title>Example</title></head><body><p>Sample content.</p></body></html>",
            headers={"Content-Type": "text/html; charset=utf-8"},
            url="https://example.com/",
        )
        with patch("luna_core.tools.web.requests.get", return_value=fake):
            res = fetch_webpage_content("example.com")
        self.assertTrue(res["ok"])
        self.assertEqual(res["title"], "Example")
        self.assertEqual(res["content"], "Sample content.")

    def test_search_live_web_gemini_and_duckduckgo_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._make_ctx(tmp, api_key="key123")
            gem_resp = _FakeResp(
                200,
                payload={
                    "candidates": [
                        {
                            "content": {"parts": [{"text": "Python 3.13 is out."}]},
                            "groundingMetadata": {
                                "groundingChunks": [
                                    {"web": {"title": "Python.org", "uri": "https://python.org"}},
                                    {"web": {"title": "Duplicate", "uri": "https://python.org"}},
                                ]
                            },
                        }
                    ]
                },
            )
            with patch("luna_core.tools.web.requests.post", return_value=gem_resp):
                res = search_live_web_info(ctx, "latest python")
            self.assertTrue(res["ok"])
            self.assertEqual(res["source"], "gemini_google_search")
            self.assertEqual(len(res["sources"]), 1)

            # Fallback when no API key
            ctx_off = self._make_ctx(os.path.join(tmp, "off"), api_key="")
            ddg_resp = _FakeResp(
                200,
                payload={
                    "Heading": "Python",
                    "AbstractText": "Python is a programming language.",
                    "AbstractURL": "https://en.wikipedia.org/wiki/Python",
                },
            )
            with patch("luna_core.tools.web.requests.get", return_value=ddg_resp):
                res_ddg = search_live_web_info(ctx_off, "Python")
            self.assertTrue(res_ddg["ok"])
            self.assertEqual(res_ddg["source"], "duckduckgo")
            self.assertIn("programming language", res_ddg["answer"])

    def test_parse_subtitles_and_summarize_youtube(self):
        vtt = """WEBVTT

00:00:00.000 --> 00:00:02.000
<c>Hello</c> everyone

00:00:02.000 --> 00:00:04.000
Hello everyone
Welcome to Luna
"""
        self.assertEqual(_parse_subtitle_text(vtt, "vtt"), "Hello everyone Welcome to Luna")

        j3 = json.dumps(
            {
                "events": [
                    {"segs": [{"utf8": "First "}, {"utf8": "line."}]},
                    {"segs": [{"utf8": "Second line."}]},
                ]
            }
        )
        self.assertEqual(_parse_subtitle_text(j3, "json3"), "First line. Second line.")

        fake_info = {
            "title": "Demo Video",
            "uploader": "Luna Channel",
            "duration": 120,
            "webpage_url": "https://youtube.com/watch?v=abc",
            "description": "A short demo.",
            "subtitles": {"en": [{"ext": "json3", "url": "https://captions.example/en.json3"}]},
        }
        fake_ydl = MagicMock()
        fake_ydl.__enter__.return_value = fake_ydl
        fake_ydl.extract_info.return_value = fake_info
        with patch("yt_dlp.YoutubeDL", return_value=fake_ydl):
            with patch("luna_core.tools.web.requests.get", return_value=_FakeResp(200, text=j3)):
                res = summarize_youtube_video("https://youtube.com/watch?v=abc")
        self.assertTrue(res["ok"])
        self.assertEqual(res["title"], "Demo Video")
        self.assertTrue(res["has_transcript"])
        self.assertIn("First line.", res["transcript"])

    def test_python_plugin_loader_and_fault_isolation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._make_ctx(tmp)
            os.makedirs(ctx.config.plugins_dir, exist_ok=True)
            with open(os.path.join(ctx.config.plugins_dir, "good_plugin.py"), "w", encoding="utf-8") as f:
                f.write(
                    "def register(registry, ctx):\n"
                    "    @registry.tool(name='plugin_ping', description='Ping')\n"
                    "    def plugin_ping():\n"
                    "        return 'pong'\n"
                )
            with open(os.path.join(ctx.config.plugins_dir, "bad_plugin.py"), "w", encoding="utf-8") as f:
                f.write("def register(registry, ctx):\n    raise RuntimeError('boom')\n")

            reg = ToolRegistry()
            pm = PluginManager(ctx, reg)
            results = pm.load_python_plugins()
            self.assertEqual(len(results), 2)
            self.assertEqual(reg.execute("plugin_ping", {}), {"ok": True, "result": "pong"})
            bad = [r for r in results if r["file"] == "bad_plugin.py"][0]
            self.assertFalse(bad["ok"])

    def test_mcp_stdio_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = self._make_ctx(tmp)
            server_script = os.path.join(tmp, "mock_mcp.py")
            with open(server_script, "w", encoding="utf-8") as f:
                f.write(
                    "import json, sys\n"
                    "for line in sys.stdin:\n"
                    "    line = line.strip()\n"
                    "    if not line:\n"
                    "        continue\n"
                    "    msg = json.loads(line)\n"
                    "    method = msg.get('method')\n"
                    "    req_id = msg.get('id')\n"
                    "    if method == 'initialize':\n"
                    "        resp = {'jsonrpc': '2.0', 'id': req_id, 'result': {'protocolVersion': '2024-11-05', 'capabilities': {}}}\n"
                    "    elif method == 'tools/list':\n"
                    "        resp = {'jsonrpc': '2.0', 'id': req_id, 'result': {'tools': [{'name': 'echo', 'description': 'Echo text', 'inputSchema': {'type': 'object', 'properties': {'msg': {'type': 'string'}}, 'required': ['msg']}}]}}\n"
                    "    elif method == 'tools/call':\n"
                    "        args = msg.get('params', {}).get('arguments', {})\n"
                    "        resp = {'jsonrpc': '2.0', 'id': req_id, 'result': {'content': [{'type': 'text', 'text': 'ECHO:' + str(args.get('msg', ''))}]}}\n"
                    "    else:\n"
                    "        continue\n"
                    "    sys.stdout.write(json.dumps(resp) + '\\n')\n"
                    "    sys.stdout.flush()\n"
                )
            with open(ctx.config.mcp_config_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "servers": {
                            "mock": {
                                "command": sys.executable,
                                "args": ["-u", server_script],
                                "enabled": True,
                            }
                        }
                    },
                    f,
                )

            reg = ToolRegistry()
            pm = PluginManager(ctx, reg)
            try:
                results = pm.load_mcp_servers()
                self.assertEqual(len(results), 1)
                self.assertTrue(results[0]["ok"])
                self.assertIn("mcp_mock_echo", results[0]["tools"])
                exec_res = reg.execute("mcp_mock_echo", {"msg": "hello"})
                self.assertEqual(exec_res, {"ok": True, "result": "ECHO:hello"})
            finally:
                pm.shutdown()


if __name__ == "__main__":
    unittest.main()
