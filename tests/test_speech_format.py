"""Unit tests for markdown_to_html and prepare_speech_text."""

from __future__ import annotations

import unittest

from luna_core.brain.speech_format import markdown_to_html, prepare_speech_text


class TestSpeechFormat(unittest.TestCase):
    def test_markdown_to_html_escapes_html_and_renders_elements(self):
        raw = (
            "# Title\n"
            "Hello **world** and *stars* with <script>alert(1)</script>\n"
            "- item one\n"
            "- item two\n"
            "Inline `x = *y*` code\n"
            "Safe [Docs](https://example.com) and bad [Click](javascript:alert(1))\n"
            "```python\n"
            "def f(a):\n"
            "    return a < 10\n"
            "```"
        )
        out = markdown_to_html(raw)
        self.assertNotIn("<script>", out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", out)
        self.assertIn("<b>Title</b>", out)
        self.assertIn("<b>world</b>", out)
        self.assertIn("<i>stars</i>", out)
        self.assertIn("• item one", out)
        self.assertIn("• item two", out)
        # Inline code must not get italicized
        self.assertIn("x = *y*", out)
        self.assertNotIn("<i>y</i>", out)
        # Safe link rendered, javascript link blocked
        self.assertIn('<a href="https://example.com" style="color:#00e5ff;">Docs</a>', out)
        self.assertNotIn('href="javascript:', out)
        # Fenced code block rendered with escaped <
        self.assertIn("<pre ", out)
        self.assertIn("return a &lt; 10", out)

    def test_prepare_speech_text_plain_short(self):
        self.assertEqual(prepare_speech_text("Hello Rizve! How are you?"), "Hello Rizve! How are you?")

    def test_prepare_speech_text_strips_markdown(self):
        raw = "## Plan\n- Buy **milk** from [Store](https://example.com)\n- Run `pytest`"
        spoken = prepare_speech_text(raw)
        self.assertNotIn("#", spoken)
        self.assertNotIn("**", spoken)
        self.assertNotIn("https://", spoken)
        self.assertNotIn("`", spoken)
        self.assertIn("Store", spoken)
        self.assertIn("pytest", spoken)

    def test_prepare_speech_text_code_only_and_mixed(self):
        code_only = "```python\nprint('hi')\n```"
        self.assertEqual(prepare_speech_text(code_only), "I've shared the code in the chat.")

        mixed = "Here is a quick helper function.\n```python\ndef add(a, b):\n    return a + b\n```"
        spoken = prepare_speech_text(mixed)
        self.assertIn("Here is a quick helper function.", spoken)
        self.assertIn("I've put the code in the chat.", spoken)
        self.assertNotIn("return a + b", spoken)

    def test_prepare_speech_text_truncates_long_reply(self):
        long_text = (
            "First sentence is fine. Second sentence is also fine. "
            "Third sentence is fine too. Fourth sentence should be dropped."
        )
        spoken = prepare_speech_text(long_text, max_chars=200, max_sentences=2)
        self.assertIn("First sentence is fine.", spoken)
        self.assertNotIn("Fourth sentence", spoken)
        self.assertIn("The full details are in the chat.", spoken)

        huge_single = "word " * 120
        spoken_huge = prepare_speech_text(huge_single, max_chars=80, max_sentences=3)
        self.assertIn("...", spoken_huge)
        self.assertIn("The full details are in the chat.", spoken_huge)


if __name__ == "__main__":
    unittest.main()
