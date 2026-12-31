"""Unit tests for pure wake-word and self-echo helpers in VoiceService."""

from __future__ import annotations

import json
import unittest

from luna_core.services.stt import (
    build_wake_grammar,
    expand_wake_phrases,
    is_self_echo,
    match_wake_word,
)


class TestVoiceUtils(unittest.TestCase):
    def test_expand_wake_phrases(self):
        phrases = expand_wake_phrases("hey luna")
        self.assertIn("hey luna", phrases)
        self.assertIn("okay luna", phrases)
        self.assertIn("luna", phrases)
        self.assertIn("hey lunar", phrases)

    def test_build_wake_grammar(self):
        grammar_json, triggers = build_wake_grammar("hey luna")
        grammar = json.loads(grammar_json)
        self.assertIn("[unk]", grammar)
        for trig in triggers:
            self.assertIn(trig, grammar)

    def test_match_wake_word(self):
        matched, rem = match_wake_word("hey luna what time is it", "hey luna")
        self.assertTrue(matched)
        self.assertEqual(rem, "what time is it")

        matched2, rem2 = match_wake_word("[unk] lunar", "hey luna")
        self.assertTrue(matched2)
        self.assertEqual(rem2, "")

        matched3, _ = match_wake_word("good morning everyone", "hey luna")
        self.assertFalse(matched3)

    def test_is_self_echo(self):
        self.assertTrue(
            is_self_echo(
                "hello welcome back how can i help you today",
                "Hello! Welcome back. How can I help you today?",
                1.5,
            )
        )
        self.assertFalse(
            is_self_echo(
                "hello welcome back",
                "Hello! Welcome back.",
                10.0,
            )
        )
        self.assertFalse(
            is_self_echo(
                "what is the weather in tokyo",
                "The current time is 4:00 PM.",
                1.0,
            )
        )


if __name__ == "__main__":
    unittest.main()
