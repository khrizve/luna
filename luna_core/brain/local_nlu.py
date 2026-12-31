"""Trainable local intent & slot brain (NumPy softmax regression, <15 ms on CPU, Qt-free)."""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from luna_core.context import AppContext
from luna_core.tools.apps import APP_ALIASES, find_app, launch_app_by_query
from luna_core.tools.awareness import build_daily_briefing
from luna_core.tools.files import create_local_file, create_local_folder
from luna_core.tools.media import fetch_weather
from luna_core.tools.pc_control import (
    collect_system_stats,
    read_clipboard_text,
    run_brightness_action,
    run_media_action,
    run_volume_action,
)
from luna_core.tools.routines import execute_routine, resolve_routine

DEFAULT_INTENT_EXAMPLES: dict[str, list[str]] = {
    "open_app": [
        "open calculator",
        "open firefox",
        "open vs code",
        "open vscode",
        "open terminal",
        "open files",
        "open browser",
        "open discord",
        "open chrome",
        "open obs",
        "open obs studio",
        "open settings",
        "open up discord",
        "pull up vs code",
        "fire up terminal",
        "launch blender",
        "launch spotify",
        "launch notepad",
        "start terminal",
        "start calculator",
        "firefox kholo",
        "chrome kholo",
        "vs code kholo",
    ],
    "add_task": [
        "add buy milk to my tasks",
        "add finish homework to tasks",
        "add buy milk to my list",
        "put call mom on my list",
        "don't let me forget to buy milk",
        "add task call mom",
        "new task clean my desk",
        "create a task to review PR",
        "put submit report on my todo list",
        "add grocery shopping to my to do list",
        "add practice coding to my task list",
        "task add buy eggs",
        "add check emails to tasks",
    ],
    "list_tasks": [
        "list my tasks",
        "show my tasks",
        "what are my tasks",
        "what do i have to do",
        "what's on my list",
        "check my tasks",
        "what is on my todo list",
        "show todo list",
        "pending tasks",
        "show pending tasks",
        "read my tasks",
    ],
    "complete_task": [
        "complete task buy milk",
        "mark buy milk as done",
        "mark finish homework done",
        "mark send email as done",
        "mark pay bills as done",
        "finish task clean desk",
        "done with grocery shopping",
        "i'm done with workout",
        "i finished reading chapter two",
        "cross off laundry",
        "check off submit report",
        "mark check emails complete",
    ],
    "add_reminder": [
        "remind me in 10 minutes to stretch",
        "remind me in 5 minutes to drink water",
        "remind me in 1 hour to check the build",
        "set a reminder in 30 minutes to take a break",
        "set a timer for 5 minutes to check tea",
        "ping me in 10 minutes to stretch",
        "in 15 minutes remind me to call alex",
        "remind me to stretch in 15 minutes",
        "remind me to call Alex in 2 hours",
        "reminder in 20 seconds to test",
        "set reminder for 10 minutes check oven",
    ],
    "list_reminders": [
        "list my reminders",
        "show my reminders",
        "what are my reminders",
        "what reminders do i have",
        "do i have any reminders",
        "show upcoming reminders",
        "any reminders",
        "check my reminders",
    ],
    "save_memory": [
        "remember that I prefer Python over Java",
        "remember that my favorite color is purple",
        "remember I live in Dhaka",
        "remember my birthday is may 5",
        "note that i prefer dark mode",
        "note that my favorite snack is mango",
        "note that i work remotely",
        "don't forget that i live in dhaka",
        "save to memory I drink black coffee",
        "please remember that my dog is named Luna",
        "keep in mind that I work night shifts",
    ],
    "volume_set": [
        "set volume to 50",
        "set volume to 80 percent",
        "volume 30",
        "volume at 50",
        "volume to 65%",
        "max volume",
        "full volume",
        "half volume",
        "change volume to 40",
        "put volume at 20",
        "make volume 75 percent",
    ],
    "volume_up": [
        "volume up",
        "turn up the volume",
        "increase volume",
        "increase the volume",
        "louder",
        "a bit louder",
        "a little louder",
        "it's too quiet",
        "crank it up",
        "turn it up",
        "turn it up a bit",
        "raise the volume",
        "sound barao",
        "awaz barao",
    ],
    "volume_down": [
        "volume down",
        "turn down the volume",
        "decrease volume",
        "decrease the volume",
        "quieter",
        "a bit quieter",
        "a little quieter",
        "it's too loud",
        "lower it a bit",
        "turn it down",
        "turn it down a bit",
        "lower the volume",
        "sound komao",
        "awaz komao",
    ],
    "volume_mute": [
        "mute",
        "mute it",
        "mute volume",
        "mute audio",
        "mute sound",
        "silence audio",
        "silence the volume",
        "cut the sound",
        "turn off sound",
        "turn off volume",
        "turn off the volume",
        "turn the volume off",
    ],
    "volume_unmute": [
        "unmute",
        "unmute it",
        "unmute volume",
        "unmute audio",
        "unmute sound",
        "turn on sound",
        "turn on volume",
        "turn on the volume",
        "turn the volume on",
        "bring the sound back",
        "sound back on",
        "restore sound",
    ],
    "volume_get": [
        "what is the volume",
        "check volume",
        "current volume",
        "volume level",
        "how loud is the volume",
    ],
    "brightness_up": [
        "increase brightness",
        "increase the brightness",
        "increase the brightness level",
        "brightness up",
        "turn up the brightness",
        "make the screen brighter",
        "brighter",
        "screen is too dim",
        "screen is too dark",
    ],
    "brightness_down": [
        "decrease brightness",
        "decrease the brightness",
        "decrease the brightness level",
        "brightness down",
        "turn down the brightness",
        "dim the screen",
        "dimmer",
        "lower the brightness",
        "screen is too bright",
    ],
    "brightness_set": [
        "set brightness to 70",
        "set brightness to 50 percent",
        "brightness 80",
        "screen brightness 60 percent",
        "max brightness",
        "full brightness",
        "minimum brightness",
    ],
    "brightness_get": [
        "what is the brightness",
        "check brightness",
        "current brightness",
        "brightness level",
    ],
    "media_control": [
        "pause music",
        "resume music",
        "play pause",
        "pause playback",
        "next track",
        "next song",
        "skip song",
        "previous track",
        "previous song",
        "stop music",
        "what song is playing",
        "now playing",
    ],
    "system_stats": [
        "system stats",
        "check battery",
        "tell me the battery",
        "battery level",
        "how much battery is left",
        "how is my battery",
        "how's my battery doing",
        "battery percentage",
        "check ram",
        "tell me the ram",
        "ram usage",
        "how much ram am i using",
        "memory usage",
        "cpu usage",
        "disk space",
        "pc status",
        "system status",
        "how is my laptop doing",
        "check cpu and ram",
    ],
    "read_clipboard": [
        "read clipboard",
        "what is in my clipboard",
        "show my clipboard",
        "check clipboard",
        "paste clipboard",
        "whats on my clipboard",
    ],
    "get_weather": [
        "what is the weather",
        "tell me the weather",
        "whats the weather in Dhaka",
        "weather in Tokyo",
        "weather of Dhaka",
        "weather for London",
        "weather like in Dhaka",
        "how is the weather",
        "how's the weather",
        "how is the weather outside",
        "is it raining",
        "is it hot outside",
        "what's it like outside",
        "temperature in Dhaka",
        "current weather",
        "weather report",
        "today's weather",
    ],
    "set_traits": [
        "set humor to 75 percent",
        "set humor to 20",
        "set human level to 75",
        "human level 0",
        "set humour level to 50",
        "humour level 80",
        "dial humor down to 10",
        "turn humor up to 80 percent",
        "humor 60 percent",
        "be funnier",
        "more funny",
        "more humor",
        "less funny",
        "be serious",
        "tone down the jokes",
        "set directness to 90 percent",
        "set directness to 50",
        "be more direct",
        "be gentler",
        "less direct",
        "honesty 80 percent",
        "set honesty to 75",
        "speak faster",
        "talk faster",
        "speed up",
        "top speed",
        "max speed",
        "full speed",
        "speak slower",
        "talk slower",
        "slow down",
        "normal speed",
        "default speed",
        "reset voice speed",
        "set speech speed to 1.2",
    ],
    "daily_briefing": [
        "brief me",
        "give me a briefing",
        "morning briefing",
        "daily briefing",
        "status report",
        "catch me up",
        "give me a status report",
    ],
    "run_routine": [
        "coding mode",
        "activate coding mode",
        "start coding mode",
        "start dev mode",
        "focus mode",
        "start focus mode",
        "start pomodoro",
        "study mode",
        "night mode",
        "activate night mode",
        "chill mode",
        "wind down mode",
    ],
    "create_file": [
        "create a file",
        "create a file in downloads",
        "create a file in downloads folder",
        "create a new file",
        "create a new file in desktop",
        "create another file",
        "create me a file",
        "create a file for me",
        "make a file in documents",
        "make a new file called notes.txt",
        "create a file named test.txt in downloads",
        "create a new one",
        "create another one",
        "make another one",
    ],
    "create_folder": [
        "create a folder",
        "create a folder in downloads",
        "create a folder in downloads folder",
        "create a new folder",
        "create a new folder on desktop",
        "create another folder",
        "make a folder in documents",
        "make a new folder called projects",
        "create a folder named photos in downloads",
        "mkdir projects",
    ],
    "none": [
        "explain python decorators",
        "help me plan my day",
        "tell me a story",
        "write a sorting function in python",
        "what time is it in tokyo",
        "summarize this article",
        "how does gravity work",
        "who invented the internet",
        "can you explain something interesting to me",
        "i need help with coding",
        "tell me a short story",
        "compare react and vue",
        "debug this error message",
        "translate hello to japanese",
        "what is the capital of france",
        "give me three dinner ideas",
        "hello how are you doing today",
        "thank you so much",
        "why is the sky blue",
        "write a poem about the moon",
        "look at my screen and explain this",
        "what am i holding right now",
        "search the web for python 3.13 news",
        "summarize this youtube video",
        "run ls in terminal",
        "i couldn't sleep last night",
        "how do i exit vim",
        "tell me about artificial intelligence",
        "roast me",
        "what can you do",
        "you are awesome",
        "play arcade song",
    ],
}

_CLASSIC_APP_KINDS = frozenset({"browser", "files", "terminal", "calculator", "notepad"})
_WEB_SITE_NAMES = frozenset(
    {
        "youtube", "google", "github", "gmail", "reddit", "wikipedia",
        "twitter", "x", "facebook", "instagram", "netflix", "chatgpt",
        "openai", "whatsapp",
    }
)
_MULTI_ACTION_RE = re.compile(
    r"\b(?:and|then)\s+(?:add|remind|open|launch|start|set|mute|unmute|turn|remember|save|complete|mark|check|read|show|list)\b",
    re.IGNORECASE,
)

_LEAD_FILLER_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"^(?:hey|hi|ok|okay|yo)?\s*luna\b[,:\s]+", re.IGNORECASE),
    re.compile(r"^(?:hey|uh|um|so|well|ok|okay)[,\s]+", re.IGNORECASE),
    re.compile(r"^(?:can|could|would|will)\s+you\s+(?:please\s+)?", re.IGNORECASE),
    re.compile(r"^would\s+you\s+mind\s+", re.IGNORECASE),
    re.compile(r"^please\s+", re.IGNORECASE),
    re.compile(r"^(?:i\s+want|i\s+need|i'?d\s+like)\s+you\s+to\s+", re.IGNORECASE),
    re.compile(r"^go\s+ahead\s+and\s+", re.IGNORECASE),
    re.compile(r"^just\s+", re.IGNORECASE),
)
_TAIL_FILLER_RE = re.compile(
    r"(?:\s+(?:please|for\s+me|right\s+now|thanks|thank\s+you|luna))+[?.!]*$",
    re.IGNORECASE,
)


def normalize_human_command(raw: str) -> str:
    """Strip polite/wake conversational wrappers while preserving payload casing."""
    original = str(raw or "").strip()
    if not original:
        return ""
    text = original
    for _ in range(3):
        changed = False
        for pat in _LEAD_FILLER_RES:
            m = pat.match(text)
            if m and text[m.end() :].strip():
                candidate = text[m.end() :].strip()
                if candidate:
                    text = candidate
                    changed = True
                    break
        if not changed:
            break
    m_tail = _TAIL_FILLER_RE.search(text)
    if m_tail:
        candidate = text[: m_tail.start()].strip(" ,")
        if candidate:
            text = candidate
    return text or original


def _featurize(text: str, dim: int = 2048) -> np.ndarray:
    """Hash word unigrams, bigrams, and char 3/4-grams into an L2-normalized vector."""
    norm = re.sub(r"[^a-z0-9\s]", " ", str(text or "").lower())
    norm = re.sub(r"\s+", " ", norm).strip()
    vec = np.zeros(dim, dtype=np.float32)
    if not norm:
        return vec

    tokens = norm.split()
    feats: list[str] = []
    for tok in tokens:
        feats.append(f"w:{tok}")
    for i in range(len(tokens) - 1):
        feats.append(f"b:{tokens[i]}_{tokens[i + 1]}")
    padded = f"<{norm}>"
    for n in (3, 4):
        for i in range(max(0, len(padded) - n + 1)):
            feats.append(f"c{n}:{padded[i : i + n]}")

    for feat in feats:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % dim
        vec[idx] += 1.0

    norm_val = float(np.linalg.norm(vec))
    if norm_val > 0.0:
        vec /= norm_val
    return vec


class LocalIntentClassifier:
    """Lightweight L2-regularized softmax regression classifier implemented in NumPy."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.labels: list[str] = []
        self.W: np.ndarray | None = None
        self.b: np.ndarray | None = None

    def train(
        self,
        examples_by_intent: dict[str, list[str]],
        epochs: int = 300,
        lr: float = 12.0,
        reg: float = 1e-4,
    ) -> None:
        labels = sorted(k for k, v in examples_by_intent.items() if v)
        if not labels:
            self.labels = []
            self.W = None
            self.b = None
            return

        xs: list[np.ndarray] = []
        ys: list[int] = []
        for idx, label in enumerate(labels):
            for phrase in examples_by_intent[label]:
                text = str(phrase or "").strip()
                if not text:
                    continue
                xs.append(_featurize(text, dim=self.dim))
                ys.append(idx)

        if not xs:
            return

        X = np.vstack(xs)  # (N, D)
        n_samples = X.shape[0]
        n_classes = len(labels)
        Y = np.zeros((n_samples, n_classes), dtype=np.float32)
        Y[np.arange(n_samples), ys] = 1.0

        W = np.zeros((self.dim, n_classes), dtype=np.float32)
        b = np.zeros(n_classes, dtype=np.float32)

        inv_n = np.float32(1.0 / n_samples)
        for _ in range(epochs):
            logits = X @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_l = np.exp(logits)
            probs = exp_l / exp_l.sum(axis=1, keepdims=True)

            diff = (probs - Y) * inv_n
            grad_W = X.T @ diff + reg * W
            grad_b = diff.sum(axis=0)
            W -= lr * grad_W
            b -= lr * grad_b

        self.labels = labels
        self.W = W
        self.b = b

    def predict(self, text: str) -> tuple[str, float, float]:
        """Return (top_intent, top_probability, margin_over_second)."""
        if self.W is None or self.b is None or not self.labels:
            return ("none", 0.0, 0.0)
        x = _featurize(text, dim=self.dim)
        logits = x @ self.W + self.b
        logits -= float(logits.max())
        exp_l = np.exp(logits)
        probs = exp_l / float(exp_l.sum())

        order = np.argsort(probs)[::-1]
        top_idx = int(order[0])
        top_prob = float(probs[top_idx])
        second_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
        return (self.labels[top_idx], top_prob, top_prob - second_prob)


def _merge_intent_examples(custom_path: str | None) -> dict[str, list[str]]:
    merged: dict[str, list[str]] = {k: list(v) for k, v in DEFAULT_INTENT_EXAMPLES.items()}
    if custom_path and os.path.isfile(custom_path):
        try:
            with open(custom_path, "r", encoding="utf-8") as f:
                custom = json.load(f)
            if isinstance(custom, dict):
                for intent, phrases in custom.items():
                    if not isinstance(phrases, list):
                        continue
                    bucket = merged.setdefault(str(intent), [])
                    for p in phrases:
                        s = str(p or "").strip()
                        if s and s not in bucket:
                            bucket.append(s)
        except Exception as e:
            logging.error(f"Failed loading custom local intents from {custom_path}: {e}")
    return merged


_DEFAULT_CACHE_LOCK = threading.Lock()
_DEFAULT_CACHE: tuple[list[str], np.ndarray, np.ndarray] | None = None


class LocalIntentEngine:
    """Fast zero-LLM command router powered by LocalIntentClassifier + slot extractors."""

    MIN_CONFIDENCE = 0.58
    MIN_MARGIN = 0.12
    MAX_WORDS = 18

    def __init__(self, custom_intents_path: str | None = None) -> None:
        self.custom_intents_path = custom_intents_path
        self._lock = threading.RLock()
        self.classifier = LocalIntentClassifier()
        self.retrain()

    def retrain(self) -> None:
        global _DEFAULT_CACHE
        with self._lock:
            has_custom = bool(
                self.custom_intents_path and os.path.isfile(self.custom_intents_path)
            )
            if not has_custom:
                with _DEFAULT_CACHE_LOCK:
                    if _DEFAULT_CACHE is not None:
                        labels, W, b = _DEFAULT_CACHE
                        self.classifier.labels = list(labels)
                        self.classifier.W = W.copy()
                        self.classifier.b = b.copy()
                        return
                    dataset = _merge_intent_examples(None)
                    self.classifier.train(dataset)
                    if self.classifier.W is not None and self.classifier.b is not None:
                        _DEFAULT_CACHE = (
                            list(self.classifier.labels),
                            self.classifier.W.copy(),
                            self.classifier.b.copy(),
                        )
                    return

            dataset = _merge_intent_examples(self.custom_intents_path)
            self.classifier.train(dataset)

    def _predict(self, text: str) -> tuple[str, float, float]:
        with self._lock:
            return self.classifier.predict(text)

    # ---------------- slot extraction helpers ----------------
    @staticmethod
    def _extract_app_query(raw: str) -> str:
        text = raw.strip(" ?.!")
        m_bn = re.match(r"^(.+?)\s+kholo$", text, flags=re.IGNORECASE)
        if m_bn:
            return m_bn.group(1).strip()
        m = re.match(
            r"^(?:please\s+)?(?:open\s+up|pull\s+up|fire\s+up|open|launch|start|run)\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if m:
            candidate = m.group(1).strip()
            candidate = re.sub(r"^(?:the|my)\s+", "", candidate, flags=re.IGNORECASE)
            return candidate
        return ""

    @staticmethod
    def _extract_task_text(raw: str) -> str:
        text = raw.strip(" ?.!")
        m1 = re.match(
            r"^(?:please\s+)?(?:add|put)\s+(.+?)\s+(?:to|on)\s+(?:my\s+)?(?:tasks?|to[\s-]?do(?:\s+list)?|task\s+list|list)$",
            text,
            flags=re.IGNORECASE,
        )
        if m1:
            return m1.group(1).strip()
        m2 = re.match(
            r"^(?:please\s+)?(?:add\s+task|new\s+task|create\s+(?:a\s+)?task(?:\s+to)?|task\s+add|don'?t\s+let\s+me\s+forget\s+to)\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        if m2:
            return m2.group(1).strip()
        return ""

    @staticmethod
    def _extract_complete_task_query(raw: str) -> str:
        text = raw.strip(" ?.!")
        patterns = (
            r"^(?:mark|set)\s+(?:task\s+)?(.+?)\s+(?:as\s+)?(?:done|complete|completed|finished)$",
            r"^(?:i'?m\s+|i\s+am\s+)?done\s+with\s+(?:task\s+)?(.+)$",
            r"^i\s+finished\s+(?:task\s+)?(.+)$",
            r"^(?:complete|finish|check\s+off|cross\s+off)\s+(?:task\s+)?(.+)$",
        )
        for pat in patterns:
            m = re.match(pat, text, flags=re.IGNORECASE)
            if m:
                return m.group(1).strip()
        return ""

    @staticmethod
    def _extract_reminder_slots(raw: str) -> tuple[str, int] | None:
        text = raw.strip(" ?.!")
        dur_re = r"in\s+(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)"
        m = re.search(dur_re, text, flags=re.IGNORECASE)
        if not m:
            m = re.search(r"for\s+(\d+)\s*(seconds?|secs?|minutes?|mins?|hours?|hrs?)", text, flags=re.IGNORECASE)
        if not m:
            return None
        amount = int(m.group(1))
        unit = m.group(2).lower()
        if unit.startswith("s"):
            seconds = amount
        elif unit.startswith("h"):
            seconds = amount * 3600
        else:
            seconds = amount * 60
        if seconds <= 0:
            return None

        before = text[: m.start()].strip()
        after = text[m.end() :].strip()
        # Strip leading reminder boilerplate
        before = re.sub(
            r"^(?:please\s+)?(?:set\s+(?:a\s+)?(?:reminder|timer)|remind\s+me|ping\s+me|reminder)\s*(?:to)?\s*",
            "",
            before,
            flags=re.IGNORECASE,
        ).strip()
        after = re.sub(
            r"^(?:remind\s+me\s+(?:to\s+)?|ping\s+me\s+(?:to\s+)?|to\s+|that\s+|for\s+)",
            "",
            after,
            flags=re.IGNORECASE,
        ).strip()
        task = after if after else before
        task = task.strip(" ,.")
        if not task:
            return None
        return (task, seconds)

    @staticmethod
    def _extract_memory_text(raw: str) -> str:
        text = raw.strip(" .!")
        m = re.match(
            r"^(?:please\s+)?(?:remember(?:\s+that)?|note\s+that|don'?t\s+forget(?:\s+that)?|save\s+to\s+memory|keep\s+in\s+mind(?:\s+that)?)\s+(.+)$",
            text,
            flags=re.IGNORECASE,
        )
        return m.group(1).strip() if m else ""

    @staticmethod
    def _extract_volume_level(raw: str) -> int | None:
        low = raw.lower()
        if re.search(r"\b(?:max|maximum|full)\b", low):
            return 100
        if re.search(r"\bhalf\b", low):
            return 50
        m = re.search(r"\b(\d{1,3})\s*%?", raw)
        if not m:
            return None
        return max(0, min(100, int(m.group(1))))

    @staticmethod
    def _extract_brightness_level(raw: str) -> int | None:
        low = raw.lower()
        if re.search(r"\b(?:max|maximum|full)\b", low):
            return 100
        if re.search(r"\bhalf\b", low):
            return 50
        if re.search(r"\b(?:min|minimum|lowest)\b", low):
            return 10
        m = re.search(r"\b(\d{1,3})\s*%?", raw)
        if not m:
            return None
        return max(5, min(100, int(m.group(1))))

    @staticmethod
    def _extract_weather_city(raw: str, default_city: str) -> str:
        m = re.search(
            r"\b(?:weather|temperature|raining|rain|forecast|hot|cold)(?:\s+like)?\s+(?:in|for|at|of)\s+(.+)$",
            raw.strip(" ?!."),
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).strip(" ?.!")
        return default_city

    @staticmethod
    def _extract_create_fs_slots(raw: str, default_kind: str) -> tuple[str, str | None, bool]:
        """Extract (name, directory, is_generic_another) for create_file/create_folder."""
        text = raw.strip(" ?.!")
        low = text.lower()
        is_generic_another = bool(
            re.match(
                r"^(?:create|make)\s+(?:a\s+)?(?:new|another)\s+one$",
                low,
            )
        )
        if is_generic_another:
            return ("", None, True)

        if default_kind == "folder":
            m_mk = re.match(r"^mkdir\s+(.+)$", text, flags=re.IGNORECASE)
            if m_mk:
                return (m_mk.group(1).strip(" \"'"), None, False)

        dir_match = re.search(
            r"\b(?:in|on|inside|under|at)\s+(?:the\s+|my\s+)?(.+?)(?=\s+(?:called|named|name|with|containing)\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        directory = None
        if dir_match:
            d_cand = dir_match.group(1).strip(" \"',.")
            d_cand = re.sub(r"\s+(?:folder|directory|dir)$", "", d_cand, flags=re.IGNORECASE).strip()
            if d_cand:
                directory = d_cand

        name_match = re.search(
            r"\b(?:called|named|name)\s+(.+?)(?=\s+(?:in|on|inside|under|at|with|containing)\b|$)",
            text,
            flags=re.IGNORECASE,
        )
        name = name_match.group(1).strip(" \"',.") if name_match else ""
        return (name, directory, False)

    # ---------------- main dispatch ----------------
    def try_handle(self, raw_text: str, ctx: AppContext) -> tuple[bool, str]:
        text = normalize_human_command(raw_text)
        if not text:
            return (False, "")
        if len(text.split()) > self.MAX_WORDS:
            return (False, "")
        if _MULTI_ACTION_RE.search(text):
            return (False, "")

        intent, prob, margin = self._predict(text)
        if intent == "none" or prob < self.MIN_CONFIDENCE or margin < self.MIN_MARGIN:
            return (False, "")

        low = text.lower()
        if intent == "open_app":
            query = self._extract_app_query(text)
            if not query:
                return (False, "")
            q_low = query.lower()
            if "." in q_low or q_low in _WEB_SITE_NAMES:
                return (False, "")
            if q_low not in _CLASSIC_APP_KINDS:
                matched = find_app(query)
                if matched is None:
                    return (False, "")
                alias_targets = APP_ALIASES.get(q_low, ())
                name_low = matched.name.lower()
                is_strong_match = (
                    q_low in name_low
                    or any(t in name_low for t in alias_targets)
                )
                if not is_strong_match:
                    return (False, "")
            ok, label = launch_app_by_query(query, callbacks=ctx.callbacks)
            return (True, f"{label} is open for you." if ok else label)

        if intent == "add_task":
            task_text = self._extract_task_text(text)
            if not task_text:
                return (False, "")
            ctx.stores.tasks.add(task_text)
            ctx.callbacks.refresh_data()
            return (True, f"Got it — '{task_text}' is on your task list.")

        if intent == "list_tasks":
            pending = [t for t in ctx.stores.tasks.all() if not t.get("done")]
            if not pending:
                return (True, "Your task list is completely clear.")
            lines = "\n".join(f"- {t['text']}" for t in pending[:10])
            return (True, f"You have {len(pending)} pending task(s):\n{lines}")

        if intent == "complete_task":
            query = self._extract_complete_task_query(text)
            if not query:
                return (False, "")
            updated = ctx.stores.tasks.complete_by_query(query)
            if updated is None:
                return (True, f"I didn't find a pending task matching '{query}'.")
            ctx.callbacks.refresh_data()
            return (True, f"Nice — marked '{updated['text']}' as done.")

        if intent == "add_reminder":
            slots = self._extract_reminder_slots(text)
            if slots is None:
                return (False, "")
            rem_text, secs = slots
            due_dt = datetime.datetime.now() + datetime.timedelta(seconds=secs)
            ctx.stores.reminders.add(rem_text, due_at=due_dt.isoformat(timespec="seconds"))
            ctx.callbacks.refresh_data()
            when = due_dt.strftime("%I:%M %p").lstrip("0")
            return (True, f"I'll remind you to {rem_text} at {when}.")

        if intent == "list_reminders":
            upcoming = [r for r in ctx.stores.reminders.all() if not r.get("done")]
            if not upcoming:
                return (True, "No upcoming reminders right now.")
            lines = []
            for r in upcoming[:10]:
                due = str(r.get("due_at") or "").replace("T", " ")[:16]
                lines.append(f"- {r['text']}" + (f" ({due})" if due else ""))
            return (True, f"You have {len(upcoming)} reminder(s):\n" + "\n".join(lines))

        if intent == "save_memory":
            fact = self._extract_memory_text(text)
            if not fact:
                return (False, "")
            if ctx.stores.memories.find_duplicate(fact) is not None:
                return (True, "I already have that tucked away.")
            ctx.stores.memories.add(fact)
            ctx.callbacks.refresh_data()
            return (True, f"Noted — I'll remember {fact}.")

        if intent == "volume_set":
            lvl = self._extract_volume_level(text)
            if lvl is None:
                return (False, "")
            res = run_volume_action("set", level=lvl)
            if res.get("ok"):
                return (True, f"Volume is at {lvl}%.")
            return (True, res.get("error") or "Couldn't adjust volume.")

        if intent == "volume_up":
            res = run_volume_action("up", step=10)
            return (True, "Turned it up a notch." if res.get("ok") else (res.get("error") or "Couldn't adjust volume."))

        if intent == "volume_down":
            res = run_volume_action("down", step=10)
            return (True, "Brought the volume down." if res.get("ok") else (res.get("error") or "Couldn't adjust volume."))

        if intent == "volume_mute":
            res = run_volume_action("mute")
            return (True, "Muted." if res.get("ok") else (res.get("error") or "Couldn't mute audio."))

        if intent == "volume_unmute":
            res = run_volume_action("unmute")
            return (True, "Sound is back on." if res.get("ok") else (res.get("error") or "Couldn't unmute audio."))

        if intent == "volume_get":
            res = run_volume_action("get")
            if res.get("ok"):
                pct = res.get("volume_percent")
                muted = " and muted" if res.get("muted") else ""
                return (True, f"Volume is at {pct}%{muted}.")
            return (True, res.get("error") or "Couldn't read volume.")

        if intent == "brightness_up":
            res = run_brightness_action("up", step=10)
            return (
                True,
                "Brightened the screen a bit."
                if res.get("ok")
                else (res.get("error") or "Couldn't adjust brightness."),
            )

        if intent == "brightness_down":
            res = run_brightness_action("down", step=10)
            return (
                True,
                "Dimmed the screen a bit."
                if res.get("ok")
                else (res.get("error") or "Couldn't adjust brightness."),
            )

        if intent == "brightness_set":
            lvl = self._extract_brightness_level(text)
            if lvl is None:
                return (False, "")
            res = run_brightness_action("set", level=lvl)
            if res.get("ok"):
                return (True, f"Brightness is at {lvl}%.")
            return (True, res.get("error") or "Couldn't adjust brightness.")

        if intent == "brightness_get":
            res = run_brightness_action("get")
            if res.get("ok"):
                pct = res.get("brightness_percent")
                return (True, f"Brightness is at {pct}%.")
            return (True, res.get("error") or "Couldn't read brightness.")

        if intent == "media_control":
            if "next" in low or "skip" in low:
                action = "next"
            elif "prev" in low:
                action = "previous"
            elif "stop" in low:
                action = "stop"
            elif "playing" in low or "status" in low:
                action = "status"
            else:
                action = "play_pause"
            res = run_media_action(action)
            if res.get("ok"):
                out = res.get("output") or ""
                return (True, out if (action == "status" and out) else f"Media {action.replace('_', ' ')} done.")
            return (True, res.get("error") or "Couldn't control media playback.")

        if intent == "system_stats":
            s = collect_system_stats()
            parts = []
            if "ram_percent" in s:
                parts.append(f"RAM is at {s['ram_percent']}% ({s['ram_used_gb']} of {s['ram_total_gb']} GB)")
            if "cpu_cores" in s:
                load = f", load {s['load_avg_1m']}" if "load_avg_1m" in s else ""
                parts.append(f"{s['cpu_cores']} CPU cores{load}")
            if "disk_percent" in s:
                parts.append(f"disk is {s['disk_percent']}% used")
            if "battery_percent" in s:
                parts.append(f"battery at {s['battery_percent']}% ({s.get('battery_status', 'unknown').lower()})")
            return (True, "Systems look steady — " + ", ".join(parts) + ".")

        if intent == "set_traits":
            m_num = re.search(r"(\d+(?:\.\d+)?)", low)
            if any(k in low for k in ("humor", "humour", "wit", "funny", "funnier", "serious", "joke")) or (
                "human" in low and ("level" in low or m_num is not None)
            ):
                cur = int(ctx.config.humor_level)
                if m_num:
                    val = max(0, min(100, int(round(float(m_num.group(1))))))
                elif "serious" in low or "no humor" in low:
                    val = 15
                elif "less" in low or "tone down" in low or "lower" in low or "down" in low:
                    val = max(0, cur - 20)
                elif "more" in low or "funnier" in low or "up" in low:
                    val = min(100, cur + 20)
                else:
                    return (False, "")
                ctx.config.apply({"humor_level": val})
                ctx.callbacks.refresh_data()
                if val >= 70:
                    return (True, f"[playful] Humor set to {val}%. Let's keep things interesting.")
                if val <= 25:
                    return (True, f"[calm] Humor dialed down to {val}%. Strictly focused.")
                return (True, f"[happy] Humor set to {val}%.")
            if "direct" in low or "honest" in low or "gentler" in low or "softer" in low:
                cur = int(ctx.config.directness_level)
                if m_num:
                    val = max(0, min(100, int(round(float(m_num.group(1))))))
                elif "gentler" in low or "softer" in low or "less" in low or "down" in low:
                    val = max(0, cur - 20)
                elif "more" in low or "up" in low:
                    val = min(100, cur + 20)
                else:
                    return (False, "")
                ctx.config.apply({"directness_level": val})
                ctx.callbacks.refresh_data()
                if val >= 75:
                    return (True, f"[calm] Directness at {val}%. No sugarcoating.")
                return (True, f"[happy] Directness set to {val}%.")
            if "speed" in low or "faster" in low or "slower" in low or "fast" in low or "slow" in low:
                cur = ctx.config.speech_speed
                if any(k in low for k in ("max", "top", "full")):
                    new_speed = 1.50
                elif any(k in low for k in ("reset", "normal", "default")):
                    new_speed = 1.08
                elif "faster" in low or "speed up" in low or ("fast" in low and not m_num):
                    new_speed = min(1.50, round(cur + 0.12, 2))
                elif "slower" in low or "slow down" in low or ("slow" in low and not m_num):
                    new_speed = max(0.70, round(cur - 0.12, 2))
                elif m_num:
                    new_speed = max(0.70, min(1.50, round(float(m_num.group(1)), 2)))
                else:
                    return (False, "")
                ctx.config.apply({"speech_speed": new_speed})
                ctx.callbacks.refresh_data()
                return (True, f"[happy] Voice speed set to {new_speed:.2f}x.")
            return (False, "")

        if intent == "read_clipboard":
            res = read_clipboard_text(ctx)
            if res.get("ok"):
                content = str(res.get("text") or "").strip()
                if not content:
                    return (True, "Your clipboard is empty.")
                return (True, f"Your clipboard contains:\n{content[:1000]}")
            return (True, res.get("error") or "Couldn't read clipboard.")

        if intent == "get_weather":
            city = self._extract_weather_city(text, ctx.config.home_city)
            return (True, fetch_weather(city, ctx.config.weather_api_key))

        if intent == "daily_briefing":
            return (True, build_daily_briefing(ctx)["summary"])

        if intent == "run_routine":
            key, _spec = resolve_routine(text, ctx.config.routines_path)
            if key is None:
                return (False, "")
            res = execute_routine(key, ctx)
            return (True, str(res.get("summary") or f"{key.capitalize()} mode ready."))

        if intent in ("create_file", "create_folder"):
            if re.search(r"\b(?:with|containing|that\s+(?:prints|writes|has|contains))\b", low):
                return (False, "")
            kind = "folder" if intent == "create_folder" else "file"
            name, directory, is_generic_another = self._extract_create_fs_slots(text, kind)
            if is_generic_another:
                if not getattr(ctx, "last_file_dir", None):
                    return (False, "")
                kind = getattr(ctx, "last_file_kind", None) or "file"
                default_dir = Path(ctx.last_file_dir)
            else:
                default_dir = Path(ctx.last_file_dir) if getattr(ctx, "last_file_dir", None) else None

            if kind == "folder":
                res = create_local_folder(
                    name=name,
                    directory=directory,
                    default_dir=default_dir,
                )
                if res.get("directory") and (res.get("created") or res.get("already_exists")):
                    ctx.last_file_dir = str(res["directory"])
                    ctx.last_file_kind = "folder"
                if res.get("already_exists"):
                    where = Path(res["directory"]).name
                    return (True, f"Folder '{res['name']}' already exists in {where}.")
                if not res.get("created"):
                    return (True, str(res.get("error") or "I couldn't create that folder."))
                where = Path(res["directory"]).name
                return (True, f"Created folder '{res['name']}' in {where}.")

            res = create_local_file(
                filename=name,
                directory=directory,
                default_dir=default_dir,
            )
            if res.get("created") and res.get("directory"):
                ctx.last_file_dir = str(res["directory"])
                ctx.last_file_kind = "file"
                where = Path(res["directory"]).name
                return (True, f"Created '{res['filename']}' in {where}.")
            return (True, str(res.get("error") or "I couldn't create that file."))

        return (False, "")
