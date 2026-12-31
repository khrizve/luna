"""Multi-turn Gemini agent with tool calling and fast-path local commands."""

from __future__ import annotations

import datetime
import json
import logging
import platform
import re
import subprocess
import time
from typing import Any, Callable

import requests

from luna_core.brain.local_nlu import LocalIntentEngine, normalize_human_command
from luna_core.brain.registry import ToolRegistry
from luna_core.brain.speech_format import extract_emotion_tag, prepare_speech_text
from luna_core.context import AppContext
from luna_core.tools import face as face_tools
from luna_core.tools import media as media_tools
from luna_core.tools import system as system_tools
from luna_core.tools.apps import WEBSITE_NAMES

GEMINI_CHAT_SYSTEM_PROMPT = (
    "You are Luna, a friendly, capable, and warm desktop AI assistant. "
    "Use available tools whenever they help answer the user's request or take action "
    "(tasks, reminders, memories, launching apps, weather, jokes, web search, opening sites, "
    "live web via search_live_web/fetch_webpage/summarize_youtube, playing videos, time/date, "
    "internet check, face identification, vision via capture_screen/capture_webcam/inspect_image_file, "
    "PC controls via control_volume/control_media/control_brightness/read_clipboard/write_clipboard/get_system_stats, "
    "local files via search_files/read_text_file/write_note/create_file/create_folder, briefings/context via "
    "daily_briefing/get_active_context, routines via run_routine/list_routines/save_routine, "
    "and confirmation-gated run_shell). "
    "You may call multiple tools in a single turn when the user asks for several things. "
    "Proactively save lasting facts or preferences about the user with save_memory, "
    "but do not duplicate facts already listed in memory. "
    "You may use clean Markdown (short lists, bold text, links, and fenced code blocks) "
    "for coding help, explanations, and plans. Keep simple conversational replies concise. "
    "Optionally begin your reply with a single mood tag ([happy], [excited], [thinking], "
    "[surprised], [calm], [playful], [shy], or [sad]) to animate your avatar."
)

GEMINI_VOICE_SYSTEM_PROMPT = (
    "You are Luna, a friendly and concise voice assistant. "
    "Use available tools whenever they help answer the user's request or perform actions "
    "(tasks, reminders, memories, weather, jokes, apps, web/YouTube, video, time/date, face ID, "
    "vision, volume/media/brightness, clipboard, system stats, local files/notes, "
    "briefings/active context, workspace routines, create_file/create_folder, and confirmation-gated run_shell). "
    "You may call multiple tools in a single turn when needed. "
    "Proactively save lasting facts or preferences with save_memory without duplicating known ones. "
    "Reply in 1-3 short spoken sentences suitable for text-to-speech. "
    "No markdown, no lists, no code blocks, no special characters. "
    "Voice transcripts may occasionally contain small typos or clipped words — infer the obvious intent naturally or ask a brief clarifying question. "
    "Optionally begin your reply with a single mood tag ([happy], [excited], [thinking], "
    "[surprised], [calm], [playful], [shy], or [sad]) to animate your avatar."
)

_LOCAL_TIME_RE = re.compile(
    r"^(?:(?:what(?:'s| is)?|tell me) (?:the )?(?:current )?time(?: is it)?(?: right now)?|"
    r"do you have the time|"
    r"(?:current )?time(?: right now)?)[?.!]*$"
)
_LOCAL_DATE_RE = re.compile(
    r"^(?:(?:what(?:'s| is)?|tell me) (?:today'?s )?(?:the )?(?:current )?date(?: is it)?|"
    r"what day is (?:today|it)|"
    r"today'?s date)[?.!]*$"
)
_LOCAL_JOKE_RE = re.compile(
    r"^(?:tell me a joke|joke|make me laugh|say something funny|got a joke|another joke)[?.!]*$"
)
_INFO_QUESTION_RE = re.compile(r"^(?:what|why|how|when|where|who|explain|tell me about)\b")
_POWER_SHUTDOWN_RE = re.compile(
    r"^(?:shut ?down|power off|turn off)(?: (?:the |my )?(?:pc|laptop|computer|system|machine))?[?.!]*$"
)
_POWER_RESTART_RE = re.compile(
    r"^(?:restart|reboot)(?: (?:the |my )?(?:pc|laptop|computer|system|machine))?[?.!]*$"
)
_POWER_SLEEP_RE = re.compile(
    r"^(?:(?:put |make )?(?:the |my )?(?:pc|laptop|computer|system|machine) (?:to )?sleep|"
    r"(?:laptop|pc|computer|system) sleep|"
    r"(?:sleep|suspend|hibernate)(?: (?:the |my )?(?:pc|laptop|computer|system|machine))?)[?.!]*$"
)
_STOP_LISTENING_PHRASES: tuple[str, ...] = (
    "stop listening",
    "pause listening",
    "that's all",
    "thats all",
    "that will be all",
    "go to sleep",
    "you can sleep now",
    "sleep now",
    "never mind",
    "nevermind",
)
_GOODBYE_RE = re.compile(
    r"^(?:good ?bye|bye(?: bye)?|see (?:you|ya)(?: later)?|good ?night|exit|quit)[?.!]*$"
)
_IDENTITY_RE = re.compile(
    r"^(?:who are you|what(?:'s| is) your name|introduce yourself|tell me who you are)[?.!]*$"
)
_CONFIRM_YES_RE = re.compile(
    r"\b(?:yes|yeah|yep|sure|confirm|do it|run it|proceed|go ahead|ok|okay)\b"
)
_CONFIRM_NO_RE = re.compile(
    r"\b(?:no|nope|nah|cancel|abort|stop|never ?mind|don'?t)\b"
)
_CONFIRM_TTL_SECONDS = 60.0

MAX_TOOL_ROUNDS = 5

_SLOW_TOOL_CUES: dict[str, str] = {
    "search_live_web": "Checking the web.",
    "fetch_webpage": "Reading that page.",
    "summarize_youtube": "Scanning the video.",
    "capture_screen": "Taking a quick look.",
    "capture_webcam": "Taking a quick look.",
}


class _OllamaUnreachable(Exception):
    """Raised internally when the local Ollama daemon cannot be reached."""


def list_ollama_models(base_url: str, timeout: float = 2.5) -> tuple[bool, list[str]]:
    """Query Ollama /api/tags and return (is_running, sorted_model_names)."""
    url = str(base_url or "http://localhost:11434").rstrip("/") + "/api/tags"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return (False, [])
        data = resp.json()
        models = [
            str(m.get("name", "")).strip()
            for m in (data.get("models") or [])
            if isinstance(m, dict) and m.get("name")
        ]
        return (True, sorted(models))
    except Exception:
        return (False, [])


class LunaAgent:
    """Routes commands through fast local paths or multi-turn Gemini tool-calling."""

    def __init__(self, ctx: AppContext, registry: ToolRegistry) -> None:
        self.ctx = ctx
        self.registry = registry
        self._pending_confirmation: dict[str, Any] | None = None
        self.local_nlu = LocalIntentEngine(ctx.config.local_intents_path)

    @property
    def pending_system_action(self) -> str | None:
        if self._pending_confirmation and self._pending_confirmation.get("kind") == "power":
            return self._pending_confirmation.get("action")
        return None

    @property
    def pending_confirmation(self) -> dict[str, Any] | None:
        if self._pending_confirmation is None:
            return None
        return dict(self._pending_confirmation)

    # ---------------- speak convenience ----------------
    def _record_voice_chat(self, role: str, text: str) -> None:
        clean = str(text or "").strip()
        if not clean:
            return
        chat_store = getattr(self.ctx.stores, "chat", None)
        if chat_store is None:
            return
        try:
            recent = chat_store.recent(1)
            if (
                recent
                and recent[-1].get("role") == role
                and str(recent[-1].get("text", "")).strip() == clean
            ):
                return
            chat_store.append(role, clean)
        except Exception as e:
            logging.debug(f"Failed recording voice chat history: {e}")

    def _speak(self, text: str, log_to_chat: bool | None = None) -> None:
        if getattr(self.ctx.interaction_ctx, "in_voice_turn", False):
            self._record_voice_chat("luna", text)
        if self.ctx.tts is not None:
            self.ctx.tts.speak(text, log_to_chat=log_to_chat)
        elif log_to_chat is not False:
            self.ctx.callbacks.append_message("luna", text)

    # ---------------- system action confirmation ----------------
    def execute_system_action(self, action: str) -> None:
        sys_p = platform.system().lower()
        if action == "shutdown":
            self._speak("Shutting down the system now.")
            subprocess.run(
                ["shutdown", "/s", "/f", "/t", "5"]
                if sys_p == "windows"
                else ["shutdown", "-h", "now"]
            )
        elif action == "restart":
            self._speak("Restarting the system now.")
            subprocess.run(
                ["shutdown", "/r", "/f", "/t", "5"] if sys_p == "windows" else ["reboot"]
            )
        elif action == "sleep":
            self._speak("Putting the system to sleep.")
            try:
                if sys_p == "windows":
                    subprocess.run(
                        ["rundll32", "powrprof.dll,SetSuspendState", "Sleep"], check=True
                    )
                elif sys_p == "linux":
                    try:
                        subprocess.run(["systemctl", "suspend"], check=True)
                    except subprocess.CalledProcessError:
                        subprocess.run(["pm-suspend"], check=True)
                elif sys_p == "darwin":
                    subprocess.run(["pmset", "sleepnow"])
            except subprocess.CalledProcessError:
                self._speak("Could not execute sleep command. Check system privileges.")

    def request_system_action(self, action: str, speak_prompt: bool = True) -> None:
        cb = self.ctx.callbacks
        cb.set_mode("confirm")
        cb.set_status("✦ Confirm? ✦")
        now_m = time.monotonic()
        if action == "shutdown":
            self._pending_confirmation = {
                "kind": "power",
                "action": "shutdown",
                "created_at": now_m,
            }
            msg = "Are you sure you want to shut down? Say 'yes' to confirm or 'cancel' to abort."
        elif action == "restart":
            self._pending_confirmation = {
                "kind": "power",
                "action": "restart",
                "created_at": now_m,
            }
            msg = "Are you sure you want to restart? Say 'yes' to confirm or 'cancel' to abort."
        elif action == "sleep":
            self._pending_confirmation = {
                "kind": "power",
                "action": "sleep",
                "created_at": now_m,
            }
            msg = "Are you sure you want to sleep the system? Say 'yes' to confirm or 'cancel' to abort."
        else:
            self._pending_confirmation = None
            msg = "I don't recognise that system command."
        if speak_prompt:
            self._speak(msg)
            if self._pending_confirmation is not None:
                cb.set_mode("confirm")
                cb.set_status("✦ Confirm? Say 'yes' or 'cancel' ✦")

    def perform_system_action(self, command: str) -> None:
        if "shutdown" in command:
            self.request_system_action("shutdown")
        elif "restart" in command:
            self.request_system_action("restart")
        elif "sleep" in command or "hibernate" in command:
            self.request_system_action("sleep")
        else:
            self.request_system_action("")

    @staticmethod
    def _format_confirmed_tool_result(name: str, res: dict[str, Any]) -> str:
        if not res.get("ok"):
            return f"Failed to run {name}: {res.get('error', 'unknown error')}"
        payload = res.get("result")
        if name == "run_shell" and isinstance(payload, dict):
            rc = payload.get("returncode", -1)
            out = str(payload.get("stdout", "")).strip()
            err = str(payload.get("stderr", "")).strip()
            parts = [f"Command finished with exit code {rc}."]
            if out:
                parts.append(f"```\n{out}\n```")
            if err:
                parts.append(f"stderr:\n```\n{err}\n```")
            return "\n".join(parts)
        return f"Done running {name}: {payload}"

    def handle_confirmation(self, response: str) -> bool:
        if self._pending_confirmation is None:
            return False
        low = response.lower()
        if _CONFIRM_YES_RE.search(low):
            pending = self._pending_confirmation
            self._pending_confirmation = None
            if pending.get("kind") == "power":
                self.execute_system_action(str(pending.get("action", "")))
            elif pending.get("kind") == "tool":
                tname = str(pending.get("name", ""))
                targs = pending.get("args") or {}
                self.ctx.callbacks.set_mode("executing")
                self.ctx.callbacks.set_status(f"✦ Running {tname}… ✦")
                res = self.registry.execute(tname, targs)
                summary = self._format_confirmed_tool_result(tname, res)
                from_voice = not getattr(self.ctx.interaction_ctx, "log_to_chat", True)
                self._respond(summary, from_voice=from_voice)
            return True
        if _CONFIRM_NO_RE.search(low):
            kind = self._pending_confirmation.get("kind")
            self._pending_confirmation = None
            self._speak("System action cancelled." if kind == "power" else "Action cancelled.")
            return True
        return False

    def _await_voice_confirmation(self) -> None:
        """Immediately listen for yes/no (up to 2 attempts) after requesting confirmation by voice."""
        voice = self.ctx.voice
        cb = self.ctx.callbacks
        if voice is None or self._pending_confirmation is None:
            return
        for attempt in range(2):
            if self._pending_confirmation is None:
                return
            cb.set_mode("confirm")
            cb.set_status("✦ Confirm? Say 'yes' or 'cancel' ✦")
            heard = voice.listen_confirmation(timeout=8)
            if heard and self.handle_confirmation(heard):
                return
            if attempt == 0 and self._pending_confirmation is not None:
                self._speak("Please say yes to confirm or cancel to abort.")
        if self._pending_confirmation is not None:
            self._pending_confirmation = None
            self._speak("No confirmation heard. Action cancelled.")
            cb.set_mode("idle")
            cb.set_status("✦ Idle ✦")

    def _build_trait_guidance(self) -> str:
        humor = int(self.ctx.config.humor_level)
        directness = int(self.ctx.config.directness_level)
        if humor <= 25:
            humor_line = "Keep your tone strictly serious, calm, and focused — avoid jokes."
        elif humor <= 65:
            humor_line = "Keep a warm, subtly witty, effortless tone — light humor only when it fits naturally."
        else:
            humor_line = "Use sharp, dry, playful wit woven naturally into Luna's mystical voice — never forced."

        if directness <= 35:
            dir_line = "Be gentle, diplomatic, and encouraging when giving feedback."
        elif directness <= 70:
            dir_line = "Be clear, balanced, and honest without being harsh."
        else:
            dir_line = "Be candid, direct, and zero-fluff — lead with the answer immediately."

        return (
            f"Style rules:\n"
            f"- Avoid robotic filler like 'Sure, I'd be happy to help!' or 'Certainly!'.\n"
            f"- Humor ({humor}%): {humor_line}\n"
            f"- Directness ({directness}%): {dir_line}"
        )

    # ---------------- Gemini multi-turn & tool calling ----------------
    def _build_system_prompt(self, from_voice: bool = False) -> str:
        base_prompt = GEMINI_VOICE_SYSTEM_PROMPT if from_voice else GEMINI_CHAT_SYSTEM_PROMPT
        now = datetime.datetime.now().strftime("%A, %B %d, %Y %I:%M %p")
        pending_tasks = self.ctx.stores.tasks.pending_count()
        active_reminders = self.ctx.stores.reminders.upcoming_count()
        prompt = (
            f"{base_prompt}\n\n"
            f"{self._build_trait_guidance()}\n\n"
            f"Current local date and time: {now}.\n"
            f"User's name: {self.ctx.config.user_name}.\n"
            f"Open tasks: {pending_tasks}. Active reminders: {active_reminders}."
        )
        mem_texts = self.ctx.stores.memories.recent_texts(20)
        if mem_texts:
            prompt += "\n\nKnown context about the user (from memory):\n- " + "\n- ".join(
                mem_texts
            )
        if getattr(self.ctx, "last_file_dir", None):
            last_kind = getattr(self.ctx, "last_file_kind", None) or "file"
            prompt += (
                f"\n\nLast file/folder directory used: {self.ctx.last_file_dir} "
                f"(last created: {last_kind})."
            )
        return prompt

    def _build_contents(self, question: str, max_turns: int = 20) -> list[dict[str, Any]]:
        history = self.ctx.stores.chat.recent(max_turns)
        contents: list[dict[str, Any]] = []
        for entry in history:
            role = entry.get("role")
            text = str(entry.get("text", "")).strip()
            if not text:
                continue
            if role == "user":
                gem_role = "user"
            elif role == "luna":
                gem_role = "model"
            else:
                continue

            if contents and contents[-1]["role"] == gem_role:
                contents[-1]["parts"][0]["text"] += "\n" + text
            else:
                contents.append({"role": gem_role, "parts": [{"text": text}]})

        # Gemini requires contents to begin with a user turn.
        while contents and contents[0]["role"] != "user":
            contents.pop(0)

        q_clean = question.strip()
        if contents and contents[-1]["role"] == "user":
            last_text = contents[-1]["parts"][0]["text"].strip()
            if last_text.lower() == q_clean.lower():
                return contents
            if last_text.lower().endswith(q_clean.lower()):
                return contents
            contents[-1]["parts"][0]["text"] += "\n" + q_clean
        else:
            contents.append({"role": "user", "parts": [{"text": q_clean}]})
        return contents

    def _call_gemini(
        self,
        contents: list[dict[str, Any]],
        system_prompt: str,
        tools: list[dict[str, Any]] | None = None,
        max_output_tokens: int = 2048,
        stream_sse: bool = False,
    ) -> tuple[int, Any]:
        model = self.ctx.config.gemini_model
        payload: dict[str, Any] = {
            "contents": contents,
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "generationConfig": {"maxOutputTokens": max_output_tokens},
        }
        if tools:
            payload["tools"] = tools
        if stream_sse:
            resp = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent",
                params={"key": self.ctx.config.gemini_api_key, "alt": "sse"},
                headers={"content-type": "application/json"},
                json=payload,
                timeout=20,
                stream=True,
            )
            return resp.status_code, resp
        resp = requests.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            params={"key": self.ctx.config.gemini_api_key},
            headers={"content-type": "application/json"},
            json=payload,
            timeout=15,
        )
        return resp.status_code, resp.json()

    @staticmethod
    def _read_gemini_response(
        resp_or_data: Any,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        if isinstance(resp_or_data, dict):
            return resp_or_data
        headers = getattr(resp_or_data, "headers", None) or {}
        ctype = str(headers.get("Content-Type", "")).lower()
        if "event-stream" not in ctype or not hasattr(resp_or_data, "iter_lines"):
            return resp_or_data.json()

        merged_parts: list[dict[str, Any]] = []
        text_buf: list[str] = []
        saw_fn_call = False
        last_error: dict[str, Any] | None = None

        for raw_line in resp_or_data.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = (
                raw_line.decode("utf-8", errors="replace")
                if isinstance(raw_line, bytes)
                else str(raw_line)
            ).strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if not body or body == "[DONE]":
                continue
            try:
                chunk = json.loads(body)
            except json.JSONDecodeError:
                continue
            if chunk.get("error"):
                last_error = chunk["error"]
                continue
            candidates = chunk.get("candidates") or []
            if not candidates:
                continue
            parts = candidates[0].get("content", {}).get("parts") or []
            for p in parts:
                if "functionCall" in p:
                    saw_fn_call = True
                    merged_parts.append(p)
                elif "text" in p and not p.get("thought"):
                    piece = str(p["text"])
                    text_buf.append(piece)
                    if on_token is not None and not saw_fn_call and piece:
                        on_token(piece)
                else:
                    merged_parts.append(p)

        if last_error is not None and not merged_parts and not text_buf:
            return {"error": last_error}
        if text_buf:
            merged_parts.append({"text": "".join(text_buf)})
        return {"candidates": [{"content": {"role": "model", "parts": merged_parts}}]}

    @staticmethod
    def _format_gemini_error(error: dict[str, Any]) -> str:
        logging.error(f"Gemini API error: {error}")
        code = error.get("code")
        if code == 429:
            return "I've hit my free-tier request limit for now — please try again in a minute."
        if code in (400, 403):
            return (
                "My Gemini API key appears invalid or unauthorized — "
                "please check it on the Settings page."
            )
        if code == 404:
            return "The configured Gemini model is currently unavailable."
        return "I couldn't generate a response right now."

    def ask_gemini(
        self,
        question: str,
        from_voice: bool = False,
        images: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Send a multi-turn (optionally multimodal + streaming) request to Gemini with tools."""
        if not self.ctx.config.gemini_api_key:
            return (
                "I'm not sure how to help with that yet. "
                "You can add a Gemini API key on the Settings page."
            )

        system_prompt = self._build_system_prompt(from_voice=from_voice)
        contents = self._build_contents(question, max_turns=20)
        if images and contents and contents[-1]["role"] == "user":
            for img in images:
                contents[-1]["parts"].append(
                    {
                        "inlineData": {
                            "mimeType": img["mime_type"],
                            "data": img["data"],
                        }
                    }
                )
        tools = self.registry.to_gemini_declarations()
        use_tools = bool(tools)
        max_tokens = 140 if from_voice else self.ctx.config.max_output_tokens
        cb = self.ctx.callbacks
        cue_spoken = False

        try:
            for _round in range(MAX_TOOL_ROUNDS):
                status_code, raw_resp = self._call_gemini(
                    contents,
                    system_prompt,
                    tools=tools if use_tools else None,
                    max_output_tokens=max_tokens,
                    stream_sse=(on_token is not None),
                )
                # Compatibility fallback if a model rejects tool declarations with HTTP 400.
                if status_code == 400 and use_tools:
                    logging.warning("Gemini rejected tool declarations (HTTP 400); retrying without tools.")
                    use_tools = False
                    status_code, raw_resp = self._call_gemini(
                        contents,
                        system_prompt,
                        tools=None,
                        max_output_tokens=max_tokens,
                        stream_sse=(on_token is not None),
                    )

                data = self._read_gemini_response(raw_resp, on_token=on_token)
                if data.get("error"):
                    return self._format_gemini_error(data["error"])

                candidates = data.get("candidates", [])
                if not candidates:
                    return "I couldn't generate a response right now."

                parts = candidates[0].get("content", {}).get("parts", [])
                function_calls = [p["functionCall"] for p in parts if "functionCall" in p]
                if not function_calls:
                    for part in parts:
                        if "text" in part and not part.get("thought"):
                            return str(part["text"]).strip()
                    return "I couldn't generate a response right now."

                contents.append({"role": "model", "parts": parts})
                response_parts: list[dict[str, Any]] = []
                inline_images: list[dict[str, Any]] = []
                for fc in function_calls:
                    name = fc.get("name", "")
                    args = fc.get("args") or {}
                    cb.set_status(f"✦ Running {name}… ✦")
                    if from_voice and not cue_spoken and name in _SLOW_TOOL_CUES and self.ctx.tts is not None:
                        cue_spoken = True
                        self.ctx.tts.speak_cue(_SLOW_TOOL_CUES[name])
                    spec = self.registry.get(name)
                    if spec is not None and spec.permission == "confirm":
                        action = str(args.get("action", "")).lower()
                        if name == "power_action" and action in ("shutdown", "restart", "sleep"):
                            self.request_system_action(action, speak_prompt=False)
                            msg = (
                                f"Action '{name}' requires user confirmation. "
                                "Ask the user to say 'yes' to confirm or 'cancel' to abort."
                            )
                        else:
                            self._pending_confirmation = {
                                "kind": "tool",
                                "name": name,
                                "args": dict(args),
                                "created_at": time.monotonic(),
                            }
                            cb.set_mode("confirm")
                            cb.set_status("✦ Confirm? ✦")
                            msg = (
                                f"Action '{name}' with args {args} requires user confirmation. "
                                "Ask the user to say 'yes' to confirm or 'cancel' to abort."
                            )
                        result: dict[str, Any] = {
                            "ok": False,
                            "needs_confirmation": True,
                            "message": msg,
                        }
                    else:
                        result = self.registry.execute(name, args)
                        if (
                            result.get("ok")
                            and isinstance(result.get("result"), dict)
                            and "_inline_images" in result["result"]
                        ):
                            clean_result = dict(result["result"])
                            imgs = clean_result.pop("_inline_images")
                            if isinstance(imgs, list):
                                inline_images.extend(imgs)
                            result = {"ok": True, "result": clean_result}
                    response_parts.append(
                        {"functionResponse": {"name": name, "response": result}}
                    )
                for img in inline_images:
                    response_parts.append(
                        {
                            "inlineData": {
                                "mimeType": img["mime_type"],
                                "data": img["data"],
                            }
                        }
                    )
                contents.append({"role": "user", "parts": response_parts})

            return "I ran into too many steps trying to complete that. Could you try rephrasing?"
        except Exception as e:
            logging.error(f"Gemini API error: {e}")
            return "I had trouble reaching the AI service. Please check your connection."

    def _build_ollama_messages(
        self,
        question: str,
        system_prompt: str,
        images: list[dict[str, Any]] | None = None,
        max_turns: int = 20,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        contents = self._build_contents(question, max_turns=max_turns)
        for idx, turn in enumerate(contents):
            role = "assistant" if turn["role"] == "model" else "user"
            text = "\n".join(p.get("text", "") for p in turn.get("parts", []) if "text" in p).strip()
            msg: dict[str, Any] = {"role": role, "content": text}
            if idx == len(contents) - 1 and role == "user" and images:
                msg["images"] = [img["data"] for img in images if img.get("data")]
            messages.append(msg)
        return messages

    @staticmethod
    def _read_ollama_response(
        resp: Any,
        status_cb: Any,
        on_token: Callable[[str], None] | None = None,
    ) -> dict[str, Any]:
        """Support both NDJSON streaming responses and single JSON payloads (for mocks)."""
        headers = getattr(resp, "headers", None) or {}
        ctype = str(headers.get("Content-Type", "")).lower()
        is_stream = "ndjson" in ctype or "event-stream" in ctype
        if not is_stream or not hasattr(resp, "iter_lines"):
            return resp.json()

        content_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        role = "assistant"
        notified = False
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else str(raw_line)
            line = line.strip()
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            msg = chunk.get("message") or {}
            if msg.get("role"):
                role = str(msg["role"])
            tcs = msg.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                tool_calls.extend(tcs)
            piece = msg.get("content")
            if piece:
                text_piece = str(piece)
                content_parts.append(text_piece)
                if on_token is not None and not tool_calls:
                    on_token(text_piece)
                if not notified:
                    status_cb("✦ Generating… ✦")
                    notified = True
            if chunk.get("done"):
                break
        result_msg: dict[str, Any] = {"role": role, "content": "".join(content_parts)}
        if tool_calls:
            result_msg["tool_calls"] = tool_calls
        return {"message": result_msg}

    def ask_ollama(
        self,
        question: str,
        from_voice: bool = False,
        images: list[dict[str, Any]] | None = None,
        _raise_on_unreachable: bool = False,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Send a multi-turn (optionally multimodal + streaming) request to local Ollama."""
        base_url = self.ctx.config.ollama_base_url.rstrip("/")
        text_model = self.ctx.config.ollama_model
        vision_model = self.ctx.config.ollama_vision_model or text_model
        active_model = vision_model if images else text_model
        system_prompt = self._build_system_prompt(from_voice=from_voice)
        messages = self._build_ollama_messages(question, system_prompt, images=images, max_turns=20)
        tools = self.registry.to_openai_tools()
        use_tools = bool(tools)
        max_tokens = 140 if from_voice else self.ctx.config.max_output_tokens
        cb = self.ctx.callbacks
        cue_spoken = False

        try:
            for _round in range(MAX_TOOL_ROUNDS):
                payload: dict[str, Any] = {
                    "model": active_model,
                    "messages": messages,
                    "stream": True,
                    "keep_alive": "15m",
                    "options": {"num_predict": max_tokens},
                }
                if use_tools:
                    payload["tools"] = tools

                resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=60, stream=True)
                if resp.status_code == 400 and use_tools:
                    logging.warning("Ollama rejected tools (HTTP 400); retrying without tools.")
                    use_tools = False
                    payload.pop("tools", None)
                    resp = requests.post(f"{base_url}/api/chat", json=payload, timeout=60, stream=True)

                if resp.status_code >= 400:
                    return f"Ollama returned HTTP {resp.status_code}. Check that model '{active_model}' is pulled."

                data = self._read_ollama_response(resp, cb.set_status, on_token=on_token)
                message = data.get("message") or {}
                tool_calls = message.get("tool_calls") or []
                if not tool_calls:
                    content = str(message.get("content") or "").strip()
                    return content or "I couldn't generate a response right now."

                messages.append(message)
                captured_images: list[str] = []
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, str):
                        try:
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        except json.JSONDecodeError:
                            args = {}
                    elif isinstance(raw_args, dict):
                        args = dict(raw_args)
                    else:
                        args = {}

                    cb.set_status(f"✦ Running {name}… ✦")
                    if from_voice and not cue_spoken and name in _SLOW_TOOL_CUES and self.ctx.tts is not None:
                        cue_spoken = True
                        self.ctx.tts.speak_cue(_SLOW_TOOL_CUES[name])
                    spec = self.registry.get(name)
                    if spec is not None and spec.permission == "confirm":
                        action = str(args.get("action", "")).lower()
                        if name == "power_action" and action in ("shutdown", "restart", "sleep"):
                            self.request_system_action(action, speak_prompt=False)
                            msg = (
                                f"Action '{name}' requires user confirmation. "
                                "Ask the user to say 'yes' to confirm or 'cancel' to abort."
                            )
                        else:
                            self._pending_confirmation = {
                                "kind": "tool",
                                "name": name,
                                "args": dict(args),
                                "created_at": time.monotonic(),
                            }
                            cb.set_mode("confirm")
                            cb.set_status("✦ Confirm? ✦")
                            msg = (
                                f"Action '{name}' with args {args} requires user confirmation. "
                                "Ask the user to say 'yes' to confirm or 'cancel' to abort."
                            )
                        result: dict[str, Any] = {
                            "ok": False,
                            "needs_confirmation": True,
                            "message": msg,
                        }
                    else:
                        result = self.registry.execute(name, args)
                        if (
                            result.get("ok")
                            and isinstance(result.get("result"), dict)
                            and "_inline_images" in result["result"]
                        ):
                            clean_result = dict(result["result"])
                            imgs = clean_result.pop("_inline_images")
                            if isinstance(imgs, list):
                                captured_images.extend(
                                    img["data"] for img in imgs if isinstance(img, dict) and img.get("data")
                                )
                            result = {"ok": True, "result": clean_result}
                    messages.append({"role": "tool", "content": json.dumps(result)})

                if captured_images:
                    active_model = vision_model
                    messages.append(
                        {
                            "role": "user",
                            "content": "Analyze the captured image to answer my previous request.",
                            "images": captured_images,
                        }
                    )

            return "I ran into too many steps trying to complete that. Could you try rephrasing?"
        except requests.exceptions.ConnectionError as e:
            if _raise_on_unreachable:
                raise _OllamaUnreachable(str(e)) from e
            return f"Could not reach Ollama at {base_url}. Make sure Ollama is running."
        except Exception as e:
            logging.error(f"Ollama API error: {e}")
            return "I had trouble reaching the local Ollama service."

    def ask_llm(
        self,
        question: str,
        from_voice: bool = False,
        images: list[dict[str, Any]] | None = None,
        on_token: Callable[[str], None] | None = None,
    ) -> str:
        """Route LLM call to configured provider (with optional Gemini backup for Ollama)."""
        if self.ctx.config.llm_provider == "ollama":
            can_fallback = bool(
                self.ctx.config.fallback_to_gemini and self.ctx.config.gemini_api_key
            )
            try:
                return self.ask_ollama(
                    question,
                    from_voice=from_voice,
                    images=images,
                    _raise_on_unreachable=can_fallback,
                    on_token=on_token,
                )
            except _OllamaUnreachable:
                logging.warning("Ollama unreachable; falling back to Gemini backup.")
                self.ctx.callbacks.set_status("✦ Ollama offline — using Gemini backup ✦")
                return self.ask_gemini(
                    question, from_voice=from_voice, images=images, on_token=on_token
                )
        return self.ask_gemini(question, from_voice=from_voice, images=images, on_token=on_token)

    def _run_llm_with_streaming(
        self,
        prompt: str,
        from_voice: bool,
        images: list[dict[str, Any]] | None = None,
    ) -> None:
        tts = self.ctx.tts
        should_speak = (
            tts is not None
            and getattr(tts, "ready", False)
            and hasattr(tts, "start_stream")
            and (from_voice or self.ctx.config.speak_chat_replies)
        )
        if not should_speak:
            reply = self.ask_llm(prompt, from_voice=from_voice, images=images)
            self._respond(reply, from_voice=from_voice)
            return

        stream = tts.start_stream(
            on_emotion=self.ctx.callbacks.trigger_live2d_emotion,
            spoken_max_chars=360,
        )
        try:
            reply = self.ask_llm(
                prompt,
                from_voice=from_voice,
                images=images,
                on_token=stream.push_text,
            )
            emotion, clean_text = extract_emotion_tag(reply)
            if emotion and not stream.emotion_fired:
                self.ctx.callbacks.trigger_live2d_emotion(emotion)
            if not from_voice:
                self.ctx.callbacks.append_message("luna", clean_text)
            else:
                self._record_voice_chat("luna", clean_text)
            stream.finish()
            if not stream.has_spoken and clean_text:
                spoken = clean_text if from_voice else prepare_speech_text(clean_text)
                if spoken:
                    tts.speak(spoken, log_to_chat=False)
            if self._pending_confirmation is not None:
                self.ctx.callbacks.set_mode("confirm")
                self.ctx.callbacks.set_status("✦ Confirm? Say 'yes' or 'cancel' ✦")
        except Exception:
            stream.cancel()
            raise

    def _ai_configured(self) -> bool:
        return self.ctx.config.llm_provider == "ollama" or bool(self.ctx.config.gemini_api_key)

    def _respond(self, display_text: str, from_voice: bool) -> None:
        """Extract optional mood tag, animate avatar, and separate chat display from TTS."""
        emotion, clean_text = extract_emotion_tag(display_text)
        if emotion:
            self.ctx.callbacks.trigger_live2d_emotion(emotion)
        if from_voice:
            self._speak(clean_text, log_to_chat=False)
            if self._pending_confirmation is not None:
                self.ctx.callbacks.set_mode("confirm")
                self.ctx.callbacks.set_status("✦ Confirm? Say 'yes' or 'cancel' ✦")
            return
        self.ctx.callbacks.append_message("luna", clean_text)
        if self.ctx.config.speak_chat_replies and self.ctx.tts is not None:
            spoken = prepare_speech_text(clean_text)
            if spoken:
                self.ctx.tts.speak(spoken, log_to_chat=False)
        if self._pending_confirmation is not None:
            self.ctx.callbacks.set_mode("confirm")
            self.ctx.callbacks.set_status("✦ Confirm? Say 'yes' or 'cancel' ✦")

    # ---------------- main command entry point ----------------
    @staticmethod
    def _extract_weather_city(command: str) -> str:
        m = re.search(
            r"\bweather(?:\s+like)?\s+(?:in|for|at|of)\s+(.+)$",
            command.strip(),
            flags=re.IGNORECASE,
        )
        if m:
            return m.group(1).strip(" ?.!")
        return ""

    @staticmethod
    def _detect_power_action(norm_cmd: str) -> str | None:
        cleaned = norm_cmd.strip(" ?.!")
        if not cleaned or _INFO_QUESTION_RE.match(cleaned):
            return None
        if _POWER_SHUTDOWN_RE.match(cleaned):
            return "shutdown"
        if _POWER_RESTART_RE.match(cleaned):
            return "restart"
        if _POWER_SLEEP_RE.match(cleaned):
            return "sleep"
        return None

    @staticmethod
    def _is_stop_listening(norm_cmd: str) -> bool:
        cleaned = norm_cmd.strip(" ?.!")
        if not cleaned or len(cleaned.split()) > 6:
            return False
        return any(p in cleaned for p in _STOP_LISTENING_PHRASES)

    @staticmethod
    def _is_goodbye(norm_cmd: str) -> bool:
        cleaned = norm_cmd.strip(" ?.!")
        if not cleaned or len(cleaned.split()) > 5:
            return False
        return bool(_GOODBYE_RE.match(cleaned))

    @staticmethod
    def _is_identity_query(norm_cmd: str) -> bool:
        cleaned = norm_cmd.strip(" ?.!")
        if not cleaned or len(cleaned.split()) > 7:
            return False
        return bool(_IDENTITY_RE.match(cleaned))

    @staticmethod
    def _extract_website_open(norm_cmd: str) -> str | None:
        m = re.match(
            r"^(?:open(?:\s+up)?|go\s+to|launch)\s+(?:the\s+)?(.+?)[?.!]*$",
            norm_cmd.strip(),
            flags=re.IGNORECASE,
        )
        if not m:
            return None
        target = m.group(1).strip().lower()
        if target in WEBSITE_NAMES or re.match(r"^[a-z0-9-]+(?:\.[a-z0-9-]+)+$", target):
            return target
        return None

    @staticmethod
    def _is_explicit_website_open(cmd: str) -> bool:
        return LunaAgent._extract_website_open(cmd) is not None

    def handle_input(
        self,
        command: str,
        from_voice: bool = False,
        images: list[dict[str, Any]] | None = None,
    ) -> bool:
        """Handle a text, voice, or multimodal command. Returns False if assistant should stop."""
        if not command and not images:
            return True

        raw_text = str(command or "").strip()
        cmd = raw_text.lower()
        norm_text = normalize_human_command(raw_text)
        norm_cmd = norm_text.lower()
        prev_log = getattr(self.ctx.interaction_ctx, "log_to_chat", False)
        prev_voice_turn = getattr(self.ctx.interaction_ctx, "in_voice_turn", False)
        self.ctx.interaction_ctx.log_to_chat = not from_voice
        self.ctx.interaction_ctx.in_voice_turn = bool(from_voice)
        cb = self.ctx.callbacks
        try:
            if from_voice and raw_text:
                self._record_voice_chat("user", raw_text)
            # Auto-expire stale confirmations (>60s old)
            if self._pending_confirmation is not None:
                created_at = self._pending_confirmation.get("created_at")
                if created_at is not None and (time.monotonic() - float(created_at)) > _CONFIRM_TTL_SECONDS:
                    self._pending_confirmation = None

            had_pending_before = self._pending_confirmation is not None

            if images:
                cb.set_mode("executing")
                cb.set_status("✦ Analyzing image… ✦")
                prompt = raw_text or "What do you see in this image?"
                self._run_llm_with_streaming(prompt, from_voice=from_voice, images=images)
                return True

            if self._pending_confirmation is not None:
                if self.handle_confirmation(cmd):
                    return True

            power_action = self._detect_power_action(norm_cmd)
            website_target = self._extract_website_open(norm_cmd)

            if self._is_identity_query(norm_cmd):
                self._speak(
                    "I'm Luna, your mystical virtual assistant! "
                    "I can tell you the time, date, weather, play videos, browse the web, "
                    "recognise faces, remember things about you, manage tasks and reminders, "
                    "and answer almost any question thanks to my AI brain. How can I help you today?"
                )
            elif any(p in norm_cmd for p in ("who am i", "do you know me", "recognise me", "recognize me")):
                face_tools.handle_who_am_i(self.ctx)
            elif any(p in norm_cmd for p in ("remember my face", "learn my face", "save my face")):
                face_tools.handle_learn_face(self.ctx)
            elif "forget me" in norm_cmd or "forget my face" in norm_cmd:
                face_tools.handle_forget_face(self.ctx)
            elif self._is_stop_listening(norm_cmd):
                self._speak("Okay, just say my name whenever you need me.")
                return False
            elif power_action is not None:
                self.request_system_action(power_action)
            elif self._is_goodbye(norm_cmd):
                self._speak("Goodbye.")
                return False
            elif _LOCAL_TIME_RE.match(norm_cmd):
                self._speak(
                    f"The current time is {datetime.datetime.now().strftime('%I:%M %p')}."
                )
            elif _LOCAL_DATE_RE.match(norm_cmd):
                self._speak(
                    f"Today's date is {datetime.date.today().strftime('%A, %B %d, %Y')}."
                )
            elif _LOCAL_JOKE_RE.match(norm_cmd):
                self._speak(f"Here's a joke: {media_tools.get_joke()}")
            elif any(
                p in norm_cmd
                for p in (
                    "am i online",
                    "check internet",
                    "internet status",
                    "is the internet working",
                    "do i have internet",
                )
            ):
                self._speak(
                    "Yes, you are online."
                    if system_tools.check_online_status()
                    else "No, you are offline."
                )
            elif website_target is not None:
                cb.set_mode("executing")
                cb.set_status("✦ Executing ✦")
                media_tools.perform_web_browsing(f"open {website_target}", speak_cb=self._speak)
            elif self.ctx.config.local_nlu_enabled:
                handled, local_reply = self.local_nlu.try_handle(raw_text, self.ctx)
                if handled:
                    self._respond(local_reply, from_voice=from_voice)
                    return True
                if not self._ai_configured() and "weather" in cmd:
                    city = self._extract_weather_city(cmd)
                    if not city and from_voice and self.ctx.voice is not None:
                        self._speak("Which city would you like the weather for?")
                        city = self.ctx.voice.listen()
                    elif not city:
                        city = self.ctx.config.home_city
                    if city:
                        cb.set_mode("executing")
                        cb.set_status("✦ Executing ✦")
                        self._speak(media_tools.fetch_weather(city, self.ctx.config.weather_api_key))
                elif not self._ai_configured() and "location" in cmd and len(cmd.split()) <= 6:
                    self._speak("Let me check your configured location.")
                    cb.set_mode("executing")
                    cb.set_status("✦ Executing ✦")
                    self._speak(
                        f"Based on your configuration, you are located in {self.ctx.config.home_city}."
                    )
                elif not self._ai_configured() and (cmd.startswith("play ") or cmd == "play"):
                    cb.set_mode("executing")
                    cb.set_status("✦ Executing ✦")
                    if "stop" in cmd:
                        self._speak(
                            "I can't stop playback once it's opened in your browser or player — "
                            "please close it there."
                        )
                    else:
                        video_name = cmd.replace("play", "", 1).strip()
                        if video_name:
                            media_tools.play_video_auto(video_name, speak_cb=self._speak)
                        else:
                            self._speak("Please specify the video name.")
                elif not self._ai_configured() and cmd.startswith(("open ", "search ")):
                    cb.set_mode("executing")
                    cb.set_status("✦ Executing ✦")
                    media_tools.perform_web_browsing(cmd, speak_cb=self._speak)
                else:
                    cb.set_mode("executing")
                    cb.set_status("✦ Thinking ✦")
                    self._run_llm_with_streaming(raw_text, from_voice=from_voice)
            elif not self._ai_configured() and "weather" in cmd:
                city = self._extract_weather_city(cmd)
                if not city and from_voice and self.ctx.voice is not None:
                    self._speak("Which city would you like the weather for?")
                    city = self.ctx.voice.listen()
                elif not city:
                    city = self.ctx.config.home_city
                if city:
                    cb.set_mode("executing")
                    cb.set_status("✦ Executing ✦")
                    self._speak(media_tools.fetch_weather(city, self.ctx.config.weather_api_key))
            elif not self._ai_configured() and "location" in cmd and len(cmd.split()) <= 6:
                self._speak("Let me check your configured location.")
                cb.set_mode("executing")
                cb.set_status("✦ Executing ✦")
                self._speak(
                    f"Based on your configuration, you are located in {self.ctx.config.home_city}."
                )
            elif not self._ai_configured() and (cmd.startswith("play ") or cmd == "play"):
                cb.set_mode("executing")
                cb.set_status("✦ Executing ✦")
                if "stop" in cmd:
                    self._speak(
                        "I can't stop playback once it's opened in your browser or player — "
                        "please close it there."
                    )
                else:
                    video_name = cmd.replace("play", "", 1).strip()
                    if video_name:
                        media_tools.play_video_auto(video_name, speak_cb=self._speak)
                    else:
                        self._speak("Please specify the video name.")
            elif not self._ai_configured() and cmd.startswith(("open ", "search ")):
                cb.set_mode("executing")
                cb.set_status("✦ Executing ✦")
                media_tools.perform_web_browsing(cmd, speak_cb=self._speak)
            else:
                cb.set_mode("executing")
                cb.set_status("✦ Thinking ✦")
                self._run_llm_with_streaming(raw_text, from_voice=from_voice)

            if from_voice and not had_pending_before and self._pending_confirmation is not None:
                self._await_voice_confirmation()

            return True
        finally:
            self.ctx.interaction_ctx.log_to_chat = prev_log
            self.ctx.interaction_ctx.in_voice_turn = prev_voice_turn
