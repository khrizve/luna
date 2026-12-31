"""One-command workspace routines (built-in presets + custom data/routines.json, Qt-free)."""

from __future__ import annotations

import datetime
import json
import logging
import os
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.config import save_json
from luna_core.context import AppContext
from luna_core.tools.apps import launch_app_by_query
from luna_core.tools.pc_control import run_brightness_action, run_volume_action

BUILTIN_ROUTINES: dict[str, dict[str, Any]] = {
    "coding": {
        "description": "Open VS Code and terminal, then summarize pending tasks.",
        "aliases": ["dev", "programming", "code"],
        "apps": ["VS Code", "terminal"],
        "report_tasks": True,
        "message": "Coding mode is ready.",
    },
    "focus": {
        "description": "Mute audio and schedule a 25-minute focus reminder.",
        "aliases": ["pomodoro", "study", "deep work"],
        "mute": True,
        "reminder_minutes": 25,
        "reminder_text": "Focus session complete — take a 5-minute break",
        "message": "Focus mode engaged. Audio is muted and I'll ping you in 25 minutes.",
    },
    "night": {
        "description": "Lower volume and brightness, then recap remaining tasks.",
        "aliases": ["chill", "wind down", "bedtime"],
        "volume": 30,
        "brightness": 35,
        "report_tasks": True,
        "message": "Night mode is set. Time to wind down.",
    },
}


def load_custom_routines(path: str) -> dict[str, dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {}
        return {str(k).strip().lower(): v for k, v in data.items() if isinstance(v, dict)}
    except Exception as e:
        logging.error(f"Failed loading custom routines from {path}: {e}")
        return {}


def save_custom_routine(path: str, name: str, spec: dict[str, Any]) -> dict[str, Any]:
    key = str(name or "").strip().lower()
    if not key:
        raise ValueError("Routine name cannot be empty.")
    existing = load_custom_routines(path)
    existing[key] = dict(spec)
    save_json(path, existing)
    return existing[key]


def resolve_routine(query: str, custom_path: str) -> tuple[str | None, dict[str, Any] | None]:
    q = str(query or "").strip().lower()
    if not q:
        return None, None
    # Strip trailing "mode" / "routine"
    for suffix in (" mode", " routine"):
        if q.endswith(suffix):
            q = q[: -len(suffix)].strip()

    custom = load_custom_routines(custom_path)
    if q in custom:
        return q, custom[q]
    for key, spec in custom.items():
        aliases = [str(a).strip().lower() for a in (spec.get("aliases") or [])]
        if q in aliases:
            return key, spec

    if q in BUILTIN_ROUTINES:
        return q, BUILTIN_ROUTINES[q]
    for key, spec in BUILTIN_ROUTINES.items():
        aliases = [str(a).strip().lower() for a in (spec.get("aliases") or [])]
        if q in aliases:
            return key, spec

    # Substring fallback for natural phrases like "start coding"
    for key in list(custom.keys()) + list(BUILTIN_ROUTINES.keys()):
        if key in q:
            return key, (custom.get(key) or BUILTIN_ROUTINES[key])
    return None, None


def list_all_routines(custom_path: str) -> list[dict[str, Any]]:
    custom = load_custom_routines(custom_path)
    merged: dict[str, dict[str, Any]] = {}
    for k, v in BUILTIN_ROUTINES.items():
        merged[k] = {"name": k, "source": "builtin", "description": v.get("description", "")}
    for k, v in custom.items():
        merged[k] = {"name": k, "source": "custom", "description": v.get("description", "Custom routine")}
    return [merged[k] for k in sorted(merged.keys())]


def execute_routine(name: str, ctx: AppContext) -> dict[str, Any]:
    key, spec = resolve_routine(name, ctx.config.routines_path)
    if key is None or spec is None:
        return {
            "ok": False,
            "error": f"Unknown routine '{name}'.",
            "summary": f"I don't have a '{name}' routine yet. Try coding, focus, or night.",
        }

    actions: list[str] = []
    notes: list[str] = []

    base_msg = str(spec.get("message") or "").strip()
    if base_msg:
        notes.append(base_msg)

    # Apps
    opened: list[str] = []
    for app_name in spec.get("apps") or []:
        ok, label = launch_app_by_query(str(app_name), callbacks=ctx.callbacks)
        if ok:
            opened.append(label)
            actions.append(f"opened:{label}")
    if opened:
        notes.append("Opened " + " and ".join(opened) + ".")

    # Volume / mute
    if spec.get("mute"):
        res = run_volume_action("mute")
        if res.get("ok"):
            actions.append("muted")
    elif spec.get("volume") is not None:
        lvl = max(0, min(100, int(spec["volume"])))
        res = run_volume_action("set", level=lvl)
        if res.get("ok"):
            actions.append(f"volume:{lvl}")

    # Brightness (best-effort)
    if spec.get("brightness") is not None:
        br = max(5, min(100, int(spec["brightness"])))
        res = run_brightness_action("set", level=br)
        if res.get("ok"):
            actions.append(f"brightness:{br}")

    # Scheduled reminder
    rem_mins = spec.get("reminder_minutes")
    if rem_mins is not None and int(rem_mins) > 0:
        mins = int(rem_mins)
        rtext = str(spec.get("reminder_text") or f"{key.capitalize()} routine timer finished").strip()
        due_dt = datetime.datetime.now() + datetime.timedelta(minutes=mins)
        ctx.stores.reminders.add(rtext, due_at=due_dt.isoformat(timespec="seconds"))
        ctx.callbacks.refresh_data()
        actions.append(f"reminder:{mins}m")

    # Task recap
    if spec.get("report_tasks"):
        pending = [t for t in ctx.stores.tasks.all() if not t.get("done")]
        if pending:
            top = ", ".join(str(t.get("text", "")).strip() for t in pending[:3])
            notes.append(f"You have {len(pending)} pending task(s), starting with {top}.")
        else:
            notes.append("Your task list is clear.")

    summary = " ".join(notes).strip() or f"{key.capitalize()} mode activated."
    return {"ok": True, "routine": key, "actions": actions, "summary": summary}


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="run_routine",
        description=(
            "Execute a multi-step workspace routine such as 'coding', 'focus', 'night', "
            "or a user-defined custom routine."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Routine name (e.g. 'coding', 'focus', 'night')."},
            },
            "required": ["name"],
        },
    )
    def run_routine(name: str) -> dict[str, Any]:
        return execute_routine(name, ctx)

    @registry.tool(
        name="list_routines",
        description="List all built-in and custom workspace routines.",
        parameters={"type": "object", "properties": {}},
    )
    def list_routines() -> dict[str, Any]:
        items = list_all_routines(ctx.config.routines_path)
        return {"count": len(items), "routines": items}

    @registry.tool(
        name="save_routine",
        description="Create or update a custom workspace routine saved in data/routines.json.",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Routine name (e.g. 'streaming')."},
                "description": {"type": "string", "description": "Short description."},
                "apps": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of apps to launch.",
                },
                "volume": {"type": "integer", "description": "Optional volume percent (0-100)."},
                "mute": {"type": "boolean", "description": "Mute audio when routine runs."},
                "reminder_minutes": {
                    "type": "integer",
                    "description": "Optional reminder timer in minutes.",
                },
                "reminder_text": {"type": "string", "description": "Text for the reminder timer."},
                "message": {"type": "string", "description": "Short message Luna says when activated."},
            },
            "required": ["name"],
        },
    )
    def save_routine(
        name: str,
        description: str = "",
        apps: list[str] | None = None,
        volume: int | None = None,
        mute: bool = False,
        reminder_minutes: int | None = None,
        reminder_text: str = "",
        message: str = "",
    ) -> dict[str, Any]:
        spec: dict[str, Any] = {
            "description": description or f"Custom routine '{name}'",
            "apps": list(apps or []),
            "mute": bool(mute),
        }
        if volume is not None:
            spec["volume"] = max(0, min(100, int(volume)))
        if reminder_minutes is not None and int(reminder_minutes) > 0:
            spec["reminder_minutes"] = int(reminder_minutes)
            spec["reminder_text"] = reminder_text or f"{name} timer complete"
        if message:
            spec["message"] = message
        saved = save_custom_routine(ctx.config.routines_path, name, spec)
        return {"saved": True, "name": name.strip().lower(), "spec": saved}
