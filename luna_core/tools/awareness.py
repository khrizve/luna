"""Situational awareness tools: active desktop context and daily briefings (Qt-free)."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext
from luna_core.tools.media import fetch_weather
from luna_core.tools.pc_control import collect_system_stats

_KNOWN_PROCESSES: dict[str, str] = {
    "code": "VS Code",
    "firefox": "Firefox",
    "firefox-esr": "Firefox",
    "chrome": "Google Chrome",
    "chromium": "Chromium",
    "discord": "Discord",
    "obs": "OBS Studio",
    "telegram-desktop": "Telegram",
    "spotify": "Spotify",
    "blender": "Blender",
    "nautilus": "Files",
    "dolphin": "Files",
    "kitty": "Terminal",
    "alacritty": "Terminal",
    "gnome-terminal-": "Terminal",
    "gnome-terminal-server": "Terminal",
    "xterm": "Terminal",
}


def _detect_active_window(session: str) -> str | None:
    try:
        if session == "x11" and shutil.which("xdotool"):
            res = subprocess.run(
                ["xdotool", "getactivewindow", "getwindowname"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            title = (res.stdout or "").strip()
            if res.returncode == 0 and title:
                return title
        if shutil.which("hyprctl"):
            res = subprocess.run(
                ["hyprctl", "activewindow", "-j"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)
                title = str(data.get("title") or data.get("class") or "").strip()
                if title:
                    return title
        if shutil.which("swaymsg"):
            res = subprocess.run(
                ["swaymsg", "-t", "get_tree"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            if res.returncode == 0 and res.stdout:
                stack = [json.loads(res.stdout)]
                while stack:
                    node = stack.pop()
                    if isinstance(node, dict):
                        if node.get("focused") and node.get("name"):
                            return str(node["name"]).strip()
                        stack.extend(node.get("nodes") or [])
                        stack.extend(node.get("floating_nodes") or [])
    except Exception:
        return None
    return None


def _detect_running_desktop_apps() -> list[str]:
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return []
    uid = os.getuid() if hasattr(os, "getuid") else None
    found: list[str] = []
    seen: set[str] = set()
    try:
        for entry in proc_dir.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                if uid is not None and entry.stat().st_uid != uid:
                    continue
                comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                continue
            label = _KNOWN_PROCESSES.get(comm)
            if label and label not in seen:
                seen.add(label)
                found.append(label)
    except OSError:
        return []
    found.sort()
    return found


def get_active_desktop_context() -> dict[str, Any]:
    """Return desktop session info, active window title (when exposed), and open desktop apps."""
    session = str(os.environ.get("XDG_SESSION_TYPE") or "unknown").strip().lower()
    desktop = str(os.environ.get("XDG_CURRENT_DESKTOP") or "unknown").strip()
    active_window = _detect_active_window(session)
    running_apps = _detect_running_desktop_apps()
    return {
        "session": session,
        "desktop": desktop,
        "active_window": active_window,
        "running_apps": running_apps,
    }


def build_daily_briefing(ctx: AppContext, include_weather: bool = True) -> dict[str, Any]:
    """Assemble a concise JARVIS-style status briefing in Luna's voice."""
    now = datetime.datetime.now()
    hour = now.hour
    if hour < 12:
        greeting = "Good morning"
    elif hour < 18:
        greeting = "Good afternoon"
    else:
        greeting = "Good evening"

    time_str = now.strftime("%I:%M %p").lstrip("0")
    date_str = now.strftime("%A, %B %d")

    parts = [f"{greeting}, {ctx.config.user_name}. It's {time_str} on {date_str}."]

    weather_report = ""
    city = str(ctx.config.home_city or "").strip()
    if include_weather and city and city.lower() != "your city":
        weather_report = fetch_weather(city, ctx.config.weather_api_key)
        if weather_report:
            parts.append(weather_report)

    pending_tasks = [t for t in ctx.stores.tasks.all() if not t.get("done")]
    upcoming_rems = [r for r in ctx.stores.reminders.all() if not r.get("done")]

    if pending_tasks:
        top_titles = ", ".join(str(t.get("text", "")).strip() for t in pending_tasks[:3])
        if len(pending_tasks) == 1:
            parts.append(f"You have 1 pending task: {top_titles}.")
        else:
            parts.append(
                f"You have {len(pending_tasks)} pending tasks — starting with {top_titles}."
            )
    else:
        parts.append("Your task list is completely clear.")

    if upcoming_rems:
        if len(upcoming_rems) == 1:
            parts.append(f"One reminder coming up: {upcoming_rems[0].get('text', '')}.")
        else:
            parts.append(f"You also have {len(upcoming_rems)} upcoming reminders.")

    stats = collect_system_stats()
    stat_bits: list[str] = []
    if "battery_percent" in stats:
        st = str(stats.get("battery_status") or "").lower()
        stat_bits.append(f"battery at {stats['battery_percent']}%" + (f" ({st})" if st else ""))
    if "ram_percent" in stats:
        stat_bits.append(f"RAM at {stats['ram_percent']}%")
    if stat_bits:
        parts.append("System check: " + " and ".join(stat_bits) + ".")

    summary = " ".join(parts)
    return {
        "greeting": greeting,
        "time": time_str,
        "date": date_str,
        "weather": weather_report,
        "pending_tasks": pending_tasks,
        "upcoming_reminders": upcoming_rems,
        "stats": stats,
        "summary": summary,
    }


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="daily_briefing",
        description=(
            "Give a concise status briefing with greeting, time, weather, pending tasks, "
            "upcoming reminders, and laptop battery/RAM health."
        ),
        parameters={
            "type": "object",
            "properties": {
                "include_weather": {
                    "type": "boolean",
                    "description": "Whether to fetch current weather (default true).",
                },
            },
        },
    )
    def daily_briefing(include_weather: bool = True) -> dict[str, Any]:
        return build_daily_briefing(ctx, include_weather=include_weather)

    @registry.tool(
        name="get_active_context",
        description=(
            "Check the current desktop session, active window title (when available), "
            "and which desktop applications are currently running."
        ),
        parameters={"type": "object", "properties": {}},
    )
    def get_active_context() -> dict[str, Any]:
        return get_active_desktop_context()
