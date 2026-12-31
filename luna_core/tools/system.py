"""System utility helpers and tools (time, date, location, internet, apps, power)."""

from __future__ import annotations

import datetime
import socket
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext, UICallbacks
from luna_core.tools.apps import discover_desktop_apps, launch_app_by_query


def check_online_status() -> bool:
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=5)
        return True
    except OSError:
        return False


def launch_app(kind: str, callbacks: UICallbacks | None = None) -> bool:
    ok, _label = launch_app_by_query(kind, callbacks=callbacks)
    return ok


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="get_current_time",
        description="Get the current local time.",
        parameters={"type": "object", "properties": {}},
    )
    def get_current_time() -> dict[str, str]:
        return {"time": datetime.datetime.now().strftime("%I:%M %p")}

    @registry.tool(
        name="get_current_date",
        description="Get today's local date.",
        parameters={"type": "object", "properties": {}},
    )
    def get_current_date() -> dict[str, str]:
        return {"date": datetime.date.today().strftime("%A, %B %d, %Y")}

    @registry.tool(
        name="get_home_location",
        description="Get the user's configured home city/location.",
        parameters={"type": "object", "properties": {}},
    )
    def get_home_location() -> dict[str, str]:
        return {"home_city": ctx.config.home_city}

    @registry.tool(
        name="check_internet",
        description="Check whether the computer currently has an internet connection.",
        parameters={"type": "object", "properties": {}},
    )
    def check_internet() -> dict[str, bool]:
        return {"online": check_online_status()}

    @registry.tool(
        name="open_app",
        description=(
            "Launch a local desktop application by name. Do NOT use for websites like "
            "YouTube, Google, or GitHub — use open_website for websites."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Application name or generic kind to launch.",
                },
                "kind": {
                    "type": "string",
                    "description": "Optional alias for name (kept for compatibility).",
                },
            },
        },
    )
    def open_app(name: str = "", kind: str = "") -> dict[str, Any]:
        target = (name or kind).strip()
        if not target:
            return {"opened": False, "app": "No application specified."}
        ok, label = launch_app_by_query(target, callbacks=ctx.callbacks)
        return {"opened": ok, "app": label}

    @registry.tool(
        name="list_installed_apps",
        description="List installed desktop applications discovered on this computer.",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Optional filter keyword for app name or description.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of apps to return (1-50, default 25).",
                },
            },
        },
    )
    def list_installed_apps(query: str = "", limit: int = 25) -> dict[str, Any]:
        clamped = max(1, min(50, int(limit)))
        all_apps = discover_desktop_apps()
        matches = [a for a in all_apps if a.matches_filter(query)] if query else all_apps
        return {
            "count": len(matches),
            "apps": [
                {"name": a.name, "description": a.generic_name or a.comment}
                for a in matches[:clamped]
            ],
        }

    @registry.tool(
        name="power_action",
        description="Request a system power action (shutdown, restart, or sleep). Requires confirmation.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["shutdown", "restart", "sleep"],
                    "description": "Power action to request.",
                },
            },
            "required": ["action"],
        },
        permission="confirm",
    )
    def power_action(action: str) -> dict[str, str]:
        return {"status": f"confirmation_required:{action}"}
