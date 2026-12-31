"""Personal productivity tools: tasks, reminders, and memories."""

from __future__ import annotations

import datetime
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="list_tasks",
        description="List the user's tasks and whether each is done.",
        parameters={"type": "object", "properties": {}},
    )
    def list_tasks() -> dict[str, Any]:
        tasks = ctx.stores.tasks.all()
        return {"count": len(tasks), "tasks": tasks}

    @registry.tool(
        name="add_task",
        description="Add a new task to the user's task list.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Task description."},
            },
            "required": ["text"],
        },
    )
    def add_task(text: str) -> dict[str, Any]:
        item = ctx.stores.tasks.add(text)
        ctx.callbacks.refresh_data()
        return {"added": item}

    @registry.tool(
        name="complete_task",
        description="Mark an incomplete task as done by matching its text.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Task text or keywords to match."},
            },
            "required": ["query"],
        },
    )
    def complete_task(query: str) -> dict[str, Any]:
        updated = ctx.stores.tasks.complete_by_query(query)
        if updated is None:
            return {"completed": False, "message": f"No pending task matched '{query}'."}
        ctx.callbacks.refresh_data()
        return {"completed": True, "task": updated}

    @registry.tool(
        name="delete_task",
        description="Delete a task from the user's task list by matching its text.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Task text or keywords to match."},
            },
            "required": ["query"],
        },
    )
    def delete_task(query: str) -> dict[str, Any]:
        removed = ctx.stores.tasks.delete_by_query(query)
        if removed is None:
            return {"deleted": False, "message": f"No task matched '{query}'."}
        ctx.callbacks.refresh_data()
        return {"deleted": True, "task": removed}

    @registry.tool(
        name="list_reminders",
        description="List the user's reminders.",
        parameters={"type": "object", "properties": {}},
    )
    def list_reminders() -> dict[str, Any]:
        reminders = ctx.stores.reminders.all()
        return {"count": len(reminders), "reminders": reminders}

    @registry.tool(
        name="add_reminder",
        description=(
            "Create a reminder. Optionally set due_in_minutes (relative to now) "
            "or due_at (ISO 8601 local timestamp, e.g. '2026-12-31T18:30:00')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to remind the user about."},
                "due_in_minutes": {
                    "type": "integer",
                    "description": "Minutes from now when the reminder should fire.",
                },
                "due_at": {
                    "type": "string",
                    "description": "ISO 8601 datetime string when the reminder is due.",
                },
            },
            "required": ["text"],
        },
    )
    def add_reminder(
        text: str,
        due_in_minutes: int | None = None,
        due_at: str | None = None,
    ) -> dict[str, Any]:
        resolved_due = due_at
        if resolved_due is None and due_in_minutes is not None:
            target = datetime.datetime.now() + datetime.timedelta(minutes=int(due_in_minutes))
            resolved_due = target.isoformat(timespec="seconds")
        item = ctx.stores.reminders.add(text, due_at=resolved_due)
        ctx.callbacks.refresh_data()
        return {"added": item}

    @registry.tool(
        name="complete_reminder",
        description="Mark an active reminder as done by matching its text.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Reminder text or keywords to match."},
            },
            "required": ["query"],
        },
    )
    def complete_reminder(query: str) -> dict[str, Any]:
        updated = ctx.stores.reminders.complete_by_query(query)
        if updated is None:
            return {"completed": False, "message": f"No active reminder matched '{query}'."}
        ctx.callbacks.refresh_data()
        return {"completed": True, "reminder": updated}

    @registry.tool(
        name="delete_reminder",
        description="Delete a reminder by matching its text.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Reminder text or keywords to match."},
            },
            "required": ["query"],
        },
    )
    def delete_reminder(query: str) -> dict[str, Any]:
        removed = ctx.stores.reminders.delete_by_query(query)
        if removed is None:
            return {"deleted": False, "message": f"No reminder matched '{query}'."}
        ctx.callbacks.refresh_data()
        return {"deleted": True, "reminder": removed}

    @registry.tool(
        name="list_memories",
        description="List saved memories about the user.",
        parameters={"type": "object", "properties": {}},
    )
    def list_memories() -> dict[str, Any]:
        memories = ctx.stores.memories.all()
        return {"count": len(memories), "memories": memories}

    @registry.tool(
        name="save_memory",
        description="Save a persistent fact or preference about the user to remember later.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Fact or preference to remember."},
            },
            "required": ["text"],
        },
    )
    def save_memory(text: str) -> dict[str, Any]:
        existing = ctx.stores.memories.find_duplicate(text)
        if existing is not None:
            return {"saved": existing, "already_known": True}
        item = ctx.stores.memories.add(text)
        ctx.callbacks.refresh_data()
        return {"saved": item, "already_known": False}

    @registry.tool(
        name="delete_memory",
        description="Forget/delete a saved memory about the user by matching its text.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Memory text or keywords to match."},
            },
            "required": ["query"],
        },
    )
    def delete_memory(query: str) -> dict[str, Any]:
        removed = ctx.stores.memories.delete_by_query(query)
        if removed is None:
            return {"deleted": False, "message": f"No memory matched '{query}'."}
        ctx.callbacks.refresh_data()
        return {"deleted": True, "memory": removed}

    @registry.tool(
        name="get_luna_traits",
        description="Get Luna's current humor, directness, and speech speed settings.",
        parameters={"type": "object", "properties": {}},
    )
    def get_luna_traits() -> dict[str, Any]:
        return {
            "humor_level": ctx.config.humor_level,
            "directness_level": ctx.config.directness_level,
            "speech_speed": ctx.config.speech_speed,
        }

    @registry.tool(
        name="set_luna_traits",
        description=(
            "Adjust Luna's humor/wit (0-100), directness/honesty (0-100), "
            "or speech speed (0.70-1.50)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "humor_level": {
                    "type": "integer",
                    "description": "Humor/wit percentage from 0 to 100.",
                },
                "directness_level": {
                    "type": "integer",
                    "description": "Directness/honesty percentage from 0 to 100.",
                },
                "speech_speed": {
                    "type": "number",
                    "description": "Speech speed multiplier from 0.70 to 1.50.",
                },
            },
        },
    )
    def set_luna_traits(
        humor_level: int | None = None,
        directness_level: int | None = None,
        speech_speed: float | None = None,
    ) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if humor_level is not None:
            updates["humor_level"] = int(humor_level)
        if directness_level is not None:
            updates["directness_level"] = int(directness_level)
        if speech_speed is not None:
            updates["speech_speed"] = float(speech_speed)
        if updates:
            ctx.config.apply(updates)
            ctx.callbacks.refresh_data()
        return {
            "humor_level": ctx.config.humor_level,
            "directness_level": ctx.config.directness_level,
            "speech_speed": ctx.config.speech_speed,
        }
