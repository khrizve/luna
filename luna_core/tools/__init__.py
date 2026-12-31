"""Built-in tool modules and registration entrypoint."""

from __future__ import annotations

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext
from luna_core.tools import (
    awareness,
    face,
    files,
    media,
    pc_control,
    personal,
    routines,
    system,
    vision_tools,
    web,
)


def register_builtin_tools(registry: ToolRegistry, ctx: AppContext) -> None:
    """Register all built-in tools into the given ToolRegistry."""
    personal.register(registry, ctx)
    system.register(registry, ctx)
    media.register(registry, ctx)
    face.register(registry, ctx)
    vision_tools.register(registry, ctx)
    pc_control.register(registry, ctx)
    files.register(registry, ctx)
    web.register(registry, ctx)
    awareness.register(registry, ctx)
    routines.register(registry, ctx)
