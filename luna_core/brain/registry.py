"""Extensible tool registry with JSON schema declarations for Gemini function calling."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class ToolSpec:
    """Metadata and handler for a single agent-callable tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    permission: str = "safe"  # "safe" | "confirm"


class ToolRegistry:
    """Stores ToolSpecs, exports Gemini declarations, and executes tool calls safely."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        self._tools[spec.name] = spec
        return spec

    def tool(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any] | None = None,
        permission: str = "safe",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator to register a callable as an agent tool."""
        schema = parameters or {"type": "object", "properties": {}}

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.register(
                ToolSpec(
                    name=name,
                    description=description,
                    parameters=schema,
                    handler=fn,
                    permission=permission,
                )
            )
            return fn

        return decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def to_gemini_declarations(self) -> list[dict[str, Any]]:
        """Export registered tools in Gemini v1beta REST format."""
        if not self._tools:
            return []
        declarations = [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            }
            for spec in self._tools.values()
        ]
        return [{"functionDeclarations": declarations}]

    def to_openai_tools(self) -> list[dict[str, Any]]:
        """Export registered tools in OpenAI/Ollama /api/chat format."""
        return [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters,
                },
            }
            for spec in self._tools.values()
        ]

    def execute(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute a registered tool and return a structured result dict."""
        spec = self._tools.get(name)
        if spec is None:
            return {"ok": False, "error": f"Unknown tool: {name}"}
        call_args = args if isinstance(args, dict) else {}
        try:
            result = spec.handler(**call_args)
            return {"ok": True, "result": result}
        except TypeError as e:
            logging.error(f"Tool '{name}' bad arguments {call_args}: {e}")
            return {"ok": False, "error": f"Invalid arguments for {name}: {e}"}
        except Exception as e:
            logging.error(f"Tool '{name}' execution error: {e}")
            return {"ok": False, "error": str(e)}
