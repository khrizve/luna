"""Extensible Python plugin folder loader and stdio JSON-RPC 2.0 MCP client (Qt-free)."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from luna_core.brain.registry import ToolRegistry, ToolSpec
from luna_core.context import AppContext

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _sanitize_tool_name(server: str, tool_name: str) -> str:
    srv = _SAFE_NAME_RE.sub("_", str(server or "server")).strip("_") or "server"
    name = _SAFE_NAME_RE.sub("_", str(tool_name or "tool")).strip("_") or "tool"
    return f"mcp_{srv}_{name}"[:64]


def _normalize_schema(schema: Any) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {"type": "object", "properties": {}}
    normalized = dict(schema)
    if normalized.get("type") != "object":
        normalized["type"] = "object"
    if not isinstance(normalized.get("properties"), dict):
        normalized["properties"] = {}
    return normalized


class MCPServerClient:
    """Minimal stdio JSON-RPC 2.0 client for Model Context Protocol (MCP) tool servers."""

    def __init__(
        self,
        name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = env
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._next_id = 1

    def _send_json(self, obj: dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError(f"MCP server '{self.name}' is not running.")
        self._proc.stdin.write(json.dumps(obj) + "\n")
        self._proc.stdin.flush()

    def _read_response(self, expected_id: int) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise RuntimeError(f"MCP server '{self.name}' stdout unavailable.")
        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(f"MCP server '{self.name}' closed stdout unexpectedly.")
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if msg.get("id") == expected_id:
                if "error" in msg and msg["error"]:
                    raise RuntimeError(str(msg["error"]))
                return msg

    def _request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._send_json(payload)
            return self._read_response(req_id)

    def start(self, timeout: float = 10.0) -> list[dict[str, Any]]:
        _ = timeout
        merged_env = os.environ.copy()
        if isinstance(self.env, dict):
            for k, v in self.env.items():
                merged_env[str(k)] = str(v)

        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=merged_env,
        )
        self._request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "luna", "version": "2.0"},
            },
        )
        with self._lock:
            self._send_json({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = self._request("tools/list", {})
        result = listed.get("result") or {}
        tools = result.get("tools") or []
        return [t for t in tools if isinstance(t, dict) and t.get("name")]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        resp = self._request(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        result = resp.get("result") or {}
        content = result.get("content")
        if isinstance(content, list):
            texts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    texts.append(str(block.get("text", "")))
            if texts:
                return "\n".join(texts)
        return result

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=2.0)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


class PluginManager:
    """Loads local Python tool plugins and configured stdio MCP servers into ToolRegistry."""

    def __init__(self, ctx: AppContext, registry: ToolRegistry) -> None:
        self.ctx = ctx
        self.registry = registry
        self._mcp_clients: list[MCPServerClient] = []
        self.status: dict[str, list[dict[str, Any]]] = {"python": [], "mcp": []}

    def load_python_plugins(self, plugins_dir: str | None = None) -> list[dict[str, Any]]:
        target_dir = plugins_dir if plugins_dir is not None else self.ctx.config.plugins_dir
        results: list[dict[str, Any]] = []
        if not target_dir or not os.path.isdir(target_dir):
            return results

        for entry in sorted(os.listdir(target_dir)):
            if not entry.endswith(".py") or entry.startswith("_"):
                continue
            path = os.path.join(target_dir, entry)
            if not os.path.isfile(path):
                continue
            mod_name = f"luna_plugin_{Path(entry).stem}"
            before = {t.name for t in self.registry.list_tools()}
            try:
                spec = importlib.util.spec_from_file_location(mod_name, path)
                if spec is None or spec.loader is None:
                    raise RuntimeError("Could not build import spec.")
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                reg_fn = getattr(module, "register", None)
                if not callable(reg_fn):
                    raise RuntimeError("Plugin missing callable register(registry, ctx).")
                reg_fn(self.registry, self.ctx)
                added = sorted({t.name for t in self.registry.list_tools()} - before)
                results.append({"file": entry, "ok": True, "tools": added})
                logging.info(f"Loaded plugin '{entry}' (tools={added})")
            except Exception as e:
                logging.error(f"Failed loading plugin '{entry}': {e}")
                results.append({"file": entry, "ok": False, "error": str(e), "tools": []})
        return results

    def load_mcp_servers(self, config_path: str | None = None) -> list[dict[str, Any]]:
        cfg_file = config_path if config_path is not None else self.ctx.config.mcp_config_path
        results: list[dict[str, Any]] = []
        if not cfg_file or not os.path.isfile(cfg_file):
            return results

        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            logging.error(f"Failed reading MCP config '{cfg_file}': {e}")
            return [{"server": cfg_file, "ok": False, "error": str(e), "tools": []}]

        servers = data.get("servers") if isinstance(data, dict) else None
        if not isinstance(servers, dict):
            return results

        for srv_name, srv_cfg in servers.items():
            if not isinstance(srv_cfg, dict):
                continue
            if not srv_cfg.get("enabled", True):
                continue
            command = str(srv_cfg.get("command") or "").strip()
            if not command:
                results.append({"server": srv_name, "ok": False, "error": "Missing command", "tools": []})
                continue
            args = srv_cfg.get("args") if isinstance(srv_cfg.get("args"), list) else []
            env = srv_cfg.get("env") if isinstance(srv_cfg.get("env"), dict) else None

            client = MCPServerClient(srv_name, command, args=[str(a) for a in args], env=env)
            try:
                raw_tools = client.start()
                self._mcp_clients.append(client)
                registered_names: list[str] = []
                for t in raw_tools:
                    orig_name = str(t["name"])
                    reg_name = _sanitize_tool_name(srv_name, orig_name)
                    desc = str(t.get("description") or f"MCP tool '{orig_name}' from '{srv_name}'.")
                    schema = _normalize_schema(t.get("inputSchema"))

                    def _make_handler(c: MCPServerClient, tname: str):
                        def _handler(**kwargs: Any) -> Any:
                            return c.call_tool(tname, kwargs)

                        return _handler

                    self.registry.register(
                        ToolSpec(
                            name=reg_name,
                            description=desc,
                            parameters=schema,
                            handler=_make_handler(client, orig_name),
                            permission="safe",
                        )
                    )
                    registered_names.append(reg_name)
                results.append({"server": srv_name, "ok": True, "tools": registered_names})
                logging.info(f"Connected MCP server '{srv_name}' (tools={registered_names})")
            except Exception as e:
                client.close()
                logging.error(f"Failed starting MCP server '{srv_name}': {e}")
                results.append({"server": srv_name, "ok": False, "error": str(e), "tools": []})
        return results

    def load_all(self) -> dict[str, list[dict[str, Any]]]:
        self.status = {
            "python": self.load_python_plugins(),
            "mcp": self.load_mcp_servers(),
        }
        return self.status

    def shutdown(self) -> None:
        clients = list(self._mcp_clients)
        self._mcp_clients.clear()
        for client in clients:
            client.close()
