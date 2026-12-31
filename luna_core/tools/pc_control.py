"""PC & OS control tools: volume, media, brightness, clipboard, stats, guarded shell (Qt-free)."""

from __future__ import annotations

import logging
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext

_CLIPBOARD_MAX_CHARS = 4000


def _run_cmd(cmd: list[str], timeout: int = 5, input_text: str | None = None) -> tuple[int, str, str]:
    res = subprocess.run(
        cmd,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res.returncode, (res.stdout or "").strip(), (res.stderr or "").strip()


def run_volume_action(action: str, level: int | None = None, step: int = 10) -> dict[str, Any]:
    """Adjust or inspect system audio volume using wpctl, pactl, or amixer."""
    act = str(action or "get").strip().lower()
    clamped_step = max(1, min(50, int(step)))
    clamped_level = max(0, min(100, int(level))) if level is not None else None

    if shutil.which("wpctl"):
        try:
            if act == "get":
                rc, out, err = _run_cmd(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
                if rc != 0:
                    return {"ok": False, "error": err or out or "wpctl failed"}
                m = re.search(r"([0-9]+(?:\.[0-9]+)?)", out)
                pct = int(round(float(m.group(1)) * 100)) if m else None
                muted = "MUTED" in out.upper()
                return {"ok": True, "backend": "wpctl", "volume_percent": pct, "muted": muted}
            if act == "set":
                if clamped_level is None:
                    return {"ok": False, "error": "level (0-100) is required for action='set'."}
                rc, out, err = _run_cmd(
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped_level}%"]
                )
            elif act == "up":
                rc, out, err = _run_cmd(
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped_step}%+"]
                )
            elif act == "down":
                rc, out, err = _run_cmd(
                    ["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped_step}%-"]
                )
            elif act == "mute":
                rc, out, err = _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "1"])
            elif act == "unmute":
                rc, out, err = _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "0"])
            elif act == "toggle_mute":
                rc, out, err = _run_cmd(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"])
            else:
                return {"ok": False, "error": f"Unknown volume action: {act}"}
            if rc != 0:
                return {"ok": False, "error": err or out or "wpctl command failed"}
            return {"ok": True, "backend": "wpctl", "action": act, "level": clamped_level, "step": clamped_step}
        except Exception as e:
            logging.error(f"wpctl error: {e}")
            return {"ok": False, "error": str(e)}

    if shutil.which("pactl"):
        try:
            if act == "get":
                rc, out, err = _run_cmd(["pactl", "get-sink-volume", "@DEFAULT_SINK@"])
                rc_m, out_m, _ = _run_cmd(["pactl", "get-sink-mute", "@DEFAULT_SINK@"])
                if rc != 0:
                    return {"ok": False, "error": err or out}
                m = re.search(r"(\d+)%", out)
                pct = int(m.group(1)) if m else None
                muted = rc_m == 0 and "yes" in out_m.lower()
                return {"ok": True, "backend": "pactl", "volume_percent": pct, "muted": muted}
            if act == "set":
                if clamped_level is None:
                    return {"ok": False, "error": "level (0-100) is required for action='set'."}
                rc, out, err = _run_cmd(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{clamped_level}%"]
                )
            elif act == "up":
                rc, out, err = _run_cmd(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"+{clamped_step}%"]
                )
            elif act == "down":
                rc, out, err = _run_cmd(
                    ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"-{clamped_step}%"]
                )
            elif act == "mute":
                rc, out, err = _run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "1"])
            elif act == "unmute":
                rc, out, err = _run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"])
            elif act == "toggle_mute":
                rc, out, err = _run_cmd(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"])
            else:
                return {"ok": False, "error": f"Unknown volume action: {act}"}
            return {"ok": rc == 0, "backend": "pactl", "action": act, "error": err if rc != 0 else None}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    if shutil.which("amixer"):
        try:
            if act == "get":
                rc, out, err = _run_cmd(["amixer", "sget", "Master"])
                if rc != 0:
                    return {"ok": False, "error": err or out}
                m = re.search(r"\[(\d+)%\]", out)
                pct = int(m.group(1)) if m else None
                muted = "[off]" in out.lower()
                return {"ok": True, "backend": "amixer", "volume_percent": pct, "muted": muted}
            if act == "set":
                if clamped_level is None:
                    return {"ok": False, "error": "level (0-100) is required for action='set'."}
                rc, out, err = _run_cmd(["amixer", "sset", "Master", f"{clamped_level}%"])
            elif act == "up":
                rc, out, err = _run_cmd(["amixer", "sset", "Master", f"{clamped_step}%+"])
            elif act == "down":
                rc, out, err = _run_cmd(["amixer", "sset", "Master", f"{clamped_step}%-"])
            elif act == "mute":
                rc, out, err = _run_cmd(["amixer", "sset", "Master", "mute"])
            elif act == "unmute":
                rc, out, err = _run_cmd(["amixer", "sset", "Master", "unmute"])
            elif act == "toggle_mute":
                rc, out, err = _run_cmd(["amixer", "sset", "Master", "toggle"])
            else:
                return {"ok": False, "error": f"Unknown volume action: {act}"}
            return {"ok": rc == 0, "backend": "amixer", "action": act, "error": err if rc != 0 else None}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    return {"ok": False, "error": "No supported audio control tool found (wpctl/pactl/amixer)."}


def run_media_action(action: str) -> dict[str, Any]:
    if not shutil.which("playerctl"):
        return {"ok": False, "error": "playerctl is not installed."}
    act = str(action or "status").strip().lower()
    mapping = {
        "play_pause": ["playerctl", "play-pause"],
        "next": ["playerctl", "next"],
        "previous": ["playerctl", "previous"],
        "stop": ["playerctl", "stop"],
        "status": ["playerctl", "metadata", "--format", "{{status}}: {{artist}} - {{title}}"],
    }
    cmd = mapping.get(act)
    if cmd is None:
        return {"ok": False, "error": f"Unknown media action: {act}"}
    try:
        rc, out, err = _run_cmd(cmd)
        if rc != 0:
            return {"ok": False, "error": err or out or "No active media player."}
        return {"ok": True, "action": act, "output": out}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _read_sysfs_brightness() -> dict[str, Any] | None:
    backlight_dir = Path("/sys/class/backlight")
    if not backlight_dir.is_dir():
        return None
    for entry in sorted(backlight_dir.iterdir()):
        cur_p = entry / "brightness"
        max_p = entry / "max_brightness"
        if cur_p.is_file() and max_p.is_file():
            try:
                cur = int(cur_p.read_text(encoding="utf-8").strip())
                max_b = int(max_p.read_text(encoding="utf-8").strip())
                if max_b > 0:
                    pct = int(round(cur * 100.0 / max_b))
                    return {"ok": True, "backend": "sysfs", "device": entry.name, "brightness_percent": pct}
            except Exception:
                continue
    return None


def run_brightness_action(action: str, level: int | None = None, step: int = 10) -> dict[str, Any]:
    act = str(action or "get").strip().lower()
    clamped_step = max(1, min(50, int(step)))
    clamped_level = max(5, min(100, int(level))) if level is not None else None

    if shutil.which("brightnessctl"):
        try:
            if act == "get":
                rc_c, out_c, err_c = _run_cmd(["brightnessctl", "get"])
                rc_m, out_m, _ = _run_cmd(["brightnessctl", "max"])
                if rc_c == 0 and rc_m == 0 and int(out_m) > 0:
                    pct = int(round(int(out_c) * 100.0 / int(out_m)))
                    return {"ok": True, "backend": "brightnessctl", "brightness_percent": pct}
                return {"ok": False, "error": err_c or out_c}
            if act == "set":
                if clamped_level is None:
                    return {"ok": False, "error": "level (5-100) is required for action='set'."}
                rc, out, err = _run_cmd(["brightnessctl", "set", f"{clamped_level}%"])
            elif act == "up":
                rc, out, err = _run_cmd(["brightnessctl", "set", f"+{clamped_step}%"])
            elif act == "down":
                rc, out, err = _run_cmd(["brightnessctl", "set", f"{clamped_step}%-"])
            else:
                return {"ok": False, "error": f"Unknown brightness action: {act}"}
            return {"ok": rc == 0, "backend": "brightnessctl", "action": act, "error": err if rc != 0 else None}
        except Exception as e:
            return {"ok": False, "error": str(e)}

    if act == "get":
        sysfs = _read_sysfs_brightness()
        if sysfs is not None:
            return sysfs
    return {"ok": False, "error": "brightnessctl is not installed."}


def read_clipboard_text(ctx: AppContext) -> dict[str, Any]:
    text: str | None = None
    try:
        val = ctx.callbacks.get_clipboard()
        if val is not None:
            text = str(val)
    except Exception as e:
        logging.debug(f"UI get_clipboard failed: {e}")

    if text is None:
        for tool_name, cmd in (
            ("wl-paste", ["wl-paste", "-n"]),
            ("xclip", ["xclip", "-o", "-selection", "clipboard"]),
            ("xsel", ["xsel", "-ob"]),
        ):
            if not shutil.which(tool_name):
                continue
            try:
                rc, out, _ = _run_cmd(cmd)
                if rc == 0:
                    text = out
                    break
            except Exception:
                continue

    if text is None:
        return {"ok": False, "error": "Could not read clipboard."}
    truncated = len(text) > _CLIPBOARD_MAX_CHARS
    return {"ok": True, "text": text[:_CLIPBOARD_MAX_CHARS], "truncated": truncated}


def write_clipboard_text(ctx: AppContext, text: str) -> dict[str, Any]:
    payload = str(text or "")
    try:
        if ctx.callbacks.set_clipboard(payload):
            return {"ok": True, "length": len(payload)}
    except Exception as e:
        logging.debug(f"UI set_clipboard failed: {e}")

    for tool_name, cmd in (
        ("wl-copy", ["wl-copy"]),
        ("xclip", ["xclip", "-selection", "clipboard"]),
        ("xsel", ["xsel", "-ib"]),
    ):
        if not shutil.which(tool_name):
            continue
        try:
            rc, _out, _err = _run_cmd(cmd, input_text=payload)
            if rc == 0:
                return {"ok": True, "length": len(payload)}
        except Exception:
            continue

    return {"ok": False, "error": "Could not write clipboard."}


def collect_system_stats() -> dict[str, Any]:
    """Collect OS, CPU, RAM, disk, uptime, and optional battery stats (stdlib-only)."""
    stats: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu_cores": os.cpu_count() or 1,
    }
    try:
        stats["load_avg_1m"] = round(os.getloadavg()[0], 2)
    except OSError:
        pass

    # Disk usage for root
    try:
        du = shutil.disk_usage("/")
        stats["disk_total_gb"] = round(du.total / (1024 ** 3), 1)
        stats["disk_used_gb"] = round(du.used / (1024 ** 3), 1)
        stats["disk_percent"] = round(du.used * 100.0 / du.total, 1) if du.total else 0.0
    except OSError:
        pass

    # Linux /proc/meminfo & /proc/uptime
    if os.path.isfile("/proc/meminfo"):
        try:
            mem: dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 2:
                        mem[parts[0].rstrip(":")] = int(parts[1])
            total_kb = mem.get("MemTotal", 0)
            avail_kb = mem.get("MemAvailable", mem.get("MemFree", 0))
            used_kb = max(0, total_kb - avail_kb)
            if total_kb > 0:
                stats["ram_total_gb"] = round(total_kb / (1024 ** 2), 2)
                stats["ram_used_gb"] = round(used_kb / (1024 ** 2), 2)
                stats["ram_percent"] = round(used_kb * 100.0 / total_kb, 1)
        except Exception:
            pass

    if os.path.isfile("/proc/uptime"):
        try:
            with open("/proc/uptime", "r", encoding="utf-8") as f:
                secs = float(f.read().split()[0])
            stats["uptime_hours"] = round(secs / 3600.0, 2)
        except Exception:
            pass

    # Battery info (optional)
    psu_dir = Path("/sys/class/power_supply")
    if psu_dir.is_dir():
        for bat in sorted(psu_dir.glob("BAT*")):
            cap_p = bat / "capacity"
            st_p = bat / "status"
            if cap_p.is_file():
                try:
                    stats["battery_percent"] = int(cap_p.read_text(encoding="utf-8").strip())
                    if st_p.is_file():
                        stats["battery_status"] = st_p.read_text(encoding="utf-8").strip()
                    break
                except Exception:
                    continue

    return stats


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="control_volume",
        description="Get or adjust system audio volume (get, set, up, down, mute, unmute, toggle_mute).",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "set", "up", "down", "mute", "unmute", "toggle_mute"],
                    "description": "Volume action.",
                },
                "level": {
                    "type": "integer",
                    "description": "Target volume percent (0-100) for action='set'.",
                },
                "step": {
                    "type": "integer",
                    "description": "Step percent (1-50, default 10) for up/down.",
                },
            },
            "required": ["action"],
        },
    )
    def control_volume(action: str, level: int | None = None, step: int = 10) -> dict[str, Any]:
        return run_volume_action(action, level=level, step=step)

    @registry.tool(
        name="control_media",
        description="Control media playback (play_pause, next, previous, stop, status) via playerctl.",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["play_pause", "next", "previous", "stop", "status"],
                    "description": "Media action.",
                },
            },
            "required": ["action"],
        },
    )
    def control_media(action: str) -> dict[str, Any]:
        return run_media_action(action)

    @registry.tool(
        name="control_brightness",
        description="Get or adjust screen brightness (get, set, up, down).",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "set", "up", "down"],
                    "description": "Brightness action.",
                },
                "level": {
                    "type": "integer",
                    "description": "Target brightness percent (5-100) for action='set'.",
                },
                "step": {
                    "type": "integer",
                    "description": "Step percent (1-50, default 10) for up/down.",
                },
            },
            "required": ["action"],
        },
    )
    def control_brightness(action: str, level: int | None = None, step: int = 10) -> dict[str, Any]:
        return run_brightness_action(action, level=level, step=step)

    @registry.tool(
        name="read_clipboard",
        description="Read text currently stored on the system clipboard.",
        parameters={"type": "object", "properties": {}},
    )
    def read_clipboard() -> dict[str, Any]:
        return read_clipboard_text(ctx)

    @registry.tool(
        name="write_clipboard",
        description="Copy text onto the system clipboard.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to copy to clipboard."},
            },
            "required": ["text"],
        },
    )
    def write_clipboard(text: str) -> dict[str, Any]:
        return write_clipboard_text(ctx, text)

    @registry.tool(
        name="get_system_stats",
        description="Get OS, CPU core count, load average, RAM, disk, uptime, and battery stats.",
        parameters={"type": "object", "properties": {}},
    )
    def get_system_stats() -> dict[str, Any]:
        return collect_system_stats()

    @registry.tool(
        name="run_shell",
        description=(
            "Run a shell command on the user's computer. ALWAYS requires explicit user confirmation "
            "before executing."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Shell command to execute."},
                "cwd": {"type": "string", "description": "Optional working directory."},
                "timeout": {
                    "type": "integer",
                    "description": "Timeout in seconds (1-30, default 15).",
                },
            },
            "required": ["command"],
        },
        permission="confirm",
    )
    def run_shell(command: str, cwd: str = "", timeout: int = 15) -> dict[str, Any]:
        clamped_timeout = max(1, min(30, int(timeout)))
        expanded_cwd = os.path.expanduser(cwd.strip()) if cwd and cwd.strip() else None
        if expanded_cwd and not os.path.isdir(expanded_cwd):
            return {"returncode": -1, "stdout": "", "stderr": f"Directory not found: {cwd}"}
        try:
            res = subprocess.run(
                command,
                shell=True,
                cwd=expanded_cwd,
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
            )
            return {
                "returncode": res.returncode,
                "stdout": (res.stdout or "")[:3000],
                "stderr": (res.stderr or "")[:3000],
            }
        except subprocess.TimeoutExpired:
            return {"returncode": -1, "stdout": "", "stderr": f"Timed out after {clamped_timeout}s."}
        except Exception as e:
            return {"returncode": -1, "stdout": "", "stderr": str(e)}
