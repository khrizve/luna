"""Dynamic Linux desktop (.desktop) application discovery and launcher (Qt-free)."""

from __future__ import annotations

import difflib
import logging
import os
import platform
import re
import shlex
import shutil
import subprocess
import webbrowser
from dataclasses import dataclass
from pathlib import Path

from luna_core.context import UICallbacks

_FIELD_CODE_RE = re.compile(r"%%|%[fFuUdDnNickvm]")
_SAFE_EXEC_TOKEN_RE = re.compile(r"^[a-zA-Z0-9._-]+$")

WEBSITE_NAMES: frozenset[str] = frozenset(
    {
        "youtube",
        "google",
        "github",
        "gmail",
        "reddit",
        "wikipedia",
        "twitter",
        "x",
        "facebook",
        "instagram",
        "netflix",
        "chatgpt",
        "openai",
        "whatsapp",
    }
)

DEFAULT_DESKTOP_DIRS: tuple[str, ...] = (
    "~/.local/share/applications",
    "/usr/local/share/applications",
    "/usr/share/applications",
    "~/.local/share/flatpak/exports/share/applications",
    "/var/lib/flatpak/exports/share/applications",
    "/var/lib/snapd/desktop/applications",
)

APP_ALIASES: dict[str, tuple[str, ...]] = {
    "vscode": ("visual studio code", "code"),
    "vs code": ("visual studio code", "code"),
    "code": ("visual studio code", "code"),
    "chrome": ("google chrome", "chromium"),
    "obs": ("obs studio",),
    "obs studio": ("obs studio",),
    "vlc": ("vlc", "vlc media player"),
    "discord": ("discord",),
    "spotify": ("spotify",),
    "settings": ("settings", "gnome control center"),
    "system monitor": ("system monitor",),
    "calc": ("calculator",),
    "calculator": ("calculator", "gnome calculator", "kcalc"),
    "notepad": ("text editor", "gedit", "kate", "mousepad"),
    "text editor": ("text editor", "gedit", "kate", "mousepad"),
    "editor": ("text editor", "visual studio code", "gedit"),
    "files": ("files", "nautilus", "dolphin", "thunar", "nemo"),
    "file manager": ("files", "nautilus", "dolphin", "thunar", "nemo"),
    "terminal": ("terminal", "gnome terminal", "konsole", "xterm", "alacritty", "kitty"),
    "browser": ("firefox", "google chrome", "chromium", "brave", "web browser"),
    "web browser": ("firefox", "google chrome", "chromium", "brave", "web browser"),
}


@dataclass(frozen=True)
class DesktopApp:
    """Metadata parsed from a Freedesktop .desktop application entry."""

    name: str
    exec_cmd: str
    desktop_id: str
    generic_name: str = ""
    comment: str = ""
    keywords: tuple[str, ...] = ()
    terminal: bool = False
    path: str = ""

    def matches_filter(self, query: str) -> bool:
        q = query.strip().lower()
        if not q:
            return True
        if q in self.name.lower() or q in self.generic_name.lower() or q in self.comment.lower():
            return True
        return any(q in kw.lower() for kw in self.keywords)


def clean_exec_command(exec_str: str) -> list[str]:
    """Tokenize a .desktop Exec string and strip Freedesktop field codes."""
    raw = str(exec_str or "").strip()
    if not raw:
        return []
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()

    cleaned: list[str] = []
    for tok in tokens:
        new_tok = _FIELD_CODE_RE.sub(lambda m: "%" if m.group(0) == "%%" else "", tok)
        if new_tok:
            cleaned.append(new_tok)
    return cleaned


def parse_desktop_file(path: str) -> DesktopApp | None:
    """Parse a .desktop file's [Desktop Entry] section; return None if not launchable."""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError:
        return None

    in_main_section = False
    fields: dict[str, str] = {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            if stripped == "[Desktop Entry]":
                in_main_section = True
                continue
            if in_main_section:
                break
            continue
        if not in_main_section or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        # Ignore localized variants like Name[fr]=...
        if "[" in key:
            continue
        if key not in fields:
            fields[key] = value.strip()

    if fields.get("Type") != "Application":
        return None
    if fields.get("NoDisplay", "").lower() == "true":
        return None
    if fields.get("Hidden", "").lower() == "true":
        return None

    name = fields.get("Name", "").strip()
    exec_cmd = fields.get("Exec", "").strip()
    if not name or not exec_cmd:
        return None

    raw_keywords = fields.get("Keywords", "")
    keywords = tuple(k.strip() for k in raw_keywords.split(";") if k.strip())
    return DesktopApp(
        name=name,
        exec_cmd=exec_cmd,
        desktop_id=Path(path).name,
        generic_name=fields.get("GenericName", ""),
        comment=fields.get("Comment", ""),
        keywords=keywords,
        terminal=fields.get("Terminal", "").lower() == "true",
        path=str(path),
    )


def discover_desktop_apps(dirs: list[str] | None = None) -> list[DesktopApp]:
    """Scan .desktop directories in priority order, deduplicating by ID and name."""
    search_dirs = dirs if dirs is not None else list(DEFAULT_DESKTOP_DIRS)
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    apps: list[DesktopApp] = []

    for raw_dir in search_dirs:
        directory = os.path.expanduser(raw_dir)
        if not os.path.isdir(directory):
            continue
        try:
            entries = sorted(os.listdir(directory))
        except OSError:
            continue
        for entry in entries:
            if not entry.endswith(".desktop"):
                continue
            if entry in seen_ids:
                continue
            full_path = os.path.join(directory, entry)
            if not os.path.isfile(full_path):
                continue
            app = parse_desktop_file(full_path)
            if app is None:
                continue
            seen_ids.add(app.desktop_id)
            name_key = app.name.lower()
            if name_key in seen_names:
                continue
            seen_names.add(name_key)
            apps.append(app)

    apps.sort(key=lambda a: a.name.lower())
    return apps


def _exec_basename(app: DesktopApp) -> str:
    cmd = clean_exec_command(app.exec_cmd)
    if not cmd:
        return ""
    return Path(cmd[0]).name.lower()


def find_app(query: str, apps: list[DesktopApp] | None = None) -> DesktopApp | None:
    """Find the best matching DesktopApp for a free-form query."""
    q = str(query or "").strip().lower()
    if not q or q in WEBSITE_NAMES or "." in q:
        return None
    candidates = apps if apps is not None else discover_desktop_apps()
    if not candidates:
        return None

    alias_targets = APP_ALIASES.get(q, ())
    search_exact = (q,) + alias_targets

    # 1. Exact match on name, desktop_id stem, or alias target
    for target in search_exact:
        for app in candidates:
            stem = app.desktop_id[:-8].lower() if app.desktop_id.lower().endswith(".desktop") else app.desktop_id.lower()
            if app.name.lower() == target or stem == target:
                return app

    # 2. Prefix match on app name
    for target in search_exact:
        for app in candidates:
            if app.name.lower().startswith(target):
                return app

    # 3. Substring match on name, generic_name, keywords, or executable basename
    for target in search_exact:
        for app in candidates:
            if target in app.name.lower():
                return app
    for target in search_exact:
        for app in candidates:
            if (
                target in app.generic_name.lower()
                or any(target in kw.lower() for kw in app.keywords)
                or _exec_basename(app) == target
                or (len(target) >= 3 and target in _exec_basename(app))
            ):
                return app

    # 4. Fuzzy name match fallback
    name_map = {app.name.lower(): app for app in candidates}
    close = difflib.get_close_matches(q, list(name_map.keys()), n=1, cutoff=0.68)
    if close:
        return name_map[close[0]]
    return None


def launch_desktop_app(app: DesktopApp) -> bool:
    """Launch a DesktopApp detached from the current process."""
    cmd = clean_exec_command(app.exec_cmd)
    if not cmd:
        return False
    if app.terminal and platform.system().lower() == "linux":
        term = shutil.which("x-terminal-emulator")
        if term:
            cmd = [term, "-e", *cmd]
    try:
        subprocess.Popen(
            cmd,
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except Exception as e:
        logging.error(f"Failed launching desktop app '{app.name}' ({cmd}): {e}")
        return False


def _launch_classic_kind(kind: str) -> bool | None:
    """Try classic cross-platform shortcuts; return None if caller should try .desktop fallback."""
    sys_p = platform.system().lower()
    if kind == "browser":
        webbrowser.open("https://www.google.com")
        return True
    if kind == "files":
        home = os.path.expanduser("~")
        if sys_p == "windows":
            os.startfile(home)
            return True
        if sys_p == "darwin":
            subprocess.Popen(["open", home], start_new_session=True)
            return True
        if shutil.which("xdg-open"):
            subprocess.Popen(
                ["xdg-open", home],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        return None
    if kind == "terminal":
        if sys_p == "windows":
            subprocess.Popen(["cmd.exe"])
            return True
        if sys_p == "darwin":
            subprocess.Popen(["open", "-a", "Terminal"])
            return True
        if shutil.which("x-terminal-emulator"):
            subprocess.Popen(
                ["x-terminal-emulator"],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        return None
    if kind == "calculator":
        if sys_p == "windows":
            subprocess.Popen(["calc.exe"])
            return True
        if sys_p == "darwin":
            subprocess.Popen(["open", "-a", "Calculator"])
            return True
        if shutil.which("gnome-calculator"):
            subprocess.Popen(
                ["gnome-calculator"],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        return None
    if kind == "notepad":
        if sys_p == "windows":
            subprocess.Popen(["notepad.exe"])
            return True
        if sys_p == "darwin":
            subprocess.Popen(["open", "-a", "TextEdit"])
            return True
        if shutil.which("gedit"):
            subprocess.Popen(
                ["gedit"],
                start_new_session=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return True
        return None
    return None


def launch_app_by_query(
    query: str,
    callbacks: UICallbacks | None = None,
    apps: list[DesktopApp] | None = None,
) -> tuple[bool, str]:
    """Launch an installed app matching query (with classic cross-platform shortcuts)."""
    raw = str(query or "").strip()
    low = raw.lower()
    if not low:
        return (False, "No application specified.")
    if low in WEBSITE_NAMES or "." in low:
        return (False, f"'{raw}' is a website — use open_website instead.")

    try:
        classic = _launch_classic_kind(low)
        if classic is True:
            if callbacks is not None:
                callbacks.append_message("system", f"🗂 Opened {low}.")
            return (True, low)
    except Exception as e:
        logging.error(f"Classic launcher failed for '{low}': {e}")

    matched = find_app(raw, apps=apps)
    if matched is not None:
        ok = launch_desktop_app(matched)
        if ok:
            if callbacks is not None:
                callbacks.append_message("system", f"🗂 Opened {matched.name}.")
            return (True, matched.name)
        msg = f"Couldn't launch {matched.name}."
        if callbacks is not None:
            callbacks.append_message("error", msg)
        return (False, msg)

    # Safe direct-binary fallback for a single executable token on PATH
    if _SAFE_EXEC_TOKEN_RE.match(raw):
        exe = shutil.which(raw)
        if exe:
            try:
                subprocess.Popen(
                    [exe],
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if callbacks is not None:
                    callbacks.append_message("system", f"🗂 Opened {raw}.")
                return (True, raw)
            except Exception as e:
                logging.error(f"Failed launching executable '{exe}': {e}")

    msg = f"Couldn't find an installed app matching '{raw}'."
    if callbacks is not None:
        callbacks.append_message("error", msg)
    return (False, msg)
