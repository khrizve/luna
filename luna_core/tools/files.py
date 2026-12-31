"""Local file search, text file reader, and sandboxed notes tools (Qt-free)."""

from __future__ import annotations

import datetime
import fnmatch
import os
import re
from pathlib import Path
from typing import Any

from luna_core.brain.registry import ToolRegistry
from luna_core.context import AppContext

_SKIP_DIRS = frozenset({".git", ".venv", "venv", "node_modules", "__pycache__", ".cache", "Trash"})
_MAX_SCAN_ENTRIES = 15000
_SAFE_NOTE_NAME_RE = re.compile(r"[^a-zA-Z0-9._ -]+")
_USER_DIR_SHORTHANDS: dict[str, str] = {
    "downloads": "Downloads",
    "download": "Downloads",
    "desktop": "Desktop",
    "documents": "Documents",
    "docs": "Documents",
    "document": "Documents",
    "pictures": "Pictures",
    "images": "Pictures",
    "photos": "Pictures",
    "videos": "Videos",
    "video": "Videos",
    "music": "Music",
    "home": "",
    "~": "",
}


def resolve_user_directory(
    directory: str | None = None,
    default_dir: Path | None = None,
    base_home: Path | None = None,
) -> tuple[Path | None, str | None]:
    """Resolve a user folder shorthand or path safely inside the user's home directory."""
    home = (base_home or Path.home()).resolve()
    raw = str(directory or "").strip().strip("\"'")
    cleaned = re.sub(r"\s+(?:folder|directory|dir)$", "", raw, flags=re.IGNORECASE).strip()

    if not cleaned:
        target = (default_dir or home).resolve()
    elif cleaned.lower() in _USER_DIR_SHORTHANDS:
        sub = _USER_DIR_SHORTHANDS[cleaned.lower()]
        target = (home / sub).resolve() if sub else home
    else:
        normalized = cleaned.replace("\\", "/")
        if normalized == "~":
            target = home
        elif normalized.startswith("~/"):
            target = (home / normalized[2:]).resolve()
        else:
            p = Path(normalized)
            target = p.resolve() if p.is_absolute() else (home / p).resolve()

    if target != home and home not in target.parents:
        return None, f"For safety, I can only create files or folders inside your home directory ({home})."
    return target, None


def _next_available_path(
    parent: Path,
    stem: str,
    suffix: str,
    space_sep: bool = False,
) -> tuple[Path, bool]:
    first = parent / f"{stem}{suffix}"
    if not first.exists():
        return first, False
    sep = " " if space_sep else "_"
    for i in range(2, 1000):
        candidate = parent / f"{stem}{sep}{i}{suffix}"
        if not candidate.exists():
            return candidate, True
    return parent / f"{stem}{sep}new{suffix}", True


def _sanitize_leaf_name(raw: str, default: str) -> str:
    leaf = str(raw or "").strip().strip("\"'")
    leaf = leaf.replace("..", "")
    leaf = _SAFE_NOTE_NAME_RE.sub("_", leaf).strip(" ._")
    return leaf or default


def create_local_file(
    filename: str = "",
    directory: str | None = None,
    content: str = "",
    overwrite: bool = False,
    base_home: Path | None = None,
    default_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a file safely inside the user's home directory with auto-numbering on collision."""
    raw_name = str(filename or "").strip().strip("\"'").replace("\\", "/")
    dir_arg = str(directory or "").strip()

    if "/" in raw_name:
        parent_part, leaf_part = raw_name.rsplit("/", 1)
        if not dir_arg:
            dir_arg = parent_part
        elif parent_part and not parent_part.startswith("~"):
            dir_arg = f"{dir_arg.rstrip('/')}/{parent_part.lstrip('/')}"
        raw_name = leaf_part

    parent_dir, err = resolve_user_directory(
        dir_arg or None, default_dir=default_dir, base_home=base_home
    )
    if err or parent_dir is None:
        return {"created": False, "error": err or "Invalid directory."}

    if ".." in raw_name:
        return {"created": False, "error": "Invalid filename."}

    safe_name = _sanitize_leaf_name(raw_name, "new_file.txt")
    parsed = Path(safe_name)
    stem = parsed.stem or "new_file"
    suffix = parsed.suffix

    if overwrite:
        target = (parent_dir / f"{stem}{suffix}").resolve()
        renamed = False
    else:
        target, renamed = _next_available_path(parent_dir, stem, suffix, space_sep=False)
        target = target.resolve()

    if target.parent != parent_dir:
        return {"created": False, "error": "Invalid file path."}

    try:
        parent_dir.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            f.write(str(content or ""))
        return {
            "created": True,
            "path": str(target),
            "directory": str(parent_dir),
            "filename": target.name,
            "auto_renamed": renamed,
            "bytes": target.stat().st_size,
        }
    except Exception as e:
        return {"created": False, "error": str(e)}


def create_local_folder(
    name: str = "",
    directory: str | None = None,
    base_home: Path | None = None,
    default_dir: Path | None = None,
) -> dict[str, Any]:
    """Create a folder safely inside the user's home directory."""
    raw_name = str(name or "").strip().strip("\"'").replace("\\", "/")
    dir_arg = str(directory or "").strip()

    if "/" in raw_name:
        parent_part, leaf_part = raw_name.rsplit("/", 1)
        if not dir_arg:
            dir_arg = parent_part
        elif parent_part and not parent_part.startswith("~"):
            dir_arg = f"{dir_arg.rstrip('/')}/{parent_part.lstrip('/')}"
        raw_name = leaf_part

    parent_dir, err = resolve_user_directory(
        dir_arg or None, default_dir=default_dir, base_home=base_home
    )
    if err or parent_dir is None:
        return {"created": False, "error": err or "Invalid directory."}

    if ".." in raw_name:
        return {"created": False, "error": "Invalid folder name."}

    cleaned_raw = raw_name.strip().lower()
    is_generic = not cleaned_raw or cleaned_raw in ("new folder", "folder", "new_folder")
    if is_generic:
        target, renamed = _next_available_path(parent_dir, "New Folder", "", space_sep=True)
        target = target.resolve()
    else:
        safe_name = _sanitize_leaf_name(raw_name, "New Folder")
        target = (parent_dir / safe_name).resolve()
        renamed = False

    if target.parent != parent_dir:
        return {"created": False, "error": "Invalid folder path."}

    if not is_generic and target.exists():
        return {
            "created": False,
            "already_exists": True,
            "path": str(target),
            "directory": str(parent_dir),
            "name": target.name,
        }

    try:
        target.mkdir(parents=True, exist_ok=True)
        return {
            "created": True,
            "path": str(target),
            "directory": str(parent_dir),
            "name": target.name,
            "auto_renamed": renamed,
        }
    except Exception as e:
        return {"created": False, "error": str(e)}


def search_local_files(
    query: str,
    directory: str = "~",
    max_results: int = 20,
) -> dict[str, Any]:
    needle = str(query or "").strip()
    if not needle:
        return {"count": 0, "matches": [], "error": "Query cannot be empty."}

    root = os.path.expanduser(directory.strip() or "~")
    if not os.path.isdir(root):
        return {"count": 0, "matches": [], "error": f"Directory not found: {directory}"}

    limit = max(1, min(100, int(max_results)))
    needle_low = needle.lower()
    is_glob = any(ch in needle for ch in "*?[]")
    matches: list[dict[str, Any]] = []
    scanned = 0

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
        for fname in filenames:
            scanned += 1
            if scanned > _MAX_SCAN_ENTRIES:
                return {"count": len(matches), "matches": matches, "scan_capped": True}
            fname_low = fname.lower()
            matched = (
                fnmatch.fnmatch(fname_low, needle_low)
                if is_glob
                else needle_low in fname_low
            )
            if not matched:
                continue
            full_path = os.path.join(dirpath, fname)
            try:
                st = os.stat(full_path)
                matches.append(
                    {
                        "path": full_path,
                        "size_bytes": st.st_size,
                        "modified": datetime.datetime.fromtimestamp(st.st_mtime).isoformat(
                            timespec="seconds"
                        ),
                    }
                )
            except OSError:
                continue
            if len(matches) >= limit:
                return {"count": len(matches), "matches": matches}

    return {"count": len(matches), "matches": matches}


def read_local_text_file(path: str, max_chars: int = 6000) -> dict[str, Any]:
    expanded = os.path.expanduser(str(path or "").strip())
    if not expanded or not os.path.isfile(expanded):
        return {"ok": False, "error": f"File not found: {path}"}

    limit = max(200, min(15000, int(max_chars)))
    try:
        with open(expanded, "rb") as bf:
            head = bf.read(2048)
        if b"\x00" in head:
            return {"ok": False, "error": "Binary file cannot be read as text."}
        with open(expanded, "r", encoding="utf-8", errors="replace") as f:
            content = f.read(limit + 1)
        truncated = len(content) > limit
        return {
            "ok": True,
            "path": expanded,
            "content": content[:limit],
            "truncated": truncated,
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def write_local_note(
    data_dir: str,
    filename: str,
    content: str,
    append: bool = False,
) -> dict[str, Any]:
    notes_dir = Path(data_dir).resolve() / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)

    # Strip any directory components or traversal segments.
    base = Path(str(filename or "note.md").replace("\\", "/")).name
    base = _SAFE_NOTE_NAME_RE.sub("_", base).strip(" ._")
    if not base:
        base = "note.md"
    if not (base.lower().endswith(".md") or base.lower().endswith(".txt")):
        base = f"{base}.md"

    target = (notes_dir / base).resolve()
    if target.parent != notes_dir:
        return {"saved": False, "error": "Invalid note filename."}

    mode = "a" if append else "w"
    text = str(content or "")
    if append and target.exists() and target.stat().st_size > 0 and not text.startswith("\n"):
        text = "\n" + text
    with open(target, mode, encoding="utf-8") as f:
        f.write(text)

    return {"saved": True, "path": str(target), "bytes": target.stat().st_size}


def register(registry: ToolRegistry, ctx: AppContext) -> None:
    @registry.tool(
        name="search_files",
        description="Search local files by filename substring or glob pattern.",
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Filename substring or glob (e.g. '*.py')."},
                "directory": {
                    "type": "string",
                    "description": "Root directory to search (default '~').",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum matches to return (1-100, default 20).",
                },
            },
            "required": ["query"],
        },
    )
    def search_files(query: str, directory: str = "~", max_results: int = 20) -> dict[str, Any]:
        return search_local_files(query, directory=directory, max_results=max_results)

    @registry.tool(
        name="read_text_file",
        description="Read a local UTF-8 text, code, or markdown file.",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Path to the text file."},
                "max_chars": {
                    "type": "integer",
                    "description": "Maximum characters to return (200-15000, default 6000).",
                },
            },
            "required": ["path"],
        },
    )
    def read_text_file(path: str, max_chars: int = 6000) -> dict[str, Any]:
        return read_local_text_file(path, max_chars=max_chars)

    @registry.tool(
        name="write_note",
        description="Create or append to a Markdown/text note inside Luna's notes folder.",
        parameters={
            "type": "object",
            "properties": {
                "filename": {"type": "string", "description": "Note filename (e.g. 'ideas.md')."},
                "content": {"type": "string", "description": "Note text content."},
                "append": {
                    "type": "boolean",
                    "description": "Append to existing note instead of overwriting.",
                },
            },
            "required": ["filename", "content"],
        },
    )
    def write_note(filename: str, content: str, append: bool = False) -> dict[str, Any]:
        return write_local_note(ctx.config.data_dir, filename, content, append=append)

    @registry.tool(
        name="create_file",
        description=(
            "Create a new file inside the user's home directory (supports shorthands like "
            "'Downloads', 'Desktop', 'Documents'). Auto-numbers if the file already exists."
        ),
        parameters={
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Optional filename (e.g. 'notes.txt'). Defaults to 'new_file.txt'.",
                },
                "directory": {
                    "type": "string",
                    "description": "Target folder (e.g. 'Downloads', 'Desktop', 'Documents'). Defaults to last used folder or home.",
                },
                "content": {"type": "string", "description": "Optional initial text content."},
                "overwrite": {"type": "boolean", "description": "Overwrite existing file instead of auto-numbering."},
            },
        },
    )
    def create_file(
        filename: str = "",
        directory: str = "",
        content: str = "",
        overwrite: bool = False,
    ) -> dict[str, Any]:
        default_dir = Path(ctx.last_file_dir) if ctx.last_file_dir else None
        res = create_local_file(
            filename=filename,
            directory=directory or None,
            content=content,
            overwrite=overwrite,
            default_dir=default_dir,
        )
        if res.get("created") and res.get("directory"):
            ctx.last_file_dir = str(res["directory"])
            ctx.last_file_kind = "file"
        return res

    @registry.tool(
        name="create_folder",
        description=(
            "Create a new folder inside the user's home directory (supports shorthands like "
            "'Downloads', 'Desktop', 'Documents')."
        ),
        parameters={
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Optional folder name (e.g. 'Projects'). Defaults to 'New Folder'.",
                },
                "directory": {
                    "type": "string",
                    "description": "Parent directory (e.g. 'Downloads', 'Desktop', 'Documents'). Defaults to last used folder or home.",
                },
            },
        },
    )
    def create_folder(name: str = "", directory: str = "") -> dict[str, Any]:
        default_dir = Path(ctx.last_file_dir) if ctx.last_file_dir else None
        res = create_local_folder(
            name=name,
            directory=directory or None,
            default_dir=default_dir,
        )
        if (res.get("created") or res.get("already_exists")) and res.get("directory"):
            ctx.last_file_dir = str(res["directory"])
            ctx.last_file_kind = "folder"
        return res
