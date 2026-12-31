"""Thread-safe JSON-backed persistent stores matching Luna's existing schemas."""

from __future__ import annotations

import datetime
import threading
import uuid
from typing import Any

from luna_core.config import load_json, save_json


def _parse_iso_datetime(value: str | None) -> datetime.datetime | None:
    if not value or not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        return datetime.datetime.fromisoformat(raw)
    except ValueError:
        return None


class ChatHistoryStore:
    """Stores chat messages as [{'role', 'text', 'ts'}, ...]."""

    def __init__(self, path: str, max_entries: int = 500) -> None:
        self.path = path
        self.max_entries = max_entries
        self._lock = threading.RLock()
        loaded = load_json(path, [])
        self._items: list[dict[str, Any]] = loaded if isinstance(loaded, list) else []

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._items]

    def recent(self, n: int) -> list[dict[str, Any]]:
        with self._lock:
            if n <= 0:
                return []
            return [dict(item) for item in self._items[-n:]]

    def append(self, role: str, text: str) -> dict[str, Any]:
        with self._lock:
            entry = {
                "role": role,
                "text": text,
                "ts": datetime.datetime.now().isoformat(),
            }
            self._items.append(entry)
            save_json(self.path, self._items[-self.max_entries :])
            return dict(entry)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            save_json(self.path, [])

    def count_today(self) -> int:
        today = datetime.date.today().isoformat()
        with self._lock:
            return sum(1 for m in self._items if str(m.get("ts", "")).startswith(today))


class MemoryStore:
    """Stores user memories as [{'id', 'text', 'created_at'}, ...]."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        loaded = load_json(path, [])
        self._items: list[dict[str, Any]] = loaded if isinstance(loaded, list) else []

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._items]

    def add(self, text: str) -> dict[str, Any]:
        with self._lock:
            item = {
                "id": str(uuid.uuid4()),
                "text": text.strip(),
                "created_at": datetime.datetime.now().isoformat(),
            }
            self._items.append(item)
            save_json(self.path, self._items)
            return dict(item)

    def update(self, mem_id: str, text: str) -> bool:
        with self._lock:
            for item in self._items:
                if item.get("id") == mem_id:
                    item["text"] = text.strip()
                    save_json(self.path, self._items)
                    return True
            return False

    def delete(self, mem_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [m for m in self._items if m.get("id") != mem_id]
            if len(self._items) != before:
                save_json(self.path, self._items)
                return True
            return False

    def find_duplicate(self, text: str) -> dict[str, Any] | None:
        needle = str(text or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            for item in self._items:
                if str(item.get("text", "")).strip().lower() == needle:
                    return dict(item)
        return None

    def delete_by_query(self, query: str) -> dict[str, Any] | None:
        needle = str(query or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            target = None
            for item in self._items:
                if str(item.get("text", "")).strip().lower() == needle:
                    target = item
                    break
            if target is None:
                for item in self._items:
                    if needle in str(item.get("text", "")).lower():
                        target = item
                        break
            if target is None:
                return None
            self._items.remove(target)
            save_json(self.path, self._items)
            return dict(target)

    def recent_texts(self, limit: int = 20) -> list[str]:
        with self._lock:
            if limit <= 0:
                return []
            return [str(m.get("text", "")) for m in self._items[-limit:] if m.get("text")]


class TaskStore:
    """Stores tasks as [{'id', 'text', 'done', 'created_at'}, ...]."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        loaded = load_json(path, [])
        self._items: list[dict[str, Any]] = loaded if isinstance(loaded, list) else []

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._items]

    def add(self, text: str) -> dict[str, Any]:
        with self._lock:
            item = {
                "id": str(uuid.uuid4()),
                "text": text.strip(),
                "done": False,
                "created_at": datetime.datetime.now().isoformat(),
            }
            self._items.append(item)
            save_json(self.path, self._items)
            return dict(item)

    def set_done(self, task_id: str, done: bool) -> bool:
        with self._lock:
            for item in self._items:
                if item.get("id") == task_id:
                    item["done"] = bool(done)
                    save_json(self.path, self._items)
                    return True
            return False

    def complete_by_query(self, query: str) -> dict[str, Any] | None:
        needle = str(query or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            # Prefer exact match on incomplete task, then substring match.
            target = None
            for item in self._items:
                if not item.get("done") and str(item.get("text", "")).strip().lower() == needle:
                    target = item
                    break
            if target is None:
                for item in self._items:
                    if not item.get("done") and needle in str(item.get("text", "")).lower():
                        target = item
                        break
            if target is None:
                return None
            target["done"] = True
            save_json(self.path, self._items)
            return dict(target)

    def delete(self, task_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [t for t in self._items if t.get("id") != task_id]
            if len(self._items) != before:
                save_json(self.path, self._items)
                return True
            return False

    def delete_by_query(self, query: str) -> dict[str, Any] | None:
        needle = str(query or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            target = None
            for item in self._items:
                if str(item.get("text", "")).strip().lower() == needle:
                    target = item
                    break
            if target is None:
                for item in self._items:
                    if needle in str(item.get("text", "")).lower():
                        target = item
                        break
            if target is None:
                return None
            self._items.remove(target)
            save_json(self.path, self._items)
            return dict(target)

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for t in self._items if not t.get("done"))


class ReminderStore:
    """Stores reminders as [{'id', 'text', 'done', 'created_at', 'due_at', 'notified'}, ...]."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        loaded = load_json(path, [])
        self._items: list[dict[str, Any]] = loaded if isinstance(loaded, list) else []

    def all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._items]

    def add(self, text: str, due_at: str | None = None) -> dict[str, Any]:
        with self._lock:
            item: dict[str, Any] = {
                "id": str(uuid.uuid4()),
                "text": text.strip(),
                "done": False,
                "created_at": datetime.datetime.now().isoformat(),
                "due_at": due_at,
                "notified": False,
            }
            self._items.append(item)
            save_json(self.path, self._items)
            return dict(item)

    def set_done(self, rem_id: str, done: bool) -> bool:
        with self._lock:
            for item in self._items:
                if item.get("id") == rem_id:
                    item["done"] = bool(done)
                    save_json(self.path, self._items)
                    return True
            return False

    def delete(self, rem_id: str) -> bool:
        with self._lock:
            before = len(self._items)
            self._items = [r for r in self._items if r.get("id") != rem_id]
            if len(self._items) != before:
                save_json(self.path, self._items)
                return True
            return False

    def complete_by_query(self, query: str) -> dict[str, Any] | None:
        needle = str(query or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            target = None
            for item in self._items:
                if not item.get("done") and str(item.get("text", "")).strip().lower() == needle:
                    target = item
                    break
            if target is None:
                for item in self._items:
                    if not item.get("done") and needle in str(item.get("text", "")).lower():
                        target = item
                        break
            if target is None:
                return None
            target["done"] = True
            target["notified"] = True
            save_json(self.path, self._items)
            return dict(target)

    def delete_by_query(self, query: str) -> dict[str, Any] | None:
        needle = str(query or "").strip().lower()
        if not needle:
            return None
        with self._lock:
            target = None
            for item in self._items:
                if str(item.get("text", "")).strip().lower() == needle:
                    target = item
                    break
            if target is None:
                for item in self._items:
                    if needle in str(item.get("text", "")).lower():
                        target = item
                        break
            if target is None:
                return None
            self._items.remove(target)
            save_json(self.path, self._items)
            return dict(target)

    def upcoming_count(self) -> int:
        with self._lock:
            return sum(1 for r in self._items if not r.get("done"))

    def due_unnotified(self, now: datetime.datetime) -> list[dict[str, Any]]:
        due: list[dict[str, Any]] = []
        with self._lock:
            for item in self._items:
                if item.get("done") or item.get("notified"):
                    continue
                due_dt = _parse_iso_datetime(item.get("due_at"))
                if due_dt is None:
                    continue
                cmp_now = now
                if due_dt.tzinfo is not None and now.tzinfo is None:
                    cmp_now = now.astimezone()
                elif due_dt.tzinfo is None and now.tzinfo is not None:
                    cmp_now = now.replace(tzinfo=None)
                if due_dt <= cmp_now:
                    due.append(dict(item))
        return due

    def mark_notified(self, rem_id: str) -> bool:
        with self._lock:
            for item in self._items:
                if item.get("id") == rem_id:
                    item["notified"] = True
                    save_json(self.path, self._items)
                    return True
            return False


class DataStores:
    """Bundle of all persistent application stores."""

    def __init__(self, config: Any) -> None:
        self.chat = ChatHistoryStore(config.chat_history_path)
        self.memories = MemoryStore(config.memories_path)
        self.tasks = TaskStore(config.tasks_path)
        self.reminders = ReminderStore(config.reminders_path)
