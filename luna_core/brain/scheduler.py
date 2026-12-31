"""Background scheduler for due reminders and proactive notifications."""

from __future__ import annotations

import datetime
import logging
import platform
import shutil
import subprocess
import threading
import time

from luna_core.context import AppContext
from luna_core.tools.pc_control import collect_system_stats


class Scheduler:
    """Polls ReminderStore and runs the proactive System Sentinel (battery / RAM)."""

    SENTINEL_INTERVAL = 30.0
    ALERT_COOLDOWN = 900.0

    def __init__(self, ctx: AppContext, interval: float = 1.0) -> None:
        self.ctx = ctx
        self.interval = max(0.2, float(interval))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_sentinel_check: float = 0.0
        self._low_battery_alerted_at: float | None = None
        self._high_ram_alerted_at: float | None = None

    def start(self) -> threading.Thread | None:
        if self._thread is not None and self._thread.is_alive():
            return self._thread
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return self._thread

    def stop(self) -> None:
        self._stop_event.set()

    def _run_loop(self) -> None:
        while self.ctx.running.is_set() and not self._stop_event.is_set():
            try:
                self.tick_once()
                now_m = time.monotonic()
                if (now_m - self._last_sentinel_check) >= self.SENTINEL_INTERVAL:
                    self._last_sentinel_check = now_m
                    self.check_sentinel(now_mono=now_m)
            except Exception as e:
                logging.error(f"Scheduler tick error: {e}")
            self._stop_event.wait(self.interval)

    def _emit_sentinel_alert(self, message: str) -> None:
        self.ctx.callbacks.append_message("system", f"⚡ {message}")
        self._send_desktop_notification("Luna Sentinel", message)
        tts = self.ctx.tts
        if tts is not None and getattr(tts, "ready", False):
            threading.Thread(
                target=tts.speak,
                args=(message,),
                kwargs={"log_to_chat": False},
                daemon=True,
            ).start()

    def check_sentinel(
        self,
        now_mono: float | None = None,
        stats: dict | None = None,
    ) -> list[str]:
        """Check laptop battery & RAM thresholds with cooldown hysteresis."""
        if not getattr(self.ctx.config, "sentinel_enabled", True):
            return []
        now = time.monotonic() if now_mono is None else float(now_mono)
        data = stats if stats is not None else collect_system_stats()
        alerts: list[str] = []

        # Low battery alert (<=20% discharging; resets when charging or >=25%)
        if "battery_percent" in data:
            pct = int(data["battery_percent"])
            status = str(data.get("battery_status") or "").lower()
            if status != "discharging" or pct >= 25:
                self._low_battery_alerted_at = None
            elif pct <= 20:
                can_alert = (
                    self._low_battery_alerted_at is None
                    or (now - self._low_battery_alerted_at) >= self.ALERT_COOLDOWN
                )
                if can_alert:
                    self._low_battery_alerted_at = now
                    msg = f"Heads up — battery is down to {pct}%."
                    self._emit_sentinel_alert(msg)
                    alerts.append(msg)

        # High RAM alert (>=90%; resets below 82%)
        if "ram_percent" in data:
            ram_pct = float(data["ram_percent"])
            if ram_pct < 82.0:
                self._high_ram_alerted_at = None
            elif ram_pct >= 90.0:
                can_alert = (
                    self._high_ram_alerted_at is None
                    or (now - self._high_ram_alerted_at) >= self.ALERT_COOLDOWN
                )
                if can_alert:
                    self._high_ram_alerted_at = now
                    msg = f"Just a heads up — memory usage is at {int(round(ram_pct))}%."
                    self._emit_sentinel_alert(msg)
                    alerts.append(msg)

        return alerts

    @staticmethod
    def _send_desktop_notification(title: str, body: str) -> None:
        if platform.system().lower() != "linux":
            return
        if not shutil.which("notify-send"):
            return
        try:
            subprocess.Popen(
                ["notify-send", title, body],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except Exception as e:
            logging.debug(f"notify-send failed: {e}")

    def tick_once(self, now: datetime.datetime | None = None) -> list[dict]:
        """Check for due unnotified reminders once; returns the fired reminder dicts."""
        current = now if now is not None else datetime.datetime.now()
        due_items = self.ctx.stores.reminders.due_unnotified(current)
        if not due_items:
            return []

        fired: list[dict] = []
        cb = self.ctx.callbacks
        tts = self.ctx.tts
        for item in due_items:
            rem_id = item.get("id", "")
            text = str(item.get("text", "")).strip()
            if not self.ctx.stores.reminders.mark_notified(rem_id):
                continue
            cb.append_message("system", f"🔔 Reminder: {text}")
            cb.refresh_data()
            self._send_desktop_notification("Luna Reminder", text)
            if tts is not None:
                threading.Thread(
                    target=tts.speak,
                    args=(f"Reminder: {text}",),
                    kwargs={"log_to_chat": False},
                    daemon=True,
                ).start()
            fired.append(item)
        return fired
