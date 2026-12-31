"""Modal dialog builders for Tasks, Reminders, Open Apps, Power, and Clear Chat."""

from __future__ import annotations

import datetime
from typing import Any, Callable

from PyQt6.QtCore import QDateTime, Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QDateTimeEdit,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from luna_core.ui.theme import TEXT_MUTED
from luna_core.ui.widgets import clear_layout


def _label(text: str, name: str | None = None, wrap: bool = False, align=None) -> QLabel:
    lbl = QLabel(text)
    if name:
        lbl.setObjectName(name)
    if wrap:
        lbl.setWordWrap(True)
    if align is not None:
        lbl.setAlignment(align)
    return lbl


def make_dialog(parent: QWidget, title: str, width: int, height: int) -> QDialog:
    dlg = QDialog(parent)
    dlg.setWindowTitle(title)
    dlg.resize(width, height)
    dlg.setModal(True)
    return dlg


def show_list_popup(
    parent: QWidget,
    title: str,
    store: Any,
    add_prompt: str,
    empty_text: str,
    on_change: Callable[[], None],
) -> None:
    dlg = make_dialog(parent, title, 380, 440)
    root = QVBoxLayout(dlg)
    root.setContentsMargins(14, 16, 14, 16)
    root.setSpacing(8)
    root.addWidget(_label(title, "h1", align=Qt.AlignmentFlag.AlignCenter))

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QWidget()
    body.setObjectName("transparent")
    rows = QVBoxLayout(body)
    rows.setContentsMargins(0, 0, 0, 0)
    rows.setSpacing(8)
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    def toggle(item_id: str, cb: QCheckBox, checked: bool) -> None:
        store.set_done(item_id, checked)
        cb.setStyleSheet(f"color: {TEXT_MUTED};" if checked else "")
        on_change()

    def remove(item_id: str) -> None:
        store.delete(item_id)
        refresh()
        on_change()

    def make_row(it: dict[str, Any]) -> QFrame:
        row = QFrame()
        row.setObjectName("inner")
        lay = QHBoxLayout(row)
        lay.setContentsMargins(10, 6, 6, 6)
        cb = QCheckBox(str(it.get("text", "")))
        due_at = it.get("due_at")
        if due_at:
            cb.setToolTip(f"Due: {str(due_at).replace('T', ' ')[:16]}")
        done = bool(it.get("done", False))
        cb.setChecked(done)
        if done:
            cb.setStyleSheet(f"color: {TEXT_MUTED};")
        item_id = str(it.get("id", ""))
        cb.toggled.connect(lambda checked, iid=item_id, c=cb: toggle(iid, c, checked))
        lay.addWidget(cb, 1)
        del_btn = QPushButton("✕")
        del_btn.setObjectName("dangerLink")
        del_btn.setFixedSize(28, 28)
        del_btn.clicked.connect(lambda _=False, iid=item_id: remove(iid))
        lay.addWidget(del_btn)
        return row

    def refresh() -> None:
        clear_layout(rows)
        items = store.all()
        if not items:
            rows.addWidget(_label(empty_text, "muted", align=Qt.AlignmentFlag.AlignCenter))
        for it in items:
            rows.addWidget(make_row(it))
        rows.addStretch(1)

    def add_new() -> None:
        val, ok = QInputDialog.getText(dlg, add_prompt, add_prompt)
        val = val.strip()
        if ok and val:
            store.add(val)
            refresh()
            on_change()

    refresh()
    add_btn = QPushButton("+ Add")
    add_btn.setObjectName("primary")
    add_btn.clicked.connect(add_new)
    root.addWidget(add_btn, alignment=Qt.AlignmentFlag.AlignCenter)
    dlg.exec()


def _format_due_badge(due_at: str | None) -> str:
    if not due_at or not isinstance(due_at, str):
        return ""
    raw = due_at.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.datetime.fromisoformat(raw)
        return f"⏰ {dt.strftime('%b %d, %I:%M %p')}"
    except ValueError:
        return f"⏰ {raw.replace('T', ' ')[:16]}"


def show_reminders_popup(
    parent: QWidget,
    store: Any,
    on_change: Callable[[], None],
) -> None:
    dlg = make_dialog(parent, "Reminders", 420, 460)
    root = QVBoxLayout(dlg)
    root.setContentsMargins(14, 16, 14, 16)
    root.setSpacing(8)
    root.addWidget(_label("Reminders", "h1", align=Qt.AlignmentFlag.AlignCenter))

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QWidget()
    body.setObjectName("transparent")
    rows = QVBoxLayout(body)
    rows.setContentsMargins(0, 0, 0, 0)
    rows.setSpacing(8)
    scroll.setWidget(body)
    root.addWidget(scroll, 1)

    def toggle(item_id: str, cb: QCheckBox, checked: bool) -> None:
        store.set_done(item_id, checked)
        cb.setStyleSheet(f"color: {TEXT_MUTED};" if checked else "")
        on_change()

    def remove(item_id: str) -> None:
        store.delete(item_id)
        refresh()
        on_change()

    def make_row(it: dict[str, Any]) -> QFrame:
        row = QFrame()
        row.setObjectName("inner")
        outer = QHBoxLayout(row)
        outer.setContentsMargins(10, 6, 6, 6)
        outer.setSpacing(6)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(2)

        cb = QCheckBox(str(it.get("text", "")))
        done = bool(it.get("done", False))
        cb.setChecked(done)
        if done:
            cb.setStyleSheet(f"color: {TEXT_MUTED};")
        item_id = str(it.get("id", ""))
        cb.toggled.connect(lambda checked, iid=item_id, c=cb: toggle(iid, c, checked))
        left.addWidget(cb)

        badge_text = _format_due_badge(it.get("due_at"))
        if badge_text:
            badge = _label(badge_text, "tiny")
            if it.get("notified"):
                badge.setToolTip("🔔 Fired")
                badge.setText(f"{badge_text}  ·  🔔 Fired")
            left.addWidget(badge)

        outer.addLayout(left, 1)
        del_btn = QPushButton("✕")
        del_btn.setObjectName("dangerLink")
        del_btn.setFixedSize(28, 28)
        del_btn.clicked.connect(lambda _=False, iid=item_id: remove(iid))
        outer.addWidget(del_btn)
        return row

    def refresh() -> None:
        clear_layout(rows)
        items = store.all()
        if not items:
            rows.addWidget(
                _label("No reminders yet — add one!", "muted", align=Qt.AlignmentFlag.AlignCenter)
            )
        for it in items:
            rows.addWidget(make_row(it))
        rows.addStretch(1)

    def add_new() -> None:
        add_dlg = make_dialog(dlg, "New Reminder", 380, 250)
        lay = QVBoxLayout(add_dlg)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(10)

        lay.addWidget(_label("New Reminder", "h2"))
        text_input = QLineEdit()
        text_input.setPlaceholderText("What should Luna remind you about?")
        lay.addWidget(text_input)

        schedule_cb = QCheckBox("Schedule due date & time")
        schedule_cb.setChecked(True)
        lay.addWidget(schedule_cb)

        dt_edit = QDateTimeEdit(QDateTime.currentDateTime().addSecs(900))
        dt_edit.setCalendarPopup(True)
        dt_edit.setDisplayFormat("yyyy-MM-dd hh:mm AP")
        schedule_cb.toggled.connect(dt_edit.setEnabled)

        presets = QHBoxLayout()
        presets.setSpacing(6)
        for label, secs in (("+5m", 300), ("+15m", 900), ("+30m", 1800), ("+1h", 3600)):
            pbtn = QPushButton(label)
            pbtn.setObjectName("chip")
            pbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            pbtn.clicked.connect(
                lambda _=False, s=secs: (
                    schedule_cb.setChecked(True),
                    dt_edit.setDateTime(QDateTime.currentDateTime().addSecs(s)),
                )
            )
            presets.addWidget(pbtn, 1)
        lay.addLayout(presets)
        lay.addWidget(dt_edit)

        lay.addStretch(1)
        btns = QHBoxLayout()
        btns.addStretch(1)

        def save() -> None:
            txt = text_input.text().strip()
            if not txt:
                return
            due_iso = (
                dt_edit.dateTime().toPyDateTime().isoformat(timespec="seconds")
                if schedule_cb.isChecked()
                else None
            )
            store.add(txt, due_at=due_iso)
            add_dlg.accept()
            refresh()
            on_change()

        save_btn = QPushButton("Save")
        save_btn.setObjectName("primary")
        save_btn.clicked.connect(save)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.clicked.connect(add_dlg.reject)
        text_input.returnPressed.connect(save)
        btns.addWidget(save_btn)
        btns.addWidget(cancel_btn)
        lay.addLayout(btns)
        add_dlg.exec()

    refresh()
    add_btn = QPushButton("+ Add")
    add_btn.setObjectName("primary")
    add_btn.clicked.connect(add_new)
    root.addWidget(add_btn, alignment=Qt.AlignmentFlag.AlignCenter)
    dlg.exec()


def show_open_apps_popup(
    parent: QWidget,
    launch_fn: Callable[[str], Any],
    discover_fn: Callable[[], list[Any]] | None = None,
) -> None:
    dlg = make_dialog(parent, "Open App", 400, 500)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(16, 16, 16, 16)
    lay.setSpacing(10)
    lay.addWidget(_label("Open an App", "h1", align=Qt.AlignmentFlag.AlignCenter))

    quick_grid = QGridLayout()
    quick_grid.setSpacing(6)
    quick_apps = [
        ("🌐", "Browser", "browser"),
        ("📁", "Files", "files"),
        ("⌨", "Terminal", "terminal"),
        ("🧮", "Calc", "calculator"),
        ("📝", "Notes", "notepad"),
    ]
    for idx, (icon, label, kind) in enumerate(quick_apps):
        btn = QPushButton(f"{icon}  {label}")
        btn.setObjectName("appBtn")
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(lambda _=False, k=kind: (launch_fn(k), dlg.accept()))
        quick_grid.addWidget(btn, idx // 3, idx % 3)
    lay.addLayout(quick_grid)

    if discover_fn is None:
        lay.addStretch(1)
        dlg.exec()
        return

    div = QFrame()
    div.setObjectName("divider")
    lay.addWidget(div)

    search_input = QLineEdit()
    search_input.setPlaceholderText("Search installed apps…")
    lay.addWidget(search_input)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setFrameShape(QFrame.Shape.NoFrame)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QWidget()
    body.setObjectName("transparent")
    app_rows = QVBoxLayout(body)
    app_rows.setContentsMargins(0, 0, 0, 0)
    app_rows.setSpacing(4)
    scroll.setWidget(body)
    lay.addWidget(scroll, 1)

    discovered = discover_fn()
    current_matches: list[Any] = []

    def render_apps(query: str) -> None:
        nonlocal current_matches
        clear_layout(app_rows)
        q = query.strip()
        current_matches = [a for a in discovered if a.matches_filter(q)] if q else list(discovered)
        if not current_matches:
            app_rows.addWidget(
                _label("No matching apps found.", "muted", align=Qt.AlignmentFlag.AlignCenter)
            )
        else:
            for app in current_matches[:80]:
                btn = QPushButton(app.name)
                btn.setObjectName("appBtn")
                if app.generic_name or app.comment:
                    btn.setToolTip(app.generic_name or app.comment)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.clicked.connect(lambda _=False, name=app.name: (launch_fn(name), dlg.accept()))
                app_rows.addWidget(btn)
        app_rows.addStretch(1)

    def launch_top_match() -> None:
        if current_matches:
            launch_fn(current_matches[0].name)
            dlg.accept()
        elif search_input.text().strip():
            launch_fn(search_input.text().strip())
            dlg.accept()

    search_input.textChanged.connect(render_apps)
    search_input.returnPressed.connect(launch_top_match)
    render_apps("")
    dlg.exec()


def confirm_power_dialog(
    parent: QWidget,
    action: str,
    on_confirm: Callable[[str], None],
) -> None:
    dlg = make_dialog(parent, "Confirm", 340, 160)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(16, 24, 16, 16)
    verbs = {"shutdown": "shut down", "restart": "restart", "sleep": "put to sleep"}
    lay.addWidget(
        _label(
            f"Are you sure you want to {verbs[action]} the system?",
            wrap=True,
            align=Qt.AlignmentFlag.AlignCenter,
        )
    )
    lay.addStretch(1)

    def confirm() -> None:
        dlg.accept()
        on_confirm(action)

    row = QHBoxLayout()
    row.addStretch(1)
    yes_btn = QPushButton("Yes, proceed")
    yes_btn.setObjectName("danger")
    yes_btn.clicked.connect(confirm)
    cancel_btn = QPushButton("Cancel")
    cancel_btn.clicked.connect(dlg.reject)
    row.addWidget(yes_btn)
    row.addWidget(cancel_btn)
    row.addStretch(1)
    lay.addLayout(row)
    dlg.exec()


def confirm_clear_chat_dialog(parent: QWidget, on_confirm: Callable[[], None]) -> None:
    dlg = make_dialog(parent, "Clear Chat History", 340, 160)
    lay = QVBoxLayout(dlg)
    lay.setContentsMargins(16, 24, 16, 16)
    lay.addWidget(
        _label(
            "Clear all chat history? This cannot be undone.",
            wrap=True,
            align=Qt.AlignmentFlag.AlignCenter,
        )
    )
    lay.addStretch(1)

    def confirm() -> None:
        dlg.accept()
        on_confirm()

    row = QHBoxLayout()
    row.addStretch(1)
    yes_btn = QPushButton("Clear History")
    yes_btn.setObjectName("danger")
    yes_btn.clicked.connect(confirm)
    cancel_btn = QPushButton("Cancel")
    cancel_btn.clicked.connect(dlg.reject)
    row.addWidget(yes_btn)
    row.addWidget(cancel_btn)
    row.addStretch(1)
    lay.addLayout(row)
    dlg.exec()
