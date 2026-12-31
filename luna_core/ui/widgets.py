"""Reusable PyQt6 widgets and layout helpers."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from luna_core.brain.speech_format import markdown_to_html
from luna_core.ui.theme import BODY_PX, BUBBLE_MAX_WIDTH


def discard_widget(widget: QWidget) -> None:
    """Remove a widget right away (hidden + unparented) and free it when Qt is idle."""
    widget.hide()
    widget.setParent(None)
    widget.deleteLater()


def clear_layout(layout) -> None:
    while layout.count():
        item = layout.takeAt(0)
        widget = item.widget()
        if widget is not None:
            discard_widget(widget)
        elif item.layout() is not None:
            clear_layout(item.layout())


class ClickableRow(QWidget):
    """Overview row: icon + name on the left, a value on the right; emits clicked."""

    clicked = pyqtSignal()

    def __init__(self, icon: str, name: str, parent=None):
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.addWidget(QLabel(f"{icon}  {name}"))
        lay.addStretch(1)
        self.value = QLabel("—")
        self.value.setObjectName("overviewValue")
        lay.addWidget(self.value)

    def mousePressEvent(self, event):
        self.clicked.emit()
        super().mousePressEvent(event)


class ChatView(QScrollArea):
    """Scrollable list of chat bubbles, shared by the Home preview and the Chat page."""

    def __init__(self, limit: int | None = None, parent=None):
        super().__init__(parent)
        self._limit = limit
        self._rows: list[QWidget] = []
        self._bubbles: list[tuple[QLabel, int, int]] = []
        self._empty: QLabel | None = None
        self._pin = True
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        body.setObjectName("transparent")
        self._layout = QVBoxLayout(body)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(8)
        self._layout.addStretch(1)
        self.setWidget(body)
        self.verticalScrollBar().rangeChanged.connect(self._on_range_changed)
        self._show_empty()

    def _on_range_changed(self, _low, high) -> None:
        if self._pin:
            self.verticalScrollBar().setValue(high)

    def _show_empty(self) -> None:
        self._empty = QLabel("No messages yet — say hello!")
        self._empty.setObjectName("muted")
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._layout.insertWidget(0, self._empty)

    def _hide_empty(self) -> None:
        if self._empty is not None:
            discard_widget(self._empty)
            self._empty = None

    def _drop_row(self, row: QWidget) -> None:
        self._layout.removeWidget(row)
        discard_widget(row)

    def _bubble_width_for_viewport(self, natural: int, cap: int) -> int:
        vp_w = self.viewport().width()
        if vp_w > 60:
            avail = max(180, vp_w - 28)
            return max(48, min(cap, avail, natural))
        return max(48, min(cap, natural))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        for bubble, natural, cap in self._bubbles:
            bubble.setFixedWidth(self._bubble_width_for_viewport(natural, cap))

    def set_history(self, history) -> None:
        for row in self._rows:
            self._drop_row(row)
        self._rows.clear()
        self._bubbles.clear()
        if self._limit:
            history = history[-self._limit :]
        self._pin = True
        if not history:
            if self._empty is None:
                self._show_empty()
            return
        self._hide_empty()
        for entry in history:
            self._append_row(entry)

    def add_message(self, entry: dict) -> None:
        bar = self.verticalScrollBar()
        self._pin = bar.value() >= bar.maximum() - 40
        self._hide_empty()
        self._append_row(entry)
        if self._limit and len(self._rows) > self._limit:
            self._drop_row(self._rows.pop(0))
            if self._bubbles:
                self._bubbles.pop(0)

    def _append_row(self, entry: dict) -> None:
        row, bubble, natural, max_width = self._make_row(entry)
        self._layout.insertWidget(self._layout.count() - 1, row)
        self._rows.append(row)
        self._bubbles.append((bubble, natural, max_width))

    def _make_row(self, entry: dict) -> tuple[QWidget, QLabel, int, int]:
        role = entry.get("role", "luna")
        text = entry.get("text", "")
        bubble = QLabel()
        bubble.setObjectName(
            {
                "user": "bubbleUser",
                "system": "bubbleSystem",
                "error": "bubbleError",
            }.get(role, "bubbleLuna")
        )
        bubble.setWordWrap(True)
        if role == "luna":
            bubble.setTextFormat(Qt.TextFormat.RichText)
            bubble.setOpenExternalLinks(True)
            bubble.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
            bubble.setText(markdown_to_html(text))
            max_width = 420 if ("```" in text or len(text) > 120) else BUBBLE_MAX_WIDTH
        else:
            bubble.setTextFormat(Qt.TextFormat.PlainText)
            bubble.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            bubble.setText(text)
            max_width = BUBBLE_MAX_WIDTH

        font = bubble.font()
        font.setPixelSize(BODY_PX)
        metrics = QFontMetrics(font)
        natural = max((metrics.horizontalAdvance(line) for line in text.splitlines()), default=0) + 34
        bubble.setFixedWidth(self._bubble_width_for_viewport(natural, max_width))

        row = QWidget()
        lay = QHBoxLayout(row)
        lay.setContentsMargins(0, 0, 0, 0)
        if role == "user":
            lay.addStretch(1)
            lay.addWidget(bubble)
        else:
            lay.addWidget(bubble)
            lay.addStretch(1)
        return row, bubble, natural, max_width
