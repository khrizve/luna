"""UI color constants, stylesheet builder, and QPalette builder."""

from __future__ import annotations

from PyQt6.QtGui import QColor, QPalette

from luna_core.config import THEMES

BG_DARK = "#07070f"
PANEL_BG = "#0e0e26"
PANEL_BG2 = "#161634"
PANEL_BORDER = "#332a66"
TEXT_LIGHT = "#e8e6fb"
TEXT_MUTED = "#8b86b8"

mode_colors = {
    "idle": "#9370db",
    "listening": "#00e5ff",
    "speaking": "#ff69b4",
    "executing": "#ffd76a",
    "confirm": "#ff4d4d",
}

UI_FONT_FAMILIES = ["Segoe UI", "Noto Sans", "DejaVu Sans", "Arial"]
BODY_PX = 13
BUBBLE_MAX_WIDTH = 340
CHAT_VIEW_LIMIT = 500

NAV_ITEMS = [
    ("home", "🏠", "Home"),
    ("chat", "💬", "Chat"),
    ("voice", "🎙", "Voice"),
    ("memories", "🧠", "Memories"),
    ("settings", "⚙", "Settings"),
]


def build_stylesheet(accent: str, accent2: str) -> str:
    """Application-wide stylesheet. Rebuilt whenever the theme changes."""
    return f"""
    QWidget {{ color: {TEXT_LIGHT}; font-size: {BODY_PX}px; }}
    QMainWindow, #center {{ background: {BG_DARK}; }}
    QDialog {{ background: {PANEL_BG}; }}
    QLabel {{ background: transparent; }}

    QScrollArea {{ background: transparent; border: none; }}
    #transparent, QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
    QScrollBar::handle:vertical {{ background: {PANEL_BORDER}; border-radius: 4px; min-height: 30px; }}
    QScrollBar::handle:vertical:hover {{ background: {accent}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}

    #sidebar {{ background: {PANEL_BG}; }}
    #rail {{ background: {PANEL_BG}; border-right: 1px solid {PANEL_BORDER}; }}
    #edgeStrip {{ background: {PANEL_BG}; border-left: 1px solid {PANEL_BORDER}; }}
    QSplitter::handle {{ background: transparent; width: 6px; }}
    QSplitter::handle:hover {{ background: {accent}; border-radius: 3px; }}
    QPushButton#collapseBtn {{ background: {PANEL_BG2}; border-radius: 8px; padding: 4px 8px; font-size: 12px; color: {TEXT_MUTED}; }}
    QPushButton#collapseBtn:hover {{ background: {accent}; color: #ffffff; }}
    #topBar {{ background: {PANEL_BG}; border: 1px solid {PANEL_BORDER}; border-radius: 14px; }}
    #pill {{ background: {PANEL_BG2}; border-radius: 10px; padding: 3px 10px; font-size: 11px; color: {TEXT_LIGHT}; }}
    #statCard {{ background: {PANEL_BG2}; border: 1px solid {PANEL_BORDER}; border-radius: 14px; }}
    #statCard:hover {{ border-color: {accent}; }}
    #stagePanel {{ background: {PANEL_BG}; border: 2px solid {PANEL_BORDER}; border-radius: 20px; }}
    #divider {{ background: {PANEL_BORDER}; border: none; min-height: 1px; max-height: 1px; }}
    #vDivider {{ background: {PANEL_BORDER}; border: none; min-width: 1px; max-width: 1px; }}
    #hero {{ background: {PANEL_BG}; border: 1px solid {PANEL_BORDER}; border-radius: 20px; }}
    #panel {{ background: {PANEL_BG}; border: 1px solid {PANEL_BORDER}; border-radius: 16px; }}
    #inner {{ background: {PANEL_BG2}; border-radius: 12px; }}
    #previewPanel {{ background: {PANEL_BG2}; border-radius: 16px; }}
    #inputBar {{ background: {PANEL_BG}; border: 1px solid {PANEL_BORDER}; border-radius: 20px; }}

    #brand {{ font-family: Georgia; font-size: 24px; font-weight: bold; color: {accent}; }}
    #brandSig {{ font-family: Georgia; font-size: 11px; font-style: italic; color: {accent}; }}
    #h1 {{ font-family: Georgia; font-size: 20px; font-weight: bold; }}
    #h2 {{ font-size: 13px; font-weight: bold; color: {TEXT_MUTED}; }}
    #greeting {{ font-family: Georgia; font-size: 22px; font-weight: bold; }}
    #profileName {{ font-size: 16px; font-weight: bold; }}
    #muted {{ color: {TEXT_MUTED}; font-size: 12px; }}
    #tiny {{ color: {TEXT_MUTED}; font-size: 10px; }}
    #quote {{ font-family: Georgia; font-size: 11px; font-style: italic; color: {TEXT_MUTED}; }}
    #sectionTitle {{ color: {accent}; font-size: 13px; font-weight: bold; }}
    #overviewValue {{ color: {accent2}; font-size: 11px; font-weight: bold; }}
    #infoValue {{ font-size: 11px; font-weight: bold; }}

    #bubbleUser, #bubbleLuna, #bubbleSystem, #bubbleError {{ border-radius: 14px; padding: 8px 12px; }}
    #bubbleUser {{ background: {accent}; color: #ffffff; }}
    #bubbleLuna {{ background: #1e1e44; border: 1px solid {PANEL_BORDER}; }}
    #bubbleSystem {{ background: #1e1e44; color: #ffd76a; border: 1px solid {PANEL_BORDER}; }}
    #bubbleError {{ background: #261428; color: #ff6b6b; border: 1px solid #5a2238; }}

    QPushButton {{ background: {PANEL_BG2}; border: none; border-radius: 10px; padding: 8px 16px; }}
    QPushButton:hover {{ background: {PANEL_BORDER}; }}
    QPushButton#primary {{ background: {accent}; color: #ffffff; }}
    QPushButton#primary:hover {{ background: {accent2}; }}
    QPushButton#danger {{ background: #a83232; color: #ffffff; }}
    QPushButton#danger:hover {{ background: #c94040; }}
    QPushButton#nav {{ background: transparent; text-align: left; padding: 11px 14px; }}
    QPushButton#nav:hover {{ background: {PANEL_BORDER}; }}
    QPushButton#nav:checked {{ background: {accent}; color: #ffffff; }}
    QPushButton#railNav {{ background: transparent; border-radius: 12px; padding: 9px 4px; font-size: 11px; color: {TEXT_MUTED}; }}
    QPushButton#railNav:hover {{ background: {PANEL_BORDER}; color: {TEXT_LIGHT}; }}
    QPushButton#railNav:checked {{ background: {accent}; color: #ffffff; font-weight: bold; }}
    QPushButton#railPower {{ background: {PANEL_BG2}; border-radius: 9px; padding: 6px 0; font-size: 12px; }}
    QPushButton#railPower:hover {{ background: {PANEL_BORDER}; }}
    QPushButton#chip {{ border-radius: 16px; padding: 6px 14px; font-size: 12px; }}
    QPushButton#qa {{ border-radius: 12px; padding: 8px 14px; font-size: 12px; }}
    QPushButton#qa:checked {{ background: {accent}; color: #ffffff; }}
    QPushButton#appBtn {{ text-align: left; padding: 9px 14px; }}
    QPushButton#roundBtn {{ border-radius: 21px; padding: 0; font-size: 15px; }}
    QPushButton#roundBtnSmall {{ border-radius: 18px; padding: 0; font-size: 14px; }}
    QPushButton#roundBtnAccent {{ background: {accent}; color: #ffffff; border-radius: 21px; padding: 0; font-size: 15px; }}
    QPushButton#roundBtnAccent:hover {{ background: {accent2}; }}
    QPushButton#link {{ background: transparent; color: {accent2}; font-size: 11px; padding: 3px 10px; border-radius: 6px; }}
    QPushButton#link:hover {{ background: {PANEL_BORDER}; }}
    QPushButton#dangerLink {{ background: transparent; color: #ff6b6b; font-size: 11px; padding: 3px 10px; border-radius: 6px; }}
    QPushButton#dangerLink:hover {{ background: #5a1414; }}
    QPushButton#powerShutdown {{ background: #3a0a0a; font-size: 11px; padding: 6px 4px; border-radius: 8px; }}
    QPushButton#powerShutdown:hover {{ background: #5a1414; }}
    QPushButton#powerRestart {{ background: #2a2a0a; font-size: 11px; padding: 6px 4px; border-radius: 8px; }}
    QPushButton#powerRestart:hover {{ background: #4a4a14; }}
    QPushButton#powerSleep {{ background: #0a1a3a; font-size: 11px; padding: 6px 4px; border-radius: 8px; }}
    QPushButton#powerSleep:hover {{ background: #14285a; }}

    QLineEdit, QPlainTextEdit {{ background: {PANEL_BG2}; border: none; border-radius: 10px; padding: 8px 10px;
        selection-background-color: {accent}; }}
    QLineEdit#chatEntry {{ background: transparent; padding: 0 8px; }}
    QComboBox {{ background: {PANEL_BG2}; border: none; border-radius: 8px; padding: 6px 12px; min-width: 160px; }}
    QComboBox QAbstractItemView {{ background: {PANEL_BG2}; border: 1px solid {PANEL_BORDER};
        selection-background-color: {accent}; outline: 0; }}
    QCheckBox {{ spacing: 10px; }}
    QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 2px solid {PANEL_BORDER};
        background: {PANEL_BG}; }}
    QCheckBox::indicator:checked {{ background: {accent}; border-color: {accent}; }}
    """


def build_palette(theme_name: str = "amethyst") -> QPalette:
    theme = THEMES.get(theme_name, THEMES["amethyst"])
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, BG_DARK),
        (QPalette.ColorRole.WindowText, TEXT_LIGHT),
        (QPalette.ColorRole.Base, PANEL_BG2),
        (QPalette.ColorRole.AlternateBase, PANEL_BG),
        (QPalette.ColorRole.Text, TEXT_LIGHT),
        (QPalette.ColorRole.Button, PANEL_BG2),
        (QPalette.ColorRole.ButtonText, TEXT_LIGHT),
        (QPalette.ColorRole.PlaceholderText, TEXT_MUTED),
        (QPalette.ColorRole.Highlight, theme["accent"]),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
    ):
        palette.setColor(role, QColor(color))
    return palette
