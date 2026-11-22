"""HUD color tokens and the application stylesheet."""

from __future__ import annotations

from app.models import AssistantState

CYAN = "#19e3ff"
CYAN_SOFT = "#7ff2ff"
ORANGE = "#ff9f43"
GREEN = "#3dff9a"
RED = "#ff5470"
TEXT = "#d7f6ff"
MUTED = "#6f97a8"
BG = "#04070d"
PANEL = "rgba(8, 20, 32, 214)"

COLORS = {
    "cyan": CYAN,
    "orange": ORANGE,
    "green": GREEN,
    "red": RED,
    "text": TEXT,
    "muted": MUTED,
    "bg": BG,
}

STATE_COLORS = {
    AssistantState.READY.value: CYAN,
    AssistantState.LISTENING.value: GREEN,
    AssistantState.TRANSCRIBING.value: CYAN,
    AssistantState.THINKING.value: CYAN,
    AssistantState.RUNNING_TOOL.value: ORANGE,
    AssistantState.WAITING_FOR_CONFIRMATION.value: ORANGE,
    AssistantState.SPEAKING.value: CYAN_SOFT,
    AssistantState.ERROR.value: RED,
}

ACTIVE_STATES = {
    AssistantState.LISTENING.value,
    AssistantState.TRANSCRIBING.value,
    AssistantState.THINKING.value,
    AssistantState.RUNNING_TOOL.value,
    AssistantState.WAITING_FOR_CONFIRMATION.value,
    AssistantState.SPEAKING.value,
}


def color_for_state(state: AssistantState | str) -> str:
    value = state.value if isinstance(state, AssistantState) else str(state)
    return STATE_COLORS.get(value, CYAN)


STYLESHEET = """
* {
    font-family: "Segoe UI", "Inter", sans-serif;
    color: #d7f6ff;
}
QMainWindow, QDialog {
    background-color: #04070d;
}
QWidget#root {
    background-color: #04070d;
}
QFrame#panel {
    background-color: rgba(8, 20, 32, 214);
    border: 1px solid rgba(25, 227, 255, 55);
    border-radius: 16px;
}
QFrame#subPanel {
    background-color: rgba(4, 12, 20, 180);
    border: 1px solid rgba(25, 227, 255, 35);
    border-radius: 12px;
}
QFrame#separator {
    background-color: rgba(25, 227, 255, 35);
    max-height: 1px;
    border: none;
}
QLabel {
    background: transparent;
}
QLabel#brand {
    color: #ecfeff;
    font-size: 24px;
    font-weight: 800;
}
QLabel#subtitle {
    color: #6f97a8;
    font-size: 8pt;
    font-weight: 600;
}
QLabel#section {
    color: #8fd8e8;
    font-size: 9pt;
    font-weight: 700;
}
QLabel#muted, QLabel#hint {
    color: #6f97a8;
    font-size: 9pt;
}
QLabel#state {
    color: #19e3ff;
    font-family: "Consolas", "Cascadia Mono", monospace;
    font-size: 13pt;
    font-weight: 700;
}
QLabel#fieldLabel {
    color: #7fb7c7;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#statusValue {
    color: #b9edf8;
    font-size: 9pt;
}
QLineEdit, QPlainTextEdit {
    background-color: #06121c;
    border: 1px solid #153b4b;
    border-radius: 9px;
    padding: 9px 11px;
    color: #e6fdff;
    selection-background-color: #19e3ff;
    selection-color: #041016;
}
QLineEdit:focus, QPlainTextEdit:focus {
    border: 1px solid #19e3ff;
}
QLineEdit:disabled, QPlainTextEdit:disabled {
    color: #44616d;
    border-color: #102a36;
}
QTextBrowser#transcript {
    background-color: #050f17;
    border: 1px solid rgba(25, 227, 255, 30);
    border-radius: 11px;
    padding: 10px;
    font-size: 10.5pt;
}
QPushButton {
    background-color: #0a1d29;
    border: 1px solid #1c5265;
    border-radius: 9px;
    padding: 8px 15px;
    color: #bdeff8;
    font-weight: 600;
}
QPushButton:hover {
    border-color: #19e3ff;
    background-color: #0d2937;
}
QPushButton:pressed {
    background-color: #123d4f;
}
QPushButton:disabled {
    color: #45616c;
    border-color: #102a36;
    background-color: #071119;
}
QPushButton#primary {
    background-color: #0c3746;
    border: 1px solid #19e3ff;
    color: #e9ffff;
}
QPushButton#primary:hover {
    background-color: #11556b;
}
QPushButton#ghost {
    background-color: transparent;
    border: 1px solid rgba(25, 227, 255, 45);
    color: #8fd8e8;
}
QPushButton#ghost:hover {
    border-color: #19e3ff;
    color: #e9ffff;
}
QPushButton#mic {
    background-color: #0a232f;
    border: 1px solid #1c5265;
    border-radius: 12px;
    padding: 13px;
    color: #bdeff8;
    font-family: "Consolas", monospace;
    font-weight: 700;
}
QPushButton#mic:hover {
    border-color: #19e3ff;
}
QPushButton#mic[listening="true"] {
    background-color: #3a151d;
    border: 1px solid #ff5470;
    color: #ffd6de;
}
QPushButton#toggle {
    background-color: transparent;
    border: 1px solid rgba(25, 227, 255, 45);
    color: #8fd8e8;
    font-size: 8pt;
    padding: 7px 11px;
}
QPushButton#toggle:checked {
    border-color: #3dff9a;
    color: #c9ffe4;
}
QCheckBox#wakeToggle {
    color: #5e7f8d;
    font-size: 8pt;
    spacing: 6px;
}
QCheckBox#wakeToggle::indicator {
    width: 12px;
    height: 12px;
    border: 1px solid #254a58;
    border-radius: 3px;
    background-color: #07131c;
}
QCheckBox#wakeToggle:checked {
    color: #3dff9a;
}
QCheckBox#wakeToggle::indicator:checked {
    border-color: #3dff9a;
    background-color: #3dff9a;
}
QProgressBar {
    background-color: #0a1a24;
    border: none;
    border-radius: 3px;
    min-height: 5px;
    max-height: 5px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #19e3ff;
    border-radius: 3px;
}
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #1d5a6d;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover {
    background: #19e3ff;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: transparent;
}
QToolTip {
    background-color: #06121c;
    color: #d7f6ff;
    border: 1px solid #19e3ff;
    padding: 5px;
}
"""
