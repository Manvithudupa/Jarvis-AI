"""Reusable HUD widgets and presentation-only dialogs."""

from __future__ import annotations

import html
from datetime import datetime

from PyQt6.QtCore import QPointF, QSize, Qt
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from app.confirmations import PendingConfirmation
from app.models import Intent
from config import Settings
from ui import styles


class StatusIndicator(QWidget):
    """A small glowing dot with an uppercase label."""

    def __init__(self, label: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self._label = label.upper()
        self._color = color
        self.setFixedHeight(22)
        self.setMinimumWidth(118)
        self.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )

    def sizeHint(self) -> QSize:
        return QSize(126, 22)

    def set_state(self, label: str, color: str) -> None:
        self._label = label.upper()
        self._color = color
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        center = QPointF(7, self.height() / 2)

        glow = QColor(self._color)
        glow.setAlpha(45)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(glow)
        painter.drawEllipse(center, 8, 8)

        painter.setBrush(QColor(self._color))
        painter.drawEllipse(center, 3.5, 3.5)

        font = QFont("Segoe UI", 7)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor(styles.MUTED))
        painter.drawText(
            18,
            0,
            self.width() - 18,
            self.height(),
            Qt.AlignmentFlag.AlignVCenter
            | Qt.AlignmentFlag.AlignLeft,
            self._label,
        )


class MetricBar(QWidget):
    """A compact label + thin progress bar used by the system panel."""

    def __init__(self, name: str, color: str, parent=None) -> None:
        super().__init__(parent)
        self._name = name

        self._name_label = QLabel(name)
        self._name_label.setObjectName("fieldLabel")
        self._value_label = QLabel("--")
        self._value_label.setObjectName("statusValue")
        self._value_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
            | Qt.AlignmentFlag.AlignVCenter
        )

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(6)
        top.addWidget(self._name_label)
        top.addStretch(1)
        top.addWidget(self._value_label)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(5)
        self._bar.setStyleSheet(
            "QProgressBar { background-color: #0a1a24; border: none;"
            " border-radius: 3px; }"
            f"QProgressBar::chunk {{ background-color: {color};"
            " border-radius: 3px; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        layout.addLayout(top)
        layout.addWidget(self._bar)

    def set_value(self, value, display: str | None = None) -> None:
        if value is None:
            self._bar.setValue(0)
            self._value_label.setText(display or "--")
            return
        numeric = max(0, min(100, int(round(float(value)))))
        self._bar.setValue(numeric)
        self._value_label.setText(
            display if display is not None else f"{numeric}%"
        )


class TranscriptView(QTextBrowser):
    """Read-only transcript that escapes all message content."""

    def __init__(self, assistant_name: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("transcript")
        self._assistant_name = assistant_name
        self.setOpenExternalLinks(False)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.document().setMaximumBlockCount(360)
        self.setVerticalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )

    def add_message(self, role: str, text: str) -> None:
        palette = {
            "user": (styles.ORANGE, "YOU"),
            "assistant": (styles.CYAN, self._assistant_name),
            "system": (styles.MUTED, "SYSTEM"),
            "error": (styles.RED, "ALERT"),
        }
        color, label = palette.get(role, (styles.MUTED, "SYSTEM"))
        timestamp = datetime.now().strftime("%H:%M")
        safe = html.escape(str(text)[:4_000]).replace("\n", "<br>")
        self.append(
            '<div style="margin: 7px 2px;">'
            f'<span style="color:{color}; font-weight:700;">{label}</span>'
            f'&nbsp;&nbsp;<span style="color:#4f7180; font-size:8pt;">'
            f"{timestamp}</span><br>"
            f'<span style="color:{styles.TEXT};">{safe}</span>'
            "</div>"
        )
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    def add_welcome(self) -> None:
        self.add_message(
            "system",
            "Core online. Type a command or press MIC to speak.",
        )


class ConfirmationDialog(QDialog):
    """Presentation-only dialog; the service still validates every field."""

    def __init__(
        self,
        pending: PendingConfirmation,
        *,
        initial_values: dict | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setMinimumWidth(560)
        self._pending = pending
        self._values: dict[str, str] = {}

        args = pending.call.arguments
        initial = initial_values or {}
        is_draft = pending.call.intent is Intent.CREATE_GMAIL_DRAFT
        is_send = pending.call.intent is Intent.SEND_GMAIL_DRAFT
        is_delete = pending.call.intent is Intent.DELETE_GMAIL_DRAFT
        if is_send:
            window_title = "Send email"
        elif is_delete:
            window_title = "Delete draft"
        else:
            window_title = "Confirm action"
        self.setWindowTitle(window_title)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(12)

        title = QLabel("CONFIRMATION REQUIRED")
        title.setObjectName("section")
        layout.addWidget(title)

        if is_send:
            subtitle_text = (
                "Review the recipient and subject. Sending is permanent "
                "and cannot be undone."
            )
        elif is_delete:
            subtitle_text = (
                "Review the draft before it is permanently deleted. "
                "This cannot be undone."
            )
        elif is_draft:
            subtitle_text = (
                "Review the draft before it is created. Nothing is sent."
            )
        else:
            subtitle_text = "Review this action before it runs."
        subtitle = QLabel(subtitle_text)
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        if is_draft and hasattr(args, "to"):
            to_value = initial.get(
                "to", getattr(args, "to", "")
            )
            subject_value = initial.get(
                "subject", getattr(args, "subject", "")
            )
            body_value = initial.get(
                "body", getattr(args, "body", "")
            )

            layout.addWidget(self._field_label("To"))
            self._to = QLineEdit(to_value)
            self._to.setPlaceholderText("name@example.com")
            layout.addWidget(self._to)

            layout.addWidget(self._field_label("Subject"))
            self._subject = QLineEdit(subject_value)
            layout.addWidget(self._subject)

            layout.addWidget(self._field_label("Body"))
            self._body = QPlainTextEdit(body_value)
            self._body.setMinimumHeight(160)
            layout.addWidget(self._body)

            hint = QLabel(
                "Recipient must be a complete email address. "
                "The body cannot be empty."
            )
            hint.setObjectName("muted")
            hint.setWordWrap(True)
            layout.addWidget(hint)

            self._to.textChanged.connect(self._refresh)
            self._body.textChanged.connect(self._refresh)
        else:
            for field_name, field_value in pending.preview.fields:
                layout.addWidget(self._field_label(field_name))
                value = QLabel(str(field_value))
                value.setObjectName("statusValue")
                value.setWordWrap(True)
                layout.addWidget(value)
            self._to = None
            self._subject = None
            self._body = None

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("CANCEL")
        cancel.setObjectName("ghost")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)

        if self._to is not None:
            confirm_text = "CREATE DRAFT"
        elif is_send:
            confirm_text = "SEND EMAIL"
        elif is_delete:
            confirm_text = "DELETE DRAFT"
        else:
            confirm_text = "CONFIRM"
        self._confirm = QPushButton(confirm_text)
        self._confirm.setObjectName("primary")
        self._confirm.clicked.connect(self._accept)
        buttons.addWidget(self._confirm)
        layout.addLayout(buttons)

        if self._to is not None:
            self._refresh()

    @staticmethod
    def _field_label(text: str) -> QLabel:
        label = QLabel(text.upper())
        label.setObjectName("fieldLabel")
        return label

    def _refresh(self) -> None:
        to_value = self._to.text().strip() if self._to else ""
        body = self._body.toPlainText().strip() if self._body else ""
        valid_address = (
            "@" in to_value
            and "." in to_value.rsplit("@", 1)[-1]
            and " " not in to_value
        )
        if self._to is not None:
            self._confirm.setEnabled(bool(valid_address and body))

    def _accept(self) -> None:
        if self._to is not None:
            self._values = {
                "to": self._to.text().strip(),
                "subject": self._subject.text().strip(),
                "body": self._body.toPlainText().strip(),
            }
        self.accept()

    def values(self) -> dict[str, str]:
        return dict(self._values)


class SettingsDialog(QDialog):
    """Read-only configuration overview; secrets are never shown."""

    def __init__(self, settings: Settings, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("JARVIS settings")
        self.setModal(True)
        self.setMinimumWidth(500)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 22, 24, 22)
        layout.setSpacing(10)

        title = QLabel("SYSTEM CONFIGURATION")
        title.setObjectName("section")
        layout.addWidget(title)

        ai_status = (
            f"Gemini / {settings.ai_model}"
            if settings.ai_enabled
            else "Offline (add GEMINI_API_KEY and AI_MODEL to .env)"
        )
        rows = (
            ("AI PROVIDER", settings.ai_provider.upper()),
            ("AI STATUS", ai_status),
            ("SPEECH MODEL", f"{settings.stt_model} / {settings.stt_language}"),
            (
                "GMAIL CREDENTIALS",
                "credentials.json found"
                if settings.credentials_path.exists()
                else "Not configured",
            ),
            (
                "GMAIL AUTHORIZATION",
                "token.json found"
                if settings.token_path.exists()
                else "Authorization happens on first Gmail use",
            ),
            ("NEWS FEED", settings.news_rss_url),
            (
                "WAKE WORD",
                "Hey Jarvis (local CPU; enable HEY JARVIS in the top bar)",
            ),
        )
        for label, value in rows:
            row = QVBoxLayout()
            row.setSpacing(2)
            key = QLabel(label)
            key.setObjectName("fieldLabel")
            val = QLabel(str(value))
            val.setObjectName("statusValue")
            val.setWordWrap(True)
            row.addWidget(key)
            row.addWidget(val)
            layout.addLayout(row)

        separator = QFrame()
        separator.setObjectName("separator")
        layout.addWidget(separator)

        location = QLabel(str(settings.project_root))
        location.setObjectName("muted")
        location.setWordWrap(True)
        layout.addWidget(location)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        close = QPushButton("CLOSE")
        close.setObjectName("primary")
        close.clicked.connect(self.accept)
        buttons.addWidget(close)
        layout.addLayout(buttons)
