"""The JARVIS HUD window. Presentation and wiring only."""

from __future__ import annotations

from PyQt6.QtCore import QSettings, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.models import AssistantState
from app.service import ReplyKind, ServiceReply
from config import Settings
from ui import styles
from ui.hud_widget import HudWidget
from ui.widgets import (
    ConfirmationDialog,
    MetricBar,
    SettingsDialog,
    StatusIndicator,
    TranscriptView,
)
from ui.worker import AssistantWorker

_BLOCKING_STATES = {
    AssistantState.LISTENING,
    AssistantState.TRANSCRIBING,
    AssistantState.THINKING,
    AssistantState.RUNNING_TOOL,
    AssistantState.WAITING_FOR_CONFIRMATION,
}


class MainWindow(QMainWindow):
    text_submitted = pyqtSignal(str)
    listen_requested = pyqtSignal()
    confirmation_resolved = pyqtSignal(str, bool, object)
    metrics_requested = pyqtSignal()
    wake_enabled_requested = pyqtSignal(bool)
    shutdown_requested = pyqtSignal()

    def __init__(
        self,
        worker: AssistantWorker,
        thread,
        settings: Settings,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._worker = worker
        self._thread = thread
        self._settings = settings
        self._qsettings = QSettings("JARVIS", "DesktopAssistant")

        self._state = AssistantState.READY
        self._busy = False
        self._listening = False
        self._pending = None
        self._draft_values: dict | None = None
        self._dialog_open = False
        self._closing = False
        self._wake_active = False

        self.setWindowTitle(
            f"{settings.assistant_name} // Desktop Assistant"
        )
        self.resize(1180, 760)
        self.setMinimumSize(1000, 690)

        self._build_ui()
        self._wire_signals()
        self._restore_state()
        self._refresh_status()
        self._refresh_controls()

        self._transcript.add_welcome()

        self._metrics_timer = QTimer(self)
        self._metrics_timer.setInterval(5_000)
        self._metrics_timer.timeout.connect(self.metrics_requested.emit)
        self._metrics_timer.start()
        self.metrics_requested.emit()

    # --- Layout --------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)

        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 20, 24, 20)
        outer.setSpacing(13)

        header = QHBoxLayout()
        header.setSpacing(12)
        brand_box = QVBoxLayout()
        brand_box.setSpacing(1)
        brand = QLabel(self._settings.assistant_name.upper())
        brand.setObjectName("brand")
        subtitle = QLabel("MARK VI  //  LOCAL DESKTOP INTELLIGENCE")
        subtitle.setObjectName("subtitle")
        brand_box.addWidget(brand)
        brand_box.addWidget(subtitle)
        header.addLayout(brand_box)
        header.addStretch(1)

        self._speaker_button = QPushButton("SPEAKER ON")
        self._speaker_button.setObjectName("toggle")
        self._speaker_button.setCheckable(True)
        self._speaker_button.setToolTip("Toggle spoken replies")
        header.addWidget(self._speaker_button)

        self._wake_toggle = QCheckBox("HEY JARVIS")
        self._wake_toggle.setObjectName("wakeToggle")
        self._wake_toggle.setToolTip(
            "Enable local wake-word listening. Say 'Hey Jarvis' while "
            "the assistant is idle, then speak your command."
        )
        header.addWidget(self._wake_toggle)

        self._settings_button = QPushButton("SETTINGS")
        self._settings_button.setObjectName("ghost")
        header.addWidget(self._settings_button)
        outer.addLayout(header)

        status_row = QHBoxLayout()
        status_row.setSpacing(10)
        self._ai_status = StatusIndicator("AI OFFLINE", styles.ORANGE)
        self._gmail_status = StatusIndicator("GMAIL SETUP", styles.MUTED)
        self._voice_status = StatusIndicator("VOICE LOCAL", styles.CYAN)
        status_row.addWidget(self._ai_status)
        status_row.addWidget(self._gmail_status)
        status_row.addWidget(self._voice_status)
        status_row.addStretch(1)
        session = QLabel("SESSION // LOCAL  ·  CPU-ONLY")
        session.setObjectName("muted")
        status_row.addWidget(session)
        outer.addLayout(status_row)

        separator = QFrame()
        separator.setObjectName("separator")
        outer.addWidget(separator)

        body = QHBoxLayout()
        body.setSpacing(16)

        left = QFrame()
        left.setObjectName("panel")
        left.setFixedWidth(368)
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(18, 16, 18, 16)
        left_layout.setSpacing(11)

        self._hud = HudWidget(self._settings.assistant_name)
        left_layout.addWidget(self._hud, 1)

        self._state_label = QLabel("READY")
        self._state_label.setObjectName("state")
        self._state_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(self._state_label)

        self._mic_button = QPushButton("MIC")
        self._mic_button.setObjectName("mic")
        self._mic_button.setMinimumHeight(50)
        self._mic_button.setToolTip(
            "Start voice input. Stops after 1.2 seconds of silence, or "
            "press again to stop and transcribe."
        )
        left_layout.addWidget(self._mic_button)

        metrics = QFrame()
        metrics.setObjectName("subPanel")
        metrics_layout = QVBoxLayout(metrics)
        metrics_layout.setContentsMargins(14, 12, 14, 12)
        metrics_layout.setSpacing(10)
        metric_title = QLabel("SYSTEM TELEMETRY")
        metric_title.setObjectName("section")
        metrics_layout.addWidget(metric_title)
        self._cpu_metric = MetricBar("CPU", styles.CYAN)
        self._ram_metric = MetricBar("RAM", styles.ORANGE)
        self._battery_metric = MetricBar("BATTERY", styles.GREEN)
        metrics_layout.addWidget(self._cpu_metric)
        metrics_layout.addWidget(self._ram_metric)
        metrics_layout.addWidget(self._battery_metric)
        left_layout.addWidget(metrics)

        core_note = QLabel("CLOUD REASONING  //  LOCAL TOOLS  //  NO SHELL")
        core_note.setObjectName("muted")
        core_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        left_layout.addWidget(core_note)
        body.addWidget(left)

        right = QFrame()
        right.setObjectName("panel")
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(18, 16, 18, 16)
        right_layout.setSpacing(11)

        transcript_header = QHBoxLayout()
        section = QLabel("TRANSCRIPT")
        section.setObjectName("section")
        transcript_header.addWidget(section)
        transcript_header.addStretch(1)
        secure = QLabel("VALIDATED TOOL PROTOCOL")
        secure.setObjectName("muted")
        transcript_header.addWidget(secure)
        right_layout.addLayout(transcript_header)

        self._transcript = TranscriptView(self._settings.assistant_name)
        right_layout.addWidget(self._transcript, 1)

        input_row = QHBoxLayout()
        input_row.setSpacing(9)
        self._input = QLineEdit()
        self._input.setPlaceholderText(
            "Type a command, e.g. 'open Chrome' or 'what's my battery?'"
        )
        self._input.setClearButtonEnabled(True)
        input_row.addWidget(self._input, 1)

        self._send_button = QPushButton("SEND")
        self._send_button.setObjectName("primary")
        self._send_button.setMinimumWidth(92)
        input_row.addWidget(self._send_button)
        right_layout.addLayout(input_row)

        hint = QLabel(
            "ENTER to send  ·  MIC for voice input  ·  "
            "HEY JARVIS when wake mode is on"
        )
        hint.setObjectName("hint")
        right_layout.addWidget(hint)
        body.addWidget(right, 1)

        outer.addLayout(body, 1)

    def _wire_signals(self) -> None:
        self._send_button.clicked.connect(self._send)
        self._input.returnPressed.connect(self._send)
        self._input.textChanged.connect(self._refresh_controls)
        self._mic_button.clicked.connect(self._toggle_listening)
        self._settings_button.clicked.connect(self._show_settings)

        self.text_submitted.connect(self._worker.submit_text)
        self.listen_requested.connect(self._worker.start_listening)
        self.confirmation_resolved.connect(
            self._worker.resolve_confirmation
        )
        self.metrics_requested.connect(self._worker.collect_metrics)
        self.wake_enabled_requested.connect(
            self._worker.set_wake_word_enabled
        )
        self.shutdown_requested.connect(
            self._worker.shutdown_and_quit
        )

        self._worker.state_changed.connect(self._on_state)
        self._worker.busy_changed.connect(self._on_busy)
        self._worker.listening_changed.connect(self._on_listening)
        self._worker.wake_listening_changed.connect(
            self._on_wake_listening
        )
        self._worker.reply_ready.connect(self._on_reply)
        self._worker.voice_transcript.connect(self._on_voice_transcript)
        self._worker.notice.connect(self._on_notice)
        self._worker.metrics_ready.connect(self._on_metrics)
        self._worker.timer_finished.connect(self._on_timer)

    def _restore_state(self) -> None:
        geometry = self._qsettings.value("geometry")
        if geometry is not None:
            self.restoreGeometry(geometry)

        saved_speaker = self._qsettings.value(
            "speaker_enabled", True, type=bool
        )
        self._speaker_button.setChecked(bool(saved_speaker))
        self._sync_speaker_label()
        self._worker.set_speaker_enabled(bool(saved_speaker))
        self._speaker_button.toggled.connect(
            self._on_speaker_toggled
        )

        saved_wake = self._qsettings.value(
            "wake_enabled", False, type=bool
        )
        self._wake_toggle.setChecked(bool(saved_wake))
        self._wake_toggle.toggled.connect(self._on_wake_toggled)
        if saved_wake:
            self.wake_enabled_requested.emit(True)

    def _refresh_status(self) -> None:
        if self._settings.ai_enabled:
            self._ai_status.set_state("AI LINK", styles.GREEN)
        else:
            self._ai_status.set_state("AI OFFLINE", styles.ORANGE)

        if self._settings.token_path.exists():
            self._gmail_status.set_state("GMAIL LINKED", styles.GREEN)
        elif self._settings.credentials_path.exists():
            self._gmail_status.set_state("GMAIL READY", styles.ORANGE)
        else:
            self._gmail_status.set_state("GMAIL SETUP", styles.MUTED)

        self._sync_voice_status()

    # --- Input ---------------------------------------------------------

    def _can_submit(self) -> bool:
        return (
            not self._busy
            and not self._listening
            and self._state not in _BLOCKING_STATES
        )

    def _refresh_controls(self) -> None:
        interactive = self._can_submit()
        self._input.setEnabled(interactive)
        self._send_button.setEnabled(
            interactive and bool(self._input.text().strip())
        )
        mic_enabled = self._listening or (
            not self._busy
            and self._state
            not in {
                AssistantState.TRANSCRIBING,
                AssistantState.THINKING,
                AssistantState.RUNNING_TOOL,
                AssistantState.WAITING_FOR_CONFIRMATION,
            }
        )
        self._mic_button.setEnabled(mic_enabled)
        self._mic_button.setText(
            "STOP LISTENING" if self._listening else "MIC"
        )
        self._mic_button.setProperty(
            "listening", "true" if self._listening else "false"
        )
        self._mic_button.style().unpolish(self._mic_button)
        self._mic_button.style().polish(self._mic_button)

    def _send(self) -> None:
        text = self._input.text().strip()
        if not text or not self._can_submit():
            return
        self._input.clear()
        self._transcript.add_message("user", text)
        self.text_submitted.emit(text)

    def _toggle_listening(self) -> None:
        if self._listening:
            self._worker.request_stop_listening()
            return
        if not self._can_submit():
            return
        self.listen_requested.emit()

    def _on_speaker_toggled(self, enabled: bool) -> None:
        self._sync_speaker_label()
        self._worker.set_speaker_enabled(enabled)
        self._qsettings.setValue("speaker_enabled", enabled)

    def _on_wake_toggled(self, enabled: bool) -> None:
        self._wake_active = False
        self._qsettings.setValue("wake_enabled", enabled)
        self._sync_voice_status()
        self._transcript.add_message(
            "system",
            "Wake word on. Say 'Hey Jarvis'."
            if enabled
            else "Wake word off.",
        )
        self.wake_enabled_requested.emit(enabled)

    def _on_wake_listening(self, active: bool) -> None:
        self._wake_active = bool(active)
        self._sync_voice_status()

    def _sync_voice_status(self) -> None:
        if self._wake_active:
            self._voice_status.set_state("HEY JARVIS", styles.GREEN)
        elif self._wake_toggle.isChecked():
            self._voice_status.set_state("WAKE STANDBY", styles.ORANGE)
        else:
            self._voice_status.set_state("VOICE LOCAL", styles.CYAN)

    def _sync_speaker_label(self) -> None:
        self._speaker_button.setText(
            "SPEAKER ON"
            if self._speaker_button.isChecked()
            else "SPEAKER OFF"
        )

    # --- Worker events -------------------------------------------------

    def _on_state(self, state_value: str) -> None:
        try:
            state = AssistantState(state_value)
        except ValueError:
            state = AssistantState.READY
        self._state = state
        self._hud.set_state(state)
        self._state_label.setText(state.value.replace("_", " ").upper())
        self._state_label.setStyleSheet(
            f"color: {styles.color_for_state(state)};"
        )
        self._refresh_controls()

    def _on_busy(self, busy: bool) -> None:
        self._busy = bool(busy)
        self._refresh_controls()

    def _on_listening(self, active: bool) -> None:
        self._listening = bool(active)
        if active:
            self._transcript.add_message(
                "system",
                "Microphone live. Speak now; recording stops after a pause.",
            )
        self._refresh_controls()

    def _on_voice_transcript(self, text: str) -> None:
        if text.strip():
            self._transcript.add_message("user", text.strip())

    def _on_reply(self, reply: ServiceReply | None) -> None:
        if reply is None:
            return

        if (
            reply.pending is not None
            and reply.kind is ReplyKind.CONFIRMATION
        ):
            self._pending = reply.pending
            self._draft_values = None
            self._transcript.add_message(
                "system", "Confirmation required before proceeding."
            )
            QTimer.singleShot(0, self._open_confirmation)
            return

        if (
            reply.pending is not None
            and reply.kind is ReplyKind.ERROR
        ):
            self._pending = reply.pending
            self._transcript.add_message("error", reply.text)
            QTimer.singleShot(0, self._open_confirmation)
            return

        role = "assistant"
        if reply.kind is ReplyKind.ERROR:
            role = "error"
        elif reply.kind is ReplyKind.DUPLICATE:
            role = "system"
        self._transcript.add_message(role, reply.text)
        self._pending = None
        if reply.kind is not ReplyKind.ERROR:
            self._draft_values = None

    def _on_notice(self, text: str, level: str) -> None:
        self._transcript.add_message(
            "error" if level == "error" else "system", text
        )

    def _on_metrics(self, metrics) -> None:
        if not isinstance(metrics, dict):
            metrics = {}
        self._cpu_metric.set_value(metrics.get("cpu_percent"))
        self._ram_metric.set_value(metrics.get("memory_percent"))
        battery = metrics.get("battery_percent")
        if battery is None:
            self._battery_metric.set_value(None, "N/A")
        else:
            suffix = "AC" if metrics.get("power_plugged") else "BAT"
            self._battery_metric.set_value(
                battery, f"{battery}% {suffix}"
            )

    def _on_timer(self, text: str) -> None:
        self._transcript.add_message("system", text)

    # --- Confirmation and settings -------------------------------------

    def _open_confirmation(self) -> None:
        if self._pending is None or self._dialog_open:
            return
        self._dialog_open = True
        pending = self._pending
        dialog = None
        try:
            dialog = ConfirmationDialog(
                pending,
                initial_values=self._draft_values,
                parent=self,
            )
            if dialog.exec() == QDialog.DialogCode.Accepted:
                values = dialog.values()
                self._draft_values = values or None
                self.confirmation_resolved.emit(
                    pending.confirmation_id, True, values or None
                )
            else:
                self._draft_values = None
                self.confirmation_resolved.emit(
                    pending.confirmation_id, False, None
                )
        finally:
            if dialog is not None:
                # Do not leave hidden modal dialogs parented to the HUD.
                dialog.deleteLater()
            self._dialog_open = False

    def _show_settings(self) -> None:
        SettingsDialog(self._settings, self).exec()
        self._refresh_status()

    def closeEvent(self, event) -> None:
        self._qsettings.setValue("geometry", self.saveGeometry())
        self._qsettings.setValue(
            "speaker_enabled", self._speaker_button.isChecked()
        )
        self._qsettings.setValue(
            "wake_enabled", self._wake_toggle.isChecked()
        )

        if self._thread.isRunning():
            if not self._closing:
                self._closing = True
                self._metrics_timer.stop()
                self._input.setEnabled(False)
                self._send_button.setEnabled(False)
                self._mic_button.setEnabled(False)
                self._state_label.setText("SHUTTING DOWN")
                self._transcript.add_message(
                    "system", "Stopping background work safely..."
                )
                self._thread.finished.connect(self._finish_close)
                self.shutdown_requested.emit()
            event.ignore()
            return

        super().closeEvent(event)

    def _finish_close(self) -> None:
        # QThread.finished can arrive just before isRunning() flips to
        # false. Poll briefly so closeEvent never destroys a live thread.
        if self._thread.isRunning():
            QTimer.singleShot(50, self._finish_close)
            return
        self._closing = False
        self.close()
