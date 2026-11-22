"""The single background worker bridging the Qt UI and the assistant core."""

from __future__ import annotations

import logging
import threading
import time

from PyQt6.QtCore import QObject, Qt, pyqtSignal, pyqtSlot

from ai.base import AIClient
from app.models import AssistantState
from app.service import AssistantService, ReplyKind, ServiceReply
from config import Settings
from tools.registry import ToolRegistry
from tools.system import collect_system_metrics
from tools.timers import TimerManager, TimerRecord
from voice.microphone import AudioRecorder, MicrophoneError
from voice.speech_to_text import STTError, SpeechToText
from voice.text_to_speech import TextToSpeech
from voice.wake_word import WakeWordDetector

logger = logging.getLogger(__name__)


class AssistantWorker(QObject):
    """All long-running work happens here, never on the Qt main thread."""

    state_changed = pyqtSignal(str)
    busy_changed = pyqtSignal(bool)
    listening_changed = pyqtSignal(bool)
    reply_ready = pyqtSignal(object)
    voice_transcript = pyqtSignal(str)
    notice = pyqtSignal(str, str)
    metrics_ready = pyqtSignal(object)
    timer_finished = pyqtSignal(str)
    wake_word_detected = pyqtSignal()
    wake_listening_changed = pyqtSignal(bool)
    wake_recheck = pyqtSignal()
    speech_idle = pyqtSignal()

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ToolRegistry,
        ai_client: AIClient | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._settings = settings
        self._shutdown = False
        self._wake_enabled = False
        self._wake_retry_after = 0.0

        self._wake_detector = WakeWordDetector(
            cache_dir=settings.cache_dir / "openwakeword",
            on_detected=self._notify_wake_detected,
            on_active=self._notify_wake_active,
            on_error=self._notify_wake_error,
        )
        self.wake_word_detected.connect(
            self._handle_wake_word,
            Qt.ConnectionType.QueuedConnection,
        )
        self.speech_idle.connect(
            self._handle_speech_idle,
            Qt.ConnectionType.QueuedConnection,
        )
        self.wake_recheck.connect(
            self._supervise_wake_word,
            Qt.ConnectionType.QueuedConnection,
        )

        self._tts = TextToSpeech()
        self._timer_manager = TimerManager(
            on_elapsed=self._on_timer_elapsed
        )
        self._service = AssistantService(
            settings=settings,
            registry=registry,
            ai_client=ai_client,
            speaker=self._tts,
            on_state_change=self._publish_state,
            tool_services={"timer_manager": self._timer_manager},
        )
        self._tts.set_idle_callback(self._notify_speech_idle)

        self._recorder = AudioRecorder()
        self._stt = SpeechToText(
            model_name=settings.stt_model,
            language=settings.stt_language,
            cache_dir=settings.cache_dir / "whisper",
            cpu_threads=4,
        )

        self._busy = False
        self._busy_lock = threading.Lock()
        self._listening = False
        self._listen_lock = threading.Lock()
        self._stop_event: threading.Event | None = None

        self._wake_supervisor_stop = threading.Event()
        self._wake_supervisor_thread = threading.Thread(
            target=self._run_wake_supervisor,
            name="jarvis-wake-supervisor",
            daemon=True,
        )
        self._wake_supervisor_thread.start()

    # --- UI-facing plain methods (safe to call from the UI thread) -----

    def request_stop_listening(self) -> None:
        with self._listen_lock:
            event = self._stop_event
        if event is not None:
            event.set()

    def is_listening(self) -> bool:
        with self._listen_lock:
            return self._listening

    def set_speaker_enabled(self, enabled: bool) -> None:
        self._tts.set_enabled(enabled)
        if not enabled:
            # TTS.stop() does not emit its idle callback, so clear the
            # service's SPEAKING state explicitly when audio is disabled.
            self._service.stop_speaking()
            self.speech_idle.emit()

    def shutdown(self) -> None:
        self._wake_supervisor_stop.set()
        supervisor = self._wake_supervisor_thread
        if (
            supervisor is not threading.current_thread()
            and supervisor.is_alive()
        ):
            supervisor.join(timeout=1.0)
        self._shutdown = True
        self._wake_enabled = False
        self._wake_detector.stop()
        self.request_stop_listening()
        self._timer_manager.shutdown()
        try:
            self._tts.shutdown()
        except Exception as error:
            logger.warning(
                "TTS shutdown failed error=%s", type(error).__name__
            )

    @pyqtSlot()
    def shutdown_and_quit(self) -> None:
        """Tear down audio and models on the worker thread, then quit."""
        try:
            self.shutdown()
        finally:
            thread = self.thread()
            if thread is not None:
                thread.quit()

    # --- Worker-thread slots -------------------------------------------

    @pyqtSlot(str)
    def submit_text(self, text: str) -> None:
        if not self._begin_processing():
            self.notice.emit(
                "Still working on the previous request.", "info"
            )
            return
        self._pause_wake_word()
        try:
            reply = self._service.handle_text(text)
            self._dispatch(reply)
        except Exception as error:
            logger.error(
                "Request failed error=%s", type(error).__name__
            )
            self.notice.emit(
                "Something went wrong while handling that request.",
                "error",
            )
        finally:
            self._end_processing()

    @pyqtSlot()
    def start_listening(self) -> None:
        self._listen()

    def _listen(self) -> None:
        if not self._begin_processing():
            self.notice.emit(
                "Still working on the previous request.", "info"
            )
            return

        self._pause_wake_word()
        stop_event = threading.Event()
        try:
            self._service.stop_speaking()
            if not self._service.begin_listening():
                if (
                    self._service.state
                    is AssistantState.WAITING_FOR_CONFIRMATION
                ):
                    message = "Finish the pending confirmation first."
                else:
                    message = "The assistant is busy right now."
                self.notice.emit(message, "info")
                return

            with self._listen_lock:
                self._stop_event = stop_event
                self._listening = True
            self.listening_changed.emit(True)

            audio = self._recorder.record(
                stop_event,
                max_seconds=12.0,
                silence_seconds=1.2,
                no_speech_seconds=6.0,
                vad_model_path=(
                    self._settings.cache_dir
                    / "openwakeword"
                    / "silero_vad.onnx"
                ),
            )
            with self._listen_lock:
                self._listening = False
                self._stop_event = None
            self.listening_changed.emit(False)

            if getattr(audio, "size", 0) == 0:
                self._service.cancel_voice_state()
                self.notice.emit("I didn't hear anything.", "info")
                return

            self._service.mark_transcribing()
            if not self._stt.loaded:
                self.notice.emit(
                    "Preparing the speech model. The first run downloads "
                    "a small CPU model.",
                    "info",
                )
            text = self._stt.transcribe(audio).strip()
            if not text:
                self._service.cancel_voice_state()
                self.notice.emit(
                    "I couldn't make out any speech.", "info"
                )
                return

            self.voice_transcript.emit(text)
            reply = self._service.handle_text(text, from_voice=True)
            self._dispatch(reply)
        except MicrophoneError as error:
            self._service.cancel_voice_state()
            self.notice.emit(str(error), "error")
        except STTError as error:
            self._service.cancel_voice_state()
            self.notice.emit(str(error), "error")
        except Exception as error:
            logger.error(
                "Voice request failed error=%s", type(error).__name__
            )
            self._service.cancel_voice_state()
            self.notice.emit(
                "Voice input failed. Please try again or type your command.",
                "error",
            )
        finally:
            with self._listen_lock:
                self._listening = False
                self._stop_event = None
            self.listening_changed.emit(False)
            self._end_processing()

    @pyqtSlot(bool)
    def set_wake_word_enabled(self, enabled: bool) -> None:
        if self._shutdown:
            return
        self._wake_enabled = bool(enabled)
        if not self._wake_enabled:
            self._wake_detector.stop()
            self.wake_listening_changed.emit(False)
            return
        self._wake_retry_after = 0.0
        self._resume_wake_word()

    @pyqtSlot()
    def _handle_wake_word(self) -> None:
        if self._shutdown or not self._wake_enabled:
            return
        if self._service.state not in {
            AssistantState.READY,
            AssistantState.ERROR,
        }:
            return
        self.notice.emit("Hey Jarvis detected. Listening...", "info")
        self._listen()

    @pyqtSlot()
    def _handle_speech_idle(self) -> None:
        if self._shutdown:
            return
        self._service.on_speech_finished()
        self._resume_wake_word()

    def _notify_speech_idle(self) -> None:
        self.speech_idle.emit()

    def _notify_wake_detected(self) -> None:
        self.wake_word_detected.emit()

    def _notify_wake_active(self, active: bool) -> None:
        if active:
            self._wake_retry_after = 0.0
        self.wake_listening_changed.emit(bool(active))

    def _notify_wake_error(self, message: str) -> None:
        logger.warning("Wake word unavailable: %s", message)
        # Avoid a tight retry loop that would spam the transcript.
        self._wake_retry_after = time.monotonic() + 10.0
        self.wake_listening_changed.emit(False)
        self.notice.emit(message, "error")

    def _run_wake_supervisor(self) -> None:
        while not self._wake_supervisor_stop.wait(2.0):
            self.wake_recheck.emit()

    @pyqtSlot()
    def _supervise_wake_word(self) -> None:
        """Re-arm the listener if an idle wake pass was left stopped."""
        if self._shutdown or not self._wake_enabled:
            return
        if self._wake_detector.running:
            return
        if time.monotonic() < self._wake_retry_after:
            return
        if self._resume_wake_word():
            logger.info("Wake word listener rearmed while idle")

    def _resume_wake_word(self) -> bool:
        if self._shutdown or not self._wake_enabled:
            return False
        with self._busy_lock:
            busy = self._busy
        if busy or self.is_listening():
            return False
        if self._service.state not in {
            AssistantState.READY,
            AssistantState.ERROR,
        }:
            return False
        if self._wake_detector.running:
            return False
        return self._wake_detector.start()

    def _pause_wake_word(self) -> None:
        self._wake_detector.stop()

    @pyqtSlot(str, bool, object)
    def resolve_confirmation(
        self, confirmation_id: str, approved: bool, arguments
    ) -> None:
        if not self._begin_processing():
            self.notice.emit(
                "Still working on the previous request.", "info"
            )
            return
        self._pause_wake_word()
        try:
            reply = self._service.resolve_confirmation(
                confirmation_id,
                approved=approved,
                arguments=arguments if isinstance(arguments, dict) else None,
            )
            self._dispatch(reply)
        except Exception as error:
            logger.error(
                "Confirmation failed error=%s", type(error).__name__
            )
            self.notice.emit(
                "Something went wrong while confirming that action.",
                "error",
            )
        finally:
            self._end_processing()

    @pyqtSlot()
    def collect_metrics(self) -> None:
        try:
            metrics = collect_system_metrics()
        except Exception as error:
            logger.warning(
                "Metrics collection failed error=%s",
                type(error).__name__,
            )
            metrics = {}
        self.metrics_ready.emit(metrics)

    # --- Internal ------------------------------------------------------

    def _begin_processing(self) -> bool:
        with self._busy_lock:
            if self._busy:
                return False
            self._busy = True
        self.busy_changed.emit(True)
        return True

    def _end_processing(self) -> None:
        with self._busy_lock:
            self._busy = False
        self.busy_changed.emit(False)
        self._resume_wake_word()

    def _dispatch(self, reply: ServiceReply) -> None:
        self.reply_ready.emit(reply)

    def _publish_state(self, state: AssistantState) -> None:
        self.state_changed.emit(state.value)

    def _on_timer_elapsed(self, record: TimerRecord) -> None:
        # Runs on a timer thread: only thread-safe calls and signals here.
        text = f"Timer finished: {record.label}."
        self.timer_finished.emit(text)
        if self._tts.enabled:
            self._tts.speak(text)
