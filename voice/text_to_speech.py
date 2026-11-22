"""Local text-to-speech on one dedicated thread with immediate stop.

pyttsx3 blocks while speaking, so it must never run on the Qt main thread.
This module owns exactly one worker thread. A fresh engine is created for
each utterance because this pyttsx3/SAPI build silently cancels all later
utterances when one engine is reused.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from collections.abc import Callable
from typing import Any

from config import redact

logger = logging.getLogger(__name__)

MAX_SPEECH_CHARS = 600
DEFAULT_RATE = 175
DEFAULT_VOLUME = 1.0


def sanitize_for_speech(text: str) -> str:
    """Never speak raw JSON, stack traces, URLs, or obvious secrets."""
    if not isinstance(text, str) or not text.strip():
        return ""

    value = redact(text)
    if "Traceback (most recent call last)" in value or 'File "' in value:
        return "Something went wrong. Please check the screen."

    stripped = value.strip()
    if (
        stripped.startswith("{")
        and stripped.endswith("}")
    ) or (
        stripped.startswith("[")
        and stripped.endswith("]")
    ):
        return ""

    value = re.sub(r"```.*?```", " ", value, flags=re.DOTALL)
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"https?://\S+", "link", value)
    value = re.sub(r"[*_#>]+", "", value)
    value = " ".join(value.split()).strip()

    if len(value) > MAX_SPEECH_CHARS:
        value = value[: MAX_SPEECH_CHARS - 3].rsplit(" ", 1)[0]
        value = value.rstrip(" ,.;:") + "..."
    return value


class TextToSpeech:
    """One queued, stop-interruptible pyttsx3 worker."""

    def __init__(
        self,
        *,
        rate: int = DEFAULT_RATE,
        volume: float = DEFAULT_VOLUME,
        enabled: bool = True,
        engine_factory=None,
        on_idle: Callable[[], None] | None = None,
    ) -> None:
        self._rate = max(80, min(int(rate), 300))
        self._volume = max(0.0, min(float(volume), 1.0))
        self._enabled = bool(enabled)
        self._engine_factory = engine_factory
        self._on_idle = on_idle

        self._pending: deque[str] = deque()
        self._condition = threading.Condition(threading.Lock())
        self._engine_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._engine: Any = None
        self._engine_failed = False
        self._thread: threading.Thread | None = None
        self._shutdown = False
        self._speaking = False
        self._stop_generation = 0

    @property
    def enabled(self) -> bool:
        with self._condition:
            return self._enabled

    @property
    def is_speaking(self) -> bool:
        with self._condition:
            return self._speaking

    def set_enabled(self, enabled: bool) -> None:
        with self._condition:
            self._enabled = bool(enabled)
        if not enabled:
            self.stop()

    def set_idle_callback(self, callback: Callable[[], None]) -> None:
        with self._condition:
            self._on_idle = callback

    def speak(self, text: str) -> bool:
        cleaned = sanitize_for_speech(text)
        if not cleaned:
            return False

        with self._condition:
            if (
                not self._enabled
                or self._shutdown
                or self._engine_failed
            ):
                return False
            self._pending.append(cleaned)
            self._condition.notify()

        self._ensure_thread()
        return True

    def stop(self) -> None:
        """Interrupt playback and drop everything queued."""
        with self._condition:
            was_speaking = self._speaking
            self._pending.clear()
            self._stop_generation += 1
            self._speaking = False
            self._condition.notify_all()
            # Never touch an idle SAPI engine; it is disposed after each
            # utterance, and stopping an idle engine can corrupt the next one.
            engine = self._engine if was_speaking else None

        if engine is not None:
            try:
                engine.stop()
            except Exception as error:
                logger.warning(
                    "TTS stop failed error=%s", type(error).__name__
                )

    def shutdown(self) -> None:
        with self._condition:
            self._shutdown = True
            self._pending.clear()
            self._condition.notify_all()
            engine = self._engine
            thread = self._thread

        if engine is not None:
            try:
                engine.stop()
            except Exception:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _ensure_thread(self) -> None:
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return
            with self._condition:
                if self._shutdown:
                    return
            self._thread = threading.Thread(
                target=self._run,
                name="jarvis-tts",
                daemon=True,
            )
            self._thread.start()

    def _create_engine(self):
        """Build a fresh engine; reused SAPI engines go silent after one."""
        with self._engine_lock:
            if self._engine_failed:
                return None
            try:
                if self._engine_factory is not None:
                    engine = self._engine_factory()
                else:
                    import pyttsx3

                    engine = pyttsx3.init()
                engine.setProperty("rate", self._rate)
                engine.setProperty("volume", self._volume)
            except Exception as error:
                logger.error(
                    "TTS initialization failed error=%s",
                    type(error).__name__,
                )
                self._engine_failed = True
                return None
            return engine

    def _run(self) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._shutdown:
                    self._condition.wait()
                if self._shutdown:
                    return
                text = self._pending.popleft()
                generation = self._stop_generation

            engine = self._create_engine()
            if engine is None:
                self._emit_idle_if_drained()
                continue

            with self._condition:
                cancelled = (
                    self._shutdown
                    or generation != self._stop_generation
                )
                if not cancelled:
                    self._engine = engine
                    self._speaking = True
            if cancelled:
                engine = None
                self._emit_idle_if_drained()
                continue

            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as error:
                logger.error(
                    "TTS playback failed error=%s", type(error).__name__
                )
            finally:
                with self._condition:
                    self._speaking = False
                    if self._engine is engine:
                        self._engine = None
                # runAndWait() has finished, so the SAPI engine is idle.
                # Calling stop() here can corrupt SAPI's COM state and crash
                # the process later; only an explicit interruption does that.
                engine = None
                self._emit_idle_if_drained()

    def _emit_idle_if_drained(self) -> None:
        with self._condition:
            if self._pending or self._speaking:
                return
            callback = self._on_idle
        if callback is not None:
            try:
                callback()
            except Exception as error:
                logger.error(
                    "TTS idle callback failed error=%s",
                    type(error).__name__,
                )
