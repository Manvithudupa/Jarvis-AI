"""Local CPU wake-word detection for "Hey Jarvis".

Audio is processed entirely on-device. The detector holds the shared
microphone lock only while listening; it releases the device before
reporting a detection so the command recorder can start immediately.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voice.microphone import (
    MicrophoneBusy,
    MicrophoneLock,
    MicrophoneUnavailable,
    microphone_lock,
)

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280
# Live-mic testing showed the phrase often peaks between 0.30 and 0.46
# on this microphone before a louder attempt crosses 0.5. Two consecutive
# 0.30 frames still rejects isolated background spikes while accepting a
# normally spoken "Hey Jarvis".
DEFAULT_WAKE_MODEL = "hey_jarvis_v0.1"
DEFAULT_THRESHOLD = 0.30
DEFAULT_REQUIRED_HITS = 2
_REQUIRED_FILES = (
    "melspectrogram.onnx",
    "embedding_model.onnx",
)


class WakeWordError(Exception):
    code = "wake_word_error"


class WakeWordUnavailable(WakeWordError):
    code = "wake_word_unavailable"


class WakeWordDetector:
    """Listens for one wake phrase, then exits and frees the microphone."""

    def __init__(
        self,
        *,
        model_name: str = DEFAULT_WAKE_MODEL,
        threshold: float = DEFAULT_THRESHOLD,
        required_hits: int = DEFAULT_REQUIRED_HITS,
        cache_dir: Path | str | None = None,
        lock: MicrophoneLock | None = None,
        on_detected: Callable[[], None] | None = None,
        on_active: Callable[[bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        stream_factory=None,
        model_factory=None,
    ) -> None:
        self._model_name = (model_name or DEFAULT_WAKE_MODEL).strip()
        if self._model_name.endswith(".onnx"):
            self._model_name = self._model_name[: -len(".onnx")]
        self._threshold = max(0.0, min(float(threshold), 1.0))
        self._required_hits = max(1, min(int(required_hits), 10))
        self._cache_dir = (
            Path(cache_dir)
            if cache_dir is not None
            else Path(__file__).resolve().parent.parent
            / ".cache"
            / "openwakeword"
        )
        self._lock = lock or microphone_lock
        self._on_detected = on_detected
        self._on_active = on_active
        self._on_error = on_error
        self._stream_factory = stream_factory
        self._model_factory = model_factory

        self._model: Any = None
        self._model_lock = threading.Lock()
        self._thread_lock = threading.Lock()
        self._stream_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stream: Any = None
        self._stop_event = threading.Event()
        self._active = False

    @property
    def active(self) -> bool:
        with self._state_lock:
            return self._active

    @property
    def running(self) -> bool:
        with self._thread_lock:
            return bool(
                self._thread is not None and self._thread.is_alive()
            )

    def start(self) -> bool:
        """Start one detection pass. Returns False if already running."""
        with self._thread_lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop_event = threading.Event()
            self._thread = threading.Thread(
                target=self._run,
                name="jarvis-wake-word",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop(self, timeout: float = 3.0) -> None:
        """Stop listening and release the microphone."""
        self._stop_event.set()
        # Do not touch the PortAudio stream from this thread. It is owned by
        # the wake worker and is closed by its context manager there. Closing
        # a live stream from another thread can crash inside PortAudio.
        with self._thread_lock:
            thread = self._thread
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join(timeout)

    def _open_stream(self):
        kwargs = {
            "samplerate": SAMPLE_RATE,
            "channels": 1,
            "dtype": "int16",
            "blocksize": FRAME_SAMPLES,
        }
        if self._stream_factory is not None:
            return self._stream_factory(**kwargs)
        import sounddevice as sd

        return sd.InputStream(**kwargs)

    def _model_paths(self) -> tuple[Path, Path, Path]:
        return (
            self._cache_dir / f"{self._model_name}.onnx",
            self._cache_dir / "melspectrogram.onnx",
            self._cache_dir / "embedding_model.onnx",
        )

    def _load_model(self):
        with self._model_lock:
            if self._model is not None:
                model = self._model
            else:
                model_path, melspec_path, embedding_path = (
                    self._model_paths()
                )
                kwargs = {
                    "wakeword_models": [str(model_path)],
                    "inference_framework": "onnx",
                    "melspec_model_path": str(melspec_path),
                    "embedding_model_path": str(embedding_path),
                }

                if self._model_factory is not None:
                    model = self._model_factory(**kwargs)
                else:
                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                    missing = [
                        path.name
                        for path in (model_path, melspec_path, embedding_path)
                        if not path.is_file()
                    ]
                    if missing:
                        from openwakeword.utils import download_models

                        download_models(
                            model_names=[self._model_name],
                            target_directory=str(self._cache_dir),
                        )
                    missing = [
                        path.name
                        for path in (model_path, melspec_path, embedding_path)
                        if not path.is_file()
                    ]
                    if missing:
                        raise WakeWordUnavailable(
                            "Wake-word model files are missing: "
                            + ", ".join(missing)
                        )

                    from openwakeword.model import Model

                    model = Model(**kwargs)

                self._model = model

            reset = getattr(model, "reset", None)
            if callable(reset):
                try:
                    reset()
                except Exception as error:
                    logger.debug(
                        "Wake model reset failed error=%s",
                        type(error).__name__,
                    )
            return model

    def _run(self) -> None:
        detected = False
        peak_score = 0.0
        try:
            model = self._load_model()
            if self._stop_event.is_set():
                return

            with self._lock.hold("wake"):
                stream = self._open_stream()
                with self._stream_lock:
                    self._stream = stream

                import numpy as np

                with stream:
                    self._mark_active(True)
                    hits = 0
                    while not self._stop_event.is_set():
                        frame, overflowed = stream.read(FRAME_SAMPLES)
                        if overflowed:
                            logger.debug("Wake microphone overflow")
                        samples = np.asarray(
                            frame, dtype=np.int16
                        ).reshape(-1)
                        if samples.size == 0:
                            continue

                        scores = model.predict(samples)
                        score = max(
                            (float(value) for value in scores.values()),
                            default=0.0,
                        )
                        peak_score = max(peak_score, score)
                        if score >= self._threshold:
                            hits += 1
                            if hits >= self._required_hits:
                                detected = True
                                logger.info(
                                    "Wake word detected score=%.3f",
                                    peak_score,
                                )
                                break
                        else:
                            hits = 0
        except Exception as error:
            if not self._stop_event.is_set():
                logger.warning(
                    "Wake word listener failed error=%s",
                    type(error).__name__,
                )
                self._call(self._on_error, self._error_message(error))
        finally:
            with self._stream_lock:
                self._stream = None
            if detected:
                # Do not reuse the previous ONNX session after an activation.
                # openWakeWord's reset() can leave stale feature state in rare
                # cases, which otherwise makes the next activation go silent.
                self._drop_model()
            else:
                logger.info(
                    "Wake word listener ended without a match "
                    "peak_score=%.3f",
                    peak_score,
                )
            self._mark_active(False)

        if detected and not self._stop_event.is_set():
            self._call(self._on_detected)

    def _drop_model(self) -> None:
        with self._model_lock:
            model = self._model
            self._model = None
        close = getattr(model, "close", None)
        if callable(close):
            try:
                close()
            except Exception as error:
                logger.debug(
                    "Wake model cleanup failed error=%s",
                    type(error).__name__,
                )

    def _mark_active(self, active: bool) -> None:
        with self._state_lock:
            if self._active == active:
                return
            self._active = active
        logger.info(
            "Wake word listener %s", "armed" if active else "stopped"
        )
        self._call(self._on_active, active)

    @staticmethod
    def _error_message(error: Exception) -> str:
        if isinstance(error, ModuleNotFoundError):
            return (
                "Wake-word support isn't installed. Run "
                "pip install -r requirements.txt."
            )
        if isinstance(error, MicrophoneBusy):
            return "The microphone is already in use."
        if isinstance(error, MicrophoneUnavailable):
            return "I couldn't open the microphone for Hey Jarvis."
        return (
            "I couldn't start the Hey Jarvis wake word. Check the "
            "microphone and wake-word model."
        )

    @staticmethod
    def _call(callback: Callable[..., None] | None, *args) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception as error:
            logger.warning(
                "Wake word callback failed error=%s",
                type(error).__name__,
            )
