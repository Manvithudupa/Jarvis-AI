"""Single-capture microphone access for push-to-talk."""

from __future__ import annotations

import logging
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
DEFAULT_MAX_SECONDS = 15.0
AUTO_STOP_BLOCK_SAMPLES = 1_280
ENERGY_SPEECH_THRESHOLD = 0.015


class _SilenceGate:
    """Hands-free end-of-speech detection using local Silero VAD.

    Falls back to a conservative RMS gate when the optional VAD model is
    unavailable. The gate only decides when to stop recording; it never
    stores or transmits audio.
    """

    def __init__(
        self,
        *,
        vad_model_path: Path | str | None,
        silence_seconds: float,
        no_speech_seconds: float,
        threshold: float = 0.5,
    ) -> None:
        self._vad_model_path = (
            Path(vad_model_path) if vad_model_path is not None else None
        )
        self._silence_seconds = silence_seconds
        self._no_speech_seconds = no_speech_seconds
        self._threshold = threshold
        self._vad: Any = None
        self._vad_checked = False
        self._started_at: float | None = None
        self._last_speech_at: float | None = None
        self.heard_speech = False

    def _vad_score(self, samples) -> float:
        import numpy as np

        if not self._vad_checked:
            self._vad_checked = True
            if (
                self._vad_model_path is not None
                and self._vad_model_path.is_file()
            ):
                try:
                    from openwakeword.vad import VAD

                    self._vad = VAD(
                        model_path=str(self._vad_model_path),
                        n_threads=1,
                    )
                except Exception as error:
                    logger.warning(
                        "Voice activity detector unavailable; using level "
                        "fallback error=%s",
                        type(error).__name__,
                    )

        if self._vad is not None:
            try:
                pcm = (
                    np.clip(samples, -1.0, 1.0) * 32767.0
                ).astype(np.int16)
                return float(
                    self._vad.predict(
                        pcm, frame_size=max(1, pcm.shape[0])
                    )
                )
            except Exception as error:
                logger.debug(
                    "Voice activity prediction failed; using level "
                    "fallback error=%s",
                    type(error).__name__,
                )
                self._vad = None

        if samples.size == 0:
            return 0.0
        rms = float(np.sqrt(np.mean(np.square(samples))))
        return 1.0 if rms >= ENERGY_SPEECH_THRESHOLD else 0.0

    def update(self, samples, now: float) -> bool:
        if self._started_at is None:
            self._started_at = now

        if self._vad_score(samples) >= self._threshold:
            self.heard_speech = True
            self._last_speech_at = now

        if not self.heard_speech:
            return (
                now - self._started_at >= self._no_speech_seconds
            )

        last_speech = (
            self._last_speech_at
            if self._last_speech_at is not None
            else self._started_at
        )
        return now - last_speech >= self._silence_seconds


class MicrophoneError(Exception):
    code = "microphone_error"


class MicrophoneBusy(MicrophoneError):
    code = "microphone_busy"


class MicrophoneUnavailable(MicrophoneError):
    code = "microphone_unavailable"


class MicrophoneLock:
    """A non-blocking process-wide lock for the one active capture."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owner: str | None = None

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    @property
    def owner(self) -> str | None:
        return self._owner

    def acquire(self, owner: str = "command") -> None:
        if not self._lock.acquire(blocking=False):
            raise MicrophoneBusy("The microphone is already in use.")
        self._owner = owner

    def release(self) -> None:
        if self._lock.locked():
            self._owner = None
            self._lock.release()

    @contextmanager
    def hold(self, owner: str = "command"):
        self.acquire(owner)
        try:
            yield
        finally:
            self.release()


microphone_lock = MicrophoneLock()


class AudioRecorder:
    """Records mono float32 audio until a stop event or a hard time limit.

    The stream factory is injectable so tests never touch a real device.
    """

    def __init__(
        self,
        *,
        sample_rate: int = SAMPLE_RATE,
        max_seconds: float = DEFAULT_MAX_SECONDS,
        lock: MicrophoneLock | None = None,
        stream_factory=None,
    ) -> None:
        self._sample_rate = max(8_000, int(sample_rate))
        self._max_seconds = max(0.01, float(max_seconds))
        self._lock = lock or microphone_lock
        self._stream_factory = stream_factory

    def _open_stream(self, callback, block_size: int | None = None):
        kwargs = {
            "samplerate": self._sample_rate,
            "channels": 1,
            "dtype": "float32",
            "callback": callback,
        }
        if block_size is not None:
            kwargs["blocksize"] = int(block_size)
        if self._stream_factory is not None:
            return self._stream_factory(**kwargs)
        import sounddevice as sd

        return sd.InputStream(**kwargs)

    def record(
        self,
        stop_event: threading.Event | None = None,
        *,
        max_seconds: float | None = None,
        silence_seconds: float | None = None,
        no_speech_seconds: float = 6.0,
        vad_model_path: Path | str | None = None,
    ) -> Any:
        stop_event = stop_event or threading.Event()
        limit = (
            self._max_seconds
            if max_seconds is None
            else max(0.01, float(max_seconds))
        )
        gate = None
        if silence_seconds is not None:
            gate = _SilenceGate(
                vad_model_path=vad_model_path,
                silence_seconds=max(0.3, float(silence_seconds)),
                no_speech_seconds=max(0.5, float(no_speech_seconds)),
            )

        with self._lock.hold("manual"):
            try:
                import numpy as np
            except ImportError:
                raise MicrophoneUnavailable(
                    "Audio support isn't installed."
                ) from None

            frames: list[Any] = []

            def callback(indata, frame_count, time_info, status) -> None:
                if status:
                    logger.debug("Microphone status reported: %s", status)
                frames.append(indata.copy())
                if gate is not None and gate.update(
                    indata.reshape(-1).astype(np.float32, copy=False),
                    time.monotonic(),
                ):
                    stop_event.set()

            try:
                stream = self._open_stream(
                    callback,
                    AUTO_STOP_BLOCK_SAMPLES if gate is not None else None,
                )
                started = time.monotonic()
                with stream:
                    while (
                        not stop_event.is_set()
                        and time.monotonic() - started < limit
                    ):
                        stop_event.wait(0.05)
            except MicrophoneError:
                raise
            except Exception as error:
                logger.warning(
                    "Microphone unavailable error=%s", type(error).__name__
                )
                raise MicrophoneUnavailable(
                    "I couldn't access the microphone."
                ) from None

            if not frames:
                return np.zeros((0,), dtype=np.float32)
            if gate is not None and not gate.heard_speech:
                return np.zeros((0,), dtype=np.float32)
            return np.concatenate(frames, axis=0).astype(
                np.float32, copy=False
            ).reshape(-1)
