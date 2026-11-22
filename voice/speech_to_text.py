"""CPU-friendly speech recognition with a lazily loaded, reused model."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

COMMAND_HOTWORDS = (
    "Jarvis commands: open calculator, open notepad, open chrome, "
    "open edge, open firefox, open brave, open visual studio code, "
    "open file explorer, take a screenshot, system status, weather, "
    "latest news, set a timer, read unread emails, stop speaking, "
    "mute, unmute"
)


class STTError(Exception):
    code = "stt_error"


class STTUnavailable(STTError):
    code = "stt_unavailable"


class SpeechToText:
    """Transcribes 16 kHz mono float audio using faster-whisper on CPU."""

    def __init__(
        self,
        *,
        model_name: str = "base.en",
        language: str = "en",
        cache_dir: Path | str | None = None,
        cpu_threads: int = 4,
        model_factory=None,
    ) -> None:
        self._model_name = (model_name or "base.en").strip()
        self._language = (language or "en").strip() or "en"
        self._cache_dir = Path(cache_dir) if cache_dir else None
        self._cpu_threads = max(1, min(int(cpu_threads), 8))
        self._model_factory = model_factory
        self._model: Any = None
        self._load_lock = threading.Lock()
        self._run_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _load_model(self):
        with self._load_lock:
            if self._model is not None:
                return self._model

            download_root = (
                str(self._cache_dir) if self._cache_dir is not None else None
            )
            try:
                if self._cache_dir is not None:
                    self._cache_dir.mkdir(parents=True, exist_ok=True)
                if self._model_factory is not None:
                    model = self._model_factory(
                        model_name=self._model_name,
                        device="cpu",
                        compute_type="int8",
                        download_root=download_root,
                        cpu_threads=self._cpu_threads,
                    )
                else:
                    from faster_whisper import WhisperModel

                    model = WhisperModel(
                        self._model_name,
                        device="cpu",
                        compute_type="int8",
                        download_root=download_root,
                        cpu_threads=self._cpu_threads,
                    )
            except Exception as error:
                logger.error(
                    "Speech model load failed error=%s",
                    type(error).__name__,
                )
                raise STTUnavailable(
                    "Speech recognition isn't available. Check the STT "
                    "model name and your connection for the first download."
                ) from None

            self._model = model
            return model

    def transcribe(self, audio) -> str:
        try:
            import numpy as np
        except ImportError:
            raise STTUnavailable(
                "Audio support isn't installed."
            ) from None

        samples = np.asarray(audio, dtype=np.float32).reshape(-1)
        if samples.size == 0:
            return ""

        model = self._load_model()
        with self._run_lock:
            try:
                segments, _info = model.transcribe(
                    samples,
                    language=self._language,
                    beam_size=5,
                    best_of=5,
                    vad_filter=True,
                    condition_on_previous_text=False,
                    without_timestamps=True,
                    hotwords=COMMAND_HOTWORDS,
                )
                pieces = []
                for segment in segments or ():
                    text = str(getattr(segment, "text", "")).strip()
                    if text:
                        pieces.append(text)
            except STTError:
                raise
            except Exception as error:
                logger.error(
                    "Transcription failed error=%s", type(error).__name__
                )
                raise STTError(
                    "I couldn't transcribe that recording."
                ) from None

        return " ".join(" ".join(pieces).split()).strip()
