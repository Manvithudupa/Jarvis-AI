"""Offline voice layer tests."""

import threading
from types import SimpleNamespace

import numpy as np
import pytest

from voice.microphone import (
    AudioRecorder,
    MicrophoneBusy,
    MicrophoneLock,
    MicrophoneUnavailable,
    _SilenceGate,
)
from voice.speech_to_text import (
    STTError,
    STTUnavailable,
    SpeechToText,
)
from voice.text_to_speech import (
    TextToSpeech,
    sanitize_for_speech,
)
from voice.wake_word import WakeWordDetector


class _FakeStream:
    def __init__(self, callback, blocks: int = 2) -> None:
        self._callback = callback
        self._blocks = blocks

    def __enter__(self):
        for _ in range(self._blocks):
            self._callback(
                np.ones((160, 1), dtype=np.float32), 160, None, None
            )
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


def _recorder(lock: MicrophoneLock | None = None) -> AudioRecorder:
    return AudioRecorder(
        lock=lock or MicrophoneLock(),
        max_seconds=0.01,
        stream_factory=lambda **kwargs: _FakeStream(kwargs["callback"]),
    )


# --- Microphone --------------------------------------------------------


def test_microphone_lock_rejects_a_second_capture() -> None:
    lock = MicrophoneLock()
    lock.acquire("wake")
    try:
        assert lock.busy is True
        assert lock.owner == "wake"
        with pytest.raises(MicrophoneBusy):
            _recorder(lock).record(threading.Event())
    finally:
        lock.release()

    assert lock.busy is False


def test_recorder_returns_float_audio_and_releases_lock() -> None:
    lock = MicrophoneLock()
    recorder = _recorder(lock)

    audio = recorder.record(threading.Event())

    assert audio.shape == (320,)
    assert audio.dtype == np.float32
    assert lock.busy is False


def test_recorder_handles_missing_microphone() -> None:
    lock = MicrophoneLock()

    def failing_stream(**kwargs):
        raise OSError("no input device")

    recorder = AudioRecorder(
        lock=lock, max_seconds=0.01, stream_factory=failing_stream
    )

    with pytest.raises(MicrophoneUnavailable):
        recorder.record(threading.Event())

    assert lock.busy is False


def test_silence_gate_waits_for_speech_then_stops() -> None:
    gate = _SilenceGate(
        vad_model_path=None,
        silence_seconds=1.0,
        no_speech_seconds=3.0,
    )
    silence = np.zeros(1_280, dtype=np.float32)
    speech = np.full(1_280, 0.2, dtype=np.float32)

    assert gate.update(silence, 0.0) is False
    assert gate.update(silence, 1.0) is False
    assert gate.update(speech, 1.5) is False
    assert gate.heard_speech is True
    assert gate.update(silence, 2.0) is False
    assert gate.update(silence, 2.6) is True


def test_silence_gate_stops_when_nobody_speaks() -> None:
    gate = _SilenceGate(
        vad_model_path=None,
        silence_seconds=1.0,
        no_speech_seconds=3.0,
    )
    silence = np.zeros(1_280, dtype=np.float32)

    assert gate.update(silence, 0.0) is False
    assert gate.update(silence, 2.9) is False
    assert gate.update(silence, 3.1) is True
    assert gate.heard_speech is False


def test_manual_mic_uses_the_silence_auto_stop(monkeypatch, tmp_path) -> None:
    import ui.worker as worker_module
    from config import load_settings
    from tools.registry import ToolRegistry

    captured = {}

    class FakeRecorder:
        def record(self, stop_event, **options):
            captured.update(options)
            return np.zeros(0, dtype=np.float32)

    class FakeTTS:
        def set_idle_callback(self, callback) -> None:
            pass

        def stop(self) -> None:
            pass

        def shutdown(self) -> None:
            pass

    class FakeService:
        def __init__(self, **kwargs) -> None:
            pass

        def stop_speaking(self) -> None:
            pass

        def begin_listening(self) -> bool:
            return True

        def cancel_voice_state(self) -> None:
            pass

    monkeypatch.setattr(worker_module, "TextToSpeech", FakeTTS)
    monkeypatch.setattr(worker_module, "AssistantService", FakeService)

    settings = load_settings({}, root=tmp_path)
    worker = worker_module.AssistantWorker(
        settings=settings,
        registry=ToolRegistry(),
        ai_client=None,
    )
    worker._recorder = FakeRecorder()
    try:
        worker.start_listening()
    finally:
        worker.shutdown()

    assert captured["silence_seconds"] == 1.2
    assert captured["no_speech_seconds"] == 6.0
    assert captured["max_seconds"] == 12.0
    assert captured["vad_model_path"] == (
        settings.cache_dir / "openwakeword" / "silero_vad.onnx"
    )


# --- Speech to text ----------------------------------------------------


class _FakeWhisperModel:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        if self.fail:
            raise RuntimeError("model exploded")
        return (
            [
                SimpleNamespace(text=" Hello"),
                SimpleNamespace(text=" world "),
            ],
            SimpleNamespace(language="en"),
        )


def test_stt_loads_lazily_and_reuses_the_model(tmp_path) -> None:
    model = _FakeWhisperModel()
    factory_calls = []

    def factory(**kwargs):
        factory_calls.append(kwargs)
        return model

    stt = SpeechToText(
        model_name="tiny",
        language="en",
        cache_dir=tmp_path / "whisper",
        model_factory=factory,
    )
    assert stt.loaded is False

    text = stt.transcribe(np.ones(1_600, dtype=np.float32))
    assert text == "Hello world"
    assert stt.loaded is True

    stt.transcribe(np.ones(1_600, dtype=np.float32))

    assert len(factory_calls) == 1
    loaded = factory_calls[0]
    assert loaded["model_name"] == "tiny"
    assert loaded["device"] == "cpu"
    assert loaded["compute_type"] == "int8"
    assert loaded["cpu_threads"] == 4
    assert len(model.calls) == 2
    assert model.calls[0]["language"] == "en"
    assert model.calls[0]["vad_filter"] is True
    assert model.calls[0]["beam_size"] == 5
    assert model.calls[0]["best_of"] == 5
    assert "calculator" in model.calls[0]["hotwords"]


def test_stt_defaults_to_the_stronger_english_model(tmp_path) -> None:
    loaded = []

    def factory(**kwargs):
        loaded.append(kwargs)
        return _FakeWhisperModel()

    stt = SpeechToText(
        cache_dir=tmp_path / "whisper",
        model_factory=factory,
    )

    stt.transcribe(np.ones(1_600, dtype=np.float32))

    assert loaded[0]["model_name"] == "base.en"


def test_stt_skips_empty_audio_without_loading() -> None:
    calls = []

    def factory(**kwargs):
        calls.append(kwargs)
        return _FakeWhisperModel()

    stt = SpeechToText(model_factory=factory)

    assert stt.transcribe(np.zeros(0, dtype=np.float32)) == ""
    assert calls == []


def test_stt_reports_model_load_failure() -> None:
    def factory(**kwargs):
        raise RuntimeError("download failed")

    stt = SpeechToText(model_factory=factory)

    with pytest.raises(STTUnavailable):
        stt.transcribe(np.ones(100, dtype=np.float32))


def test_stt_reports_transcription_failure() -> None:
    stt = SpeechToText(
        model_factory=lambda **kwargs: _FakeWhisperModel(fail=True)
    )

    with pytest.raises(STTError) as caught:
        stt.transcribe(np.ones(100, dtype=np.float32))

    assert caught.value.code == "stt_error"


# --- Wake word ---------------------------------------------------------


class _FakeWakeModel:
    def __init__(self, scores) -> None:
        self._scores = iter(scores)
        self.resets = 0

    def predict(self, frame):
        return {"hey_jarvis_v0.1": next(self._scores, 0.0)}

    def reset(self) -> None:
        self.resets += 1


class _FakeWakeStream:
    def __init__(self) -> None:
        self.stopped = False
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def read(self, frame_count):
        return np.zeros((frame_count, 1), dtype=np.int16), False

    def stop(self) -> None:
        self.stopped = True

    def close(self) -> None:
        self.closed = True


def test_wake_word_detector_releases_microphone_before_triggering() -> None:
    lock = MicrophoneLock()
    model = _FakeWakeModel([0.1, 0.9, 0.9])
    stream = _FakeWakeStream()
    detected = threading.Event()
    active = []
    busy_at_detection = []
    active_at_detection = []
    errors = []

    def on_detected() -> None:
        busy_at_detection.append(lock.busy)
        active_at_detection.extend(active)
        detected.set()

    detector = WakeWordDetector(
        lock=lock,
        threshold=0.5,
        required_hits=2,
        model_factory=lambda **kwargs: model,
        stream_factory=lambda **kwargs: stream,
        on_detected=on_detected,
        on_active=active.append,
        on_error=errors.append,
    )
    try:
        assert detector.start() is True
        assert detected.wait(2.0)
        assert busy_at_detection == [False]
        assert active_at_detection == [True, False]
        assert lock.busy is False
        assert errors == []
        assert model.resets == 1
    finally:
        detector.stop()


def test_wake_word_detector_reports_startup_failure() -> None:
    lock = MicrophoneLock()
    failed = threading.Event()
    errors = []

    def failing_factory(**kwargs):
        raise RuntimeError("model unavailable")

    def on_error(message: str) -> None:
        errors.append(message)
        failed.set()

    detector = WakeWordDetector(
        lock=lock,
        model_factory=failing_factory,
        on_error=on_error,
    )
    try:
        assert detector.start() is True
        assert failed.wait(2.0)
        assert errors
        assert lock.busy is False
    finally:
        detector.stop()


def test_wake_word_detector_accepts_moderate_scores_by_default() -> None:
    lock = MicrophoneLock()
    detected = threading.Event()
    model = _FakeWakeModel([0.1, 0.31, 0.32])

    detector = WakeWordDetector(
        lock=lock,
        model_factory=lambda **kwargs: model,
        stream_factory=lambda **kwargs: _FakeWakeStream(),
        on_detected=detected.set,
    )
    try:
        assert detector.start() is True
        assert detected.wait(2.0)
        assert lock.busy is False
    finally:
        detector.stop()


def test_wake_word_detector_can_activate_again_after_detection() -> None:
    lock = MicrophoneLock()
    models = [
        _FakeWakeModel([0.1, 0.9, 0.9]),
        _FakeWakeModel([0.1, 0.9, 0.9]),
    ]
    created = []
    detections = []
    first = threading.Event()
    second = threading.Event()

    def model_factory(**kwargs):
        model = models.pop(0)
        created.append(model)
        return model

    def on_detected() -> None:
        detections.append(1)
        if len(detections) == 1:
            first.set()
        elif len(detections) == 2:
            second.set()

    detector = WakeWordDetector(
        lock=lock,
        model_factory=model_factory,
        stream_factory=lambda **kwargs: _FakeWakeStream(),
        on_detected=on_detected,
    )
    try:
        assert detector.start() is True
        assert first.wait(2.0)

        detector.stop()
        assert detector.active is False

        assert detector.start() is True
        assert second.wait(2.0)

        # A completed activation must not reuse the old ONNX instance.
        assert len(created) == 2
        assert all(model.resets == 1 for model in created)
        assert lock.busy is False
    finally:
        detector.stop()


# --- Text to speech ----------------------------------------------------


def test_sanitizer_never_speaks_json_or_tracebacks() -> None:
    assert sanitize_for_speech('{"intent": "chat", "arguments": {}}') == ""
    assert sanitize_for_speech("[1, 2, 3]") == ""
    assert (
        sanitize_for_speech('Traceback (most recent call last):\n  File "x"')
        == "Something went wrong. Please check the screen."
    )


def test_sanitizer_removes_markdown_urls_and_secrets() -> None:
    cleaned = sanitize_for_speech(
        "**Hello** `world` see https://example.com token=supersecret"
    )

    assert "*" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "link" in cleaned
    assert "supersecret" not in cleaned


def test_sanitizer_caps_speech_length() -> None:
    cleaned = sanitize_for_speech("word " * 300)

    assert len(cleaned) <= 600


class _FakeEngine:
    def __init__(self) -> None:
        self.said = []
        self.stopped = 0
        self.rate = None
        self.volume = None

    def setProperty(self, name, value):
        if name == "rate":
            self.rate = value
        elif name == "volume":
            self.volume = value

    def say(self, text):
        self.said.append(text)

    def runAndWait(self):
        return

    def stop(self):
        self.stopped += 1


def test_tts_speaks_sanitized_text_and_signals_idle() -> None:
    engine = _FakeEngine()
    idle = threading.Event()
    tts = TextToSpeech(
        engine_factory=lambda: engine, on_idle=idle.set
    )
    try:
        assert tts.speak("Hello **world**") is True
        assert idle.wait(2.0)
        assert engine.said == ["Hello world"]
        assert engine.rate == 175
        assert engine.volume == 1.0
    finally:
        tts.shutdown()


def test_tts_uses_a_fresh_engine_for_each_utterance() -> None:
    engines = []
    engines_lock = threading.Lock()
    idle_condition = threading.Condition()
    idle_count = 0

    def factory():
        engine = _FakeEngine()
        with engines_lock:
            engines.append(engine)
        return engine

    def on_idle() -> None:
        nonlocal idle_count
        with idle_condition:
            idle_count += 1
            idle_condition.notify_all()

    tts = TextToSpeech(engine_factory=factory, on_idle=on_idle)
    try:
        assert tts.speak("First") is True
        with idle_condition:
            assert idle_condition.wait_for(
                lambda: idle_count == 1, timeout=2.0
            )

        # This is what the microphone path does before each recording.
        tts.stop()

        assert tts.speak("Second") is True
        with idle_condition:
            assert idle_condition.wait_for(
                lambda: idle_count == 2, timeout=2.0
            )

        with engines_lock:
            snapshot = list(engines)
        assert len(snapshot) == 2
        assert [engine.said for engine in snapshot] == [
            ["First"],
            ["Second"],
        ]
        # Normal completion must not stop an already idle SAPI engine.
        assert all(engine.stopped == 0 for engine in snapshot)
    finally:
        tts.shutdown()


def test_tts_rejects_empty_sanitized_speech() -> None:
    engine = _FakeEngine()
    tts = TextToSpeech(engine_factory=lambda: engine)
    try:
        assert tts.speak('{"secret": "value"}') is False
    finally:
        tts.shutdown()

    assert engine.said == []


def test_tts_disabled_does_not_speak() -> None:
    engine = _FakeEngine()
    tts = TextToSpeech(
        engine_factory=lambda: engine, enabled=False
    )
    try:
        assert tts.speak("Hello") is False
        tts.set_enabled(True)
        idle = threading.Event()
        tts.set_idle_callback(idle.set)
        assert tts.speak("Hello") is True
        assert idle.wait(2.0)
        assert engine.said == ["Hello"]
    finally:
        tts.shutdown()


class _BlockingEngine(_FakeEngine):
    def __init__(self) -> None:
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def runAndWait(self):
        self.started.set()
        self.release.wait(2.0)


def test_tts_stop_is_immediate_and_drops_queued_speech() -> None:
    engine = _BlockingEngine()
    tts = TextToSpeech(engine_factory=lambda: engine)
    try:
        assert tts.speak("first") is True
        assert engine.started.wait(2.0)
        assert tts.speak("second") is True

        tts.stop()
        engine.release.set()

        assert engine.stopped >= 1
        assert "second" not in engine.said
    finally:
        engine.release.set()
        tts.shutdown()
