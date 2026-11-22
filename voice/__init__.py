"""Microphone, speech recognition, and speech synthesis."""

from voice.microphone import (
    AudioRecorder,
    MicrophoneBusy,
    MicrophoneError,
    MicrophoneLock,
    MicrophoneUnavailable,
    microphone_lock,
)
from voice.speech_to_text import STTError, STTUnavailable, SpeechToText
from voice.text_to_speech import (
    TextToSpeech,
    sanitize_for_speech,
)

__all__ = [
    "AudioRecorder",
    "MicrophoneBusy",
    "MicrophoneError",
    "MicrophoneLock",
    "MicrophoneUnavailable",
    "STTError",
    "STTUnavailable",
    "SpeechToText",
    "TextToSpeech",
    "microphone_lock",
    "sanitize_for_speech",
]
