"""JARVIS Desktop Assistant entry point."""

from __future__ import annotations

import ctypes
import faulthandler
import logging
import os
import sys
from pathlib import Path

# PyQt6's Windows wheels bundle an older MSVC runtime in Qt6/bin. Loading
# that copy before ONNX Runtime mixes CRT heaps and can crash the process
# natively. Preload the system runtime before PyQt6 is imported so every
# extension binds to the same, newer runtime.
_PRELOADED_RUNTIME_DLLS: list[object] = []


def _preload_system_vc_runtime() -> None:
    if sys.platform != "win32":
        return
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    for name in (
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ):
        path = system32 / name
        if not path.is_file():
            continue
        try:
            _PRELOADED_RUNTIME_DLLS.append(ctypes.WinDLL(str(path)))
        except OSError:
            pass


_preload_system_vc_runtime()

from PyQt6.QtCore import QMetaObject, QThread, Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QApplication

from ai.base import AIError
from ai.gemini_client import GeminiClient
from config import Settings, load_settings, setup_logging
from tools.registry import registry
from ui.main_window import MainWindow
from ui.styles import STYLESHEET
from ui.worker import AssistantWorker

logger = logging.getLogger(__name__)
_CRASH_STREAM = None


def _enable_native_crash_logging(settings: Settings) -> None:
    """Write native crash stacks to a file for post-mortem diagnosis."""
    global _CRASH_STREAM
    try:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        _CRASH_STREAM = open(
            settings.logs_dir / "crash.log",
            "a",
            encoding="utf-8",
            buffering=1,
        )
    except OSError as error:
        logger.warning(
            "Native crash logging unavailable error=%s",
            type(error).__name__,
        )
        return
    faulthandler.enable(_CRASH_STREAM, all_threads=True)


def build_ai_client(settings: Settings) -> GeminiClient | None:
    """Create the cloud brain only when it is fully configured."""
    if not settings.ai_enabled:
        return None
    try:
        return GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.ai_model,
            assistant_name=settings.assistant_name,
            user_name=settings.user_name,
        )
    except AIError as error:
        logger.warning("Cloud AI disabled code=%s", error.code)
        return None


def main() -> int:
    settings = load_settings()
    setup_logging(settings)
    logger.info(
        "Starting %s; AI enabled=%s; Gmail credentials=%s",
        settings.assistant_name,
        settings.ai_enabled,
        settings.credentials_path.exists(),
    )

    _enable_native_crash_logging(settings)

    app = QApplication(sys.argv)
    app.setApplicationName("JARVIS Desktop Assistant")
    app.setOrganizationName("JARVIS")
    app.setStyle("Fusion")
    app.setFont(QFont("Segoe UI", 10))
    app.setStyleSheet(STYLESHEET)

    ai_client = build_ai_client(settings)
    worker = AssistantWorker(
        settings=settings, registry=registry, ai_client=ai_client
    )
    thread = QThread()
    worker.moveToThread(thread)
    thread.start()

    window = MainWindow(worker, thread, settings)
    window.show()

    try:
        return app.exec()
    finally:
        if thread.isRunning():
            # Teardown touches SAPI, PortAudio, and the wake model, so it
            # must run on the worker thread rather than the UI thread.
            QMetaObject.invokeMethod(
                worker,
                "shutdown_and_quit",
                Qt.ConnectionType.QueuedConnection,
            )
            if not thread.wait(10_000):
                thread.quit()
                thread.wait(2_000)


if __name__ == "__main__":
    raise SystemExit(main())
