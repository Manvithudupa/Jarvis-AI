"""Small, in-memory rolling conversation history.

History is capped in both turns and characters, is never persisted, and is
only used to give the AI a little context. Email bodies are never stored.
"""

from __future__ import annotations

import threading

from collections.abc import Sequence


class ConversationHistory:
    def __init__(
        self,
        max_messages: int = 6,
        max_chars_per_message: int = 300,
    ) -> None:
        self._max_messages = max(1, int(max_messages))
        self._max_chars = max(20, int(max_chars_per_message))
        self._items: list[tuple[str, str]] = []
        self._lock = threading.Lock()

    def add_user(self, text: str) -> None:
        self._add("user", text)

    def add_assistant(self, text: str) -> None:
        self._add("assistant", text)

    def _add(self, role: str, text: str) -> None:
        compact = " ".join(str(text).split()).strip()
        if not compact:
            return
        compact = compact[: self._max_chars]
        with self._lock:
            self._items.append((role, compact))
            if len(self._items) > self._max_messages:
                del self._items[: len(self._items) - self._max_messages]

    def recent_pairs(
        self, limit: int = 4
    ) -> tuple[tuple[str, str], ...]:
        if limit < 1:
            return ()
        with self._lock:
            return tuple(self._items[-limit:])

    def clear(self) -> None:
        with self._lock:
            self._items.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def items(self) -> Sequence[tuple[str, str]]:
        with self._lock:
            return tuple(self._items)
