"""Thread-safe assistant state machine with explicit legal transitions."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from typing import Final

from app.models import AssistantState

logger = logging.getLogger(__name__)

ALLOWED_TRANSITIONS: Final[
    dict[AssistantState, frozenset[AssistantState]]
] = {
    AssistantState.READY: frozenset(
        {
            AssistantState.LISTENING,
            AssistantState.THINKING,
            AssistantState.SPEAKING,
            AssistantState.ERROR,
        }
    ),
    AssistantState.LISTENING: frozenset(
        {
            AssistantState.TRANSCRIBING,
            AssistantState.READY,
            AssistantState.ERROR,
        }
    ),
    AssistantState.TRANSCRIBING: frozenset(
        {
            AssistantState.THINKING,
            AssistantState.READY,
            AssistantState.ERROR,
        }
    ),
    AssistantState.THINKING: frozenset(
        {
            AssistantState.RUNNING_TOOL,
            AssistantState.WAITING_FOR_CONFIRMATION,
            AssistantState.SPEAKING,
            AssistantState.READY,
            AssistantState.ERROR,
        }
    ),
    AssistantState.RUNNING_TOOL: frozenset(
        {
            AssistantState.SPEAKING,
            AssistantState.READY,
            AssistantState.ERROR,
        }
    ),
    AssistantState.WAITING_FOR_CONFIRMATION: frozenset(
        {
            AssistantState.RUNNING_TOOL,
            AssistantState.READY,
            AssistantState.ERROR,
        }
    ),
    AssistantState.SPEAKING: frozenset(
        {AssistantState.READY, AssistantState.ERROR}
    ),
    AssistantState.ERROR: frozenset(
        {
            AssistantState.READY,
            AssistantState.THINKING,
            AssistantState.LISTENING,
        }
    ),
}


class InvalidStateTransition(RuntimeError):
    """A caller attempted an illegal move in the assistant lifecycle."""


class StateMachine:
    """Owns the current state and notifies one listener on each change."""

    def __init__(
        self,
        on_change: Callable[[AssistantState], None] | None = None,
    ) -> None:
        self._state = AssistantState.READY
        self._on_change = on_change
        self._lock = threading.Lock()

    @property
    def state(self) -> AssistantState:
        with self._lock:
            return self._state

    def transition(self, new_state: AssistantState) -> None:
        with self._lock:
            current = self._state
            if new_state == current:
                return
            if new_state not in ALLOWED_TRANSITIONS[current]:
                raise InvalidStateTransition(
                    f"Cannot move from {current.value} to {new_state.value}"
                )
            self._state = new_state

        listener = self._on_change
        if listener is not None:
            try:
                listener(new_state)
            except Exception as error:
                # A broken HUD callback must never break the assistant.
                logger.error(
                    "State listener failed error=%s", type(error).__name__
                )

    def reset(self) -> None:
        """Force READY; only for startup/shutdown recovery."""
        with self._lock:
            self._state = AssistantState.READY
