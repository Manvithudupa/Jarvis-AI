"""Confirmation policy and single-use confirmation tokens.

The AI's own ``requires_confirmation`` flag is advisory. This module owns
the decision, and a pending token must be approved before a sensitive tool
runs.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Final

from pydantic import ValidationError

from app.models import (
    CreateGmailDraftArgs,
    INTENT_ARG_MODELS,
    Intent,
    IntentCall,
)

# Only actions that create or change something outside the app need a
# confirmation. The AI cannot add to or remove from this set.
CONFIRMATION_INTENTS: Final[frozenset[Intent]] = frozenset(
    {
        Intent.CREATE_GMAIL_DRAFT,
        Intent.SEND_GMAIL_DRAFT,
        Intent.DELETE_GMAIL_DRAFT,
    }
)


class ConfirmationError(Exception):
    """A confirmation could not be created or resolved."""

    def __init__(
        self, message: str, *, code: str = "confirmation_error"
    ) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class ConfirmationPreview:
    """Read-only fields rendered by the UI's confirmation dialog."""

    title: str
    fields: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class PendingConfirmation:
    confirmation_id: str
    call: IntentCall
    preview: ConfirmationPreview
    expires_at: float


class ConfirmationPolicy:
    """Decides which intents require explicit user approval."""

    def __init__(
        self, intents: frozenset[Intent] = CONFIRMATION_INTENTS
    ) -> None:
        self._intents = intents

    def requires_confirmation(self, intent: Intent) -> bool:
        return intent in self._intents

    def preview(self, call: IntentCall) -> ConfirmationPreview:
        if call.intent is Intent.CREATE_GMAIL_DRAFT and isinstance(
            call.arguments, CreateGmailDraftArgs
        ):
            return ConfirmationPreview(
                title="Create Gmail draft",
                fields=(
                    ("To", call.arguments.to),
                    ("Subject", call.arguments.subject or "(no subject)"),
                    ("Body", call.arguments.body),
                ),
            )
        if call.intent is Intent.SEND_GMAIL_DRAFT:
            return ConfirmationPreview(
                title="Send Gmail draft",
                fields=(
                    ("Action", "Send the selected Gmail draft."),
                ),
            )
        if call.intent is Intent.DELETE_GMAIL_DRAFT:
            return ConfirmationPreview(
                title="Delete Gmail draft",
                fields=(
                    (
                        "Action",
                        "Permanently delete the selected Gmail draft.",
                    ),
                ),
            )
        return ConfirmationPreview(
            title=f"Confirm {call.intent.value.replace('_', ' ')}",
            fields=(("Action", call.intent.value),),
        )


class ConfirmationManager:
    """Stores short-lived, single-use approvals in memory."""

    def __init__(
        self,
        policy: ConfirmationPolicy | None = None,
        *,
        ttl_seconds: float = 300.0,
        max_pending: int = 8,
        clock: Callable[[], float] = time.monotonic,
        id_factory: Callable[[], str] | None = None,
    ) -> None:
        self._policy = policy or ConfirmationPolicy()
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._max_pending = max(1, int(max_pending))
        self._clock = clock
        self._id_factory = id_factory or (
            lambda: secrets.token_urlsafe(16)
        )
        self._pending: dict[str, PendingConfirmation] = {}
        self._lock = threading.Lock()

    def create(
        self,
        call: IntentCall,
        *,
        preview: ConfirmationPreview | None = None,
    ) -> PendingConfirmation:
        if not self._policy.requires_confirmation(call.intent):
            raise ConfirmationError(
                "That action does not need confirmation.",
                code="not_sensitive",
            )

        with self._lock:
            self._purge_locked()
            if len(self._pending) >= self._max_pending:
                raise ConfirmationError(
                    "There are too many pending confirmations. "
                    "Please resolve the existing ones first.",
                    code="too_many_pending",
                )
            pending = PendingConfirmation(
                confirmation_id=self._id_factory(),
                call=call,
                preview=preview or self._policy.preview(call),
                expires_at=self._clock() + self._ttl_seconds,
            )
            if pending.confirmation_id in self._pending:
                raise ConfirmationError(
                    "Could not create a unique confirmation.",
                    code="confirmation_error",
                )
            self._pending[pending.confirmation_id] = pending
            return pending

    def peek(self, confirmation_id: str) -> PendingConfirmation | None:
        with self._lock:
            self._purge_locked()
            return self._pending.get(confirmation_id)

    def resolve(
        self,
        confirmation_id: str,
        *,
        approved: bool,
        arguments: dict[str, Any] | None = None,
    ) -> IntentCall | None:
        """Consume a token; return the call to run, or None if denied."""
        with self._lock:
            self._purge_locked()
            pending = self._pending.get(confirmation_id)
            if pending is None:
                raise ConfirmationError(
                    "That confirmation has expired or was already used.",
                    code="not_found_or_expired",
                )

            call = pending.call
            if approved and arguments is not None:
                model = INTENT_ARG_MODELS[call.intent]
                try:
                    validated = model.model_validate(arguments)
                except ValidationError:
                    # Keep the token so the user can correct the fields.
                    raise ConfirmationError(
                        "Some of those details are invalid. Please fix them "
                        "and try again.",
                        code="invalid_arguments",
                    ) from None
                call = IntentCall(
                    intent=call.intent,
                    arguments=validated,
                    requires_confirmation=call.requires_confirmation,
                )

            self._pending.pop(confirmation_id, None)
            return call if approved else None

    def clear(self) -> None:
        with self._lock:
            self._pending.clear()

    def _purge_locked(self) -> None:
        now = self._clock()
        expired = [
            confirmation_id
            for confirmation_id, pending in self._pending.items()
            if pending.expires_at <= now
        ]
        for confirmation_id in expired:
            self._pending.pop(confirmation_id, None)
