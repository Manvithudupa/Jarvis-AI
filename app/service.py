"""Assistant orchestration, independent of Qt.

The service owns the request lifecycle: duplicate suppression, routing,
confirmation, safe execution, history, and speech handoff. The UI only
renders ``ServiceReply`` values and state-change callbacks.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Final, Protocol

from ai.base import AIClient
from app.confirmations import (
    ConfirmationError,
    ConfirmationManager,
    ConfirmationPolicy,
    ConfirmationPreview,
    PendingConfirmation,
)
from app.history import ConversationHistory
from app.models import (
    AssistantState,
    DeleteGmailDraftArgs,
    Intent,
    IntentCall,
    SendGmailDraftArgs,
    ToolResult,
)
from app.router import Router, RoutingError
from app.state import InvalidStateTransition, StateMachine
from config import Settings
from tools.gmail import GmailError, get_gmail_service
from tools.registry import ToolContext, ToolRegistry

logger = logging.getLogger(__name__)

DUPLICATE_WINDOW_SECONDS: Final[float] = 2.0
MAX_PENDING_CONFIRMATIONS: Final[int] = 8


class Speaker(Protocol):
    @property
    def enabled(self) -> bool: ...

    def speak(self, text: str) -> None: ...

    def stop(self) -> None: ...


class ReplyKind(StrEnum):
    ASSISTANT = "assistant"
    CONFIRMATION = "confirmation"
    ERROR = "error"
    DUPLICATE = "duplicate"


@dataclass(frozen=True, slots=True)
class ServiceReply:
    text: str
    kind: ReplyKind = ReplyKind.ASSISTANT
    call: IntentCall | None = None
    tool_result: ToolResult | None = None
    pending: PendingConfirmation | None = None
    error_code: str | None = None


@dataclass
class _RequestLocks:
    busy: bool = False
    last_fingerprint: str = ""
    last_completed: float = 0.0


class AssistantService:
    """One controlled entry point for every assistant request."""

    def __init__(
        self,
        *,
        settings: Settings,
        registry: ToolRegistry,
        ai_client: AIClient | None = None,
        speaker: Speaker | None = None,
        history: ConversationHistory | None = None,
        policy: ConfirmationPolicy | None = None,
        confirmations: ConfirmationManager | None = None,
        on_state_change: Callable[[AssistantState], None] | None = None,
        tool_services: dict[str, Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        duplicate_window_seconds: float = DUPLICATE_WINDOW_SECONDS,
    ) -> None:
        self._settings = settings
        self._registry = registry
        self._speaker = speaker
        self._history = history or ConversationHistory()
        self._policy = policy or ConfirmationPolicy()
        self._confirmations = confirmations or ConfirmationManager(
            self._policy,
            max_pending=MAX_PENDING_CONFIRMATIONS,
            clock=clock,
        )
        self._router = Router(
            ai_client,
            assistant_name=settings.assistant_name,
            user_name=settings.user_name,
        )
        self._state = StateMachine(on_change=on_state_change)
        self._tool_context = ToolContext(
            settings=settings,
            speaker=speaker,
            services=dict(tool_services or {}),
        )
        self._clock = clock
        self._duplicate_window = max(0.0, float(duplicate_window_seconds))
        self._locks = _RequestLocks()
        self._lock = threading.Lock()

    @property
    def state(self) -> AssistantState:
        return self._state.state

    @property
    def router(self) -> Router:
        return self._router

    def handle_text(
        self, message: str, *, from_voice: bool = False
    ) -> ServiceReply:
        original = (message or "").strip()
        if not original:
            return ServiceReply(
                "Type or say a command first.",
                kind=ReplyKind.ERROR,
                error_code="empty_input",
            )

        fingerprint = original.casefold()
        with self._lock:
            if self._locks.busy:
                return ServiceReply(
                    "I'm still working on the previous request.",
                    kind=ReplyKind.ERROR,
                    error_code="busy",
                )
            current_state = self._state.state
            if current_state is AssistantState.WAITING_FOR_CONFIRMATION:
                return ServiceReply(
                    "Please confirm or cancel the pending action first.",
                    kind=ReplyKind.ERROR,
                    error_code="confirmation_pending",
                )
            if (
                current_state is AssistantState.LISTENING
                or (
                    current_state is AssistantState.TRANSCRIBING
                    and not from_voice
                )
                or current_state
                in {
                    AssistantState.THINKING,
                    AssistantState.RUNNING_TOOL,
                }
            ):
                return ServiceReply(
                    "I'm still busy with the previous request.",
                    kind=ReplyKind.ERROR,
                    error_code="busy",
                )
            now = self._clock()
            if (
                fingerprint == self._locks.last_fingerprint
                and now - self._locks.last_completed
                <= self._duplicate_window
            ):
                return ServiceReply(
                    "I just handled that request.",
                    kind=ReplyKind.DUPLICATE,
                    error_code="duplicate",
                )
            self._locks.busy = True

        try:
            if self._state.state is AssistantState.SPEAKING:
                self._interrupt_speech()

            self._history.add_user(original)
            try:
                self._state.transition(AssistantState.THINKING)
                call = self._router.route(
                    original,
                    history=self._history.recent_pairs(limit=4),
                )
            except RoutingError as error:
                return self._fail(str(error), error.code)

            if self._policy.requires_confirmation(call.intent):
                preview = None
                if call.intent in {
                    Intent.SEND_GMAIL_DRAFT,
                    Intent.DELETE_GMAIL_DRAFT,
                }:
                    prepared = self._prepare_draft_action(call)
                    if isinstance(prepared, ServiceReply):
                        return prepared
                    call, preview = prepared
                try:
                    pending = self._confirmations.create(
                        call, preview=preview
                    )
                except ConfirmationError as error:
                    return self._fail(str(error), error.code)
                self._state.transition(
                    AssistantState.WAITING_FOR_CONFIRMATION
                )
                return ServiceReply(
                    "Please review and confirm this action.",
                    kind=ReplyKind.CONFIRMATION,
                    call=call,
                    pending=pending,
                )

            return self._run_call(call)
        finally:
            with self._lock:
                self._locks.busy = False
                # Allow an immediate retry after a failure; only successful
                # requests (or a pending confirmation) suppress duplicates.
                if self._state.state is AssistantState.ERROR:
                    self._locks.last_fingerprint = ""
                    self._locks.last_completed = 0.0
                else:
                    self._locks.last_fingerprint = fingerprint
                    self._locks.last_completed = self._clock()

    def resolve_confirmation(
        self,
        confirmation_id: str,
        *,
        approved: bool,
        arguments: dict[str, Any] | None = None,
    ) -> ServiceReply:
        with self._lock:
            if self._locks.busy:
                return ServiceReply(
                    "I'm still working on the previous request.",
                    kind=ReplyKind.ERROR,
                    error_code="busy",
                )
            if self._state.state is not AssistantState.WAITING_FOR_CONFIRMATION:
                return ServiceReply(
                    "There is no pending action to confirm.",
                    kind=ReplyKind.ERROR,
                    error_code="no_pending_confirmation",
                )
            self._locks.busy = True

        try:
            pending = self._confirmations.peek(confirmation_id)
            cancelled = pending if not approved else None
            # Send and delete confirmations are display-only. Ignore any UI
            # payload so it cannot replace the draft id frozen in the preview.
            if (
                approved
                and pending is not None
                and pending.call.intent
                in {Intent.SEND_GMAIL_DRAFT, Intent.DELETE_GMAIL_DRAFT}
            ):
                arguments = None
            try:
                call = self._confirmations.resolve(
                    confirmation_id,
                    approved=approved,
                    arguments=arguments,
                )
            except ConfirmationError as error:
                if error.code == "invalid_arguments":
                    # Keep the token and the WAITING state so the UI can
                    # correct the fields.
                    return ServiceReply(
                        str(error),
                        kind=ReplyKind.ERROR,
                        pending=self._confirmations.peek(confirmation_id),
                        error_code=error.code,
                    )
                self._safe_transition(AssistantState.READY)
                return self._fail(str(error), error.code)

            if call is None:
                self._safe_transition(AssistantState.READY)
                if (
                    cancelled is not None
                    and cancelled.call.intent is Intent.SEND_GMAIL_DRAFT
                ):
                    message = "Cancelled. Nothing was sent."
                elif (
                    cancelled is not None
                    and cancelled.call.intent
                    is Intent.DELETE_GMAIL_DRAFT
                ):
                    message = "Cancelled. Nothing was deleted."
                else:
                    message = "Cancelled. Nothing was created."
                return ServiceReply(message, kind=ReplyKind.ASSISTANT)
            return self._run_call(call)
        finally:
            with self._lock:
                self._locks.busy = False

    def _prepare_draft_action(
        self, call: IntentCall
    ) -> ServiceReply | tuple[IntentCall, ConfirmationPreview]:
        """Resolve a draft and freeze its exact id before confirmation."""
        if call.intent is Intent.SEND_GMAIL_DRAFT:
            args_model = SendGmailDraftArgs
            title = "Send Gmail draft"
            action = None
        elif call.intent is Intent.DELETE_GMAIL_DRAFT:
            args_model = DeleteGmailDraftArgs
            title = "Delete Gmail draft"
            action = "Permanently delete this draft from Gmail."
        else:
            return self._fail(
                "I couldn't read that draft request.", "invalid_arguments"
            )

        args = call.arguments
        if not isinstance(args, (SendGmailDraftArgs, DeleteGmailDraftArgs)):
            return self._fail(
                "I couldn't read that draft request.", "invalid_arguments"
            )
        try:
            draft = get_gmail_service(self._tool_context).resolve_draft(
                draft_id=args.draft_id,
                draft_index=args.draft_index,
            )
        except GmailError as error:
            return self._fail(str(error), error.code)
        except Exception as error:
            logger.warning(
                "Could not select a Gmail draft error=%s",
                type(error).__name__,
            )
            return self._fail(
                "I couldn't read your Gmail drafts right now.",
                "gmail_unavailable",
            )

        draft_id = str(getattr(draft, "draft_id", "")).strip()
        if not draft_id:
            return self._fail(
                "I couldn't find that Gmail draft.", "gmail_draft_missing"
            )
        frozen_call = IntentCall(
            intent=call.intent,
            arguments=args_model(draft_id=draft_id),
            requires_confirmation=call.requires_confirmation,
        )
        body = str(getattr(draft, "body", "")).strip()
        if len(body) > 400:
            body = body[:397].rstrip() + "..."
        fields: list[tuple[str, str]] = []
        if action is not None:
            fields.append(("Action", action))
        fields.extend(
            (
                ("To", str(getattr(draft, "to", ""))),
                (
                    "Subject",
                    str(getattr(draft, "subject", "")) or "(no subject)",
                ),
                ("Body preview", body or "(no body)"),
            )
        )
        return frozen_call, ConfirmationPreview(
            title=title,
            fields=tuple(fields),
        )

    def stop_speaking(self) -> ServiceReply:
        """Stop audio immediately; safe to call from the UI thread."""
        if self._speaker is not None:
            try:
                self._speaker.stop()
            except Exception as error:
                logger.warning(
                    "Speaker stop failed error=%s", type(error).__name__
                )
        if self._state.state is AssistantState.SPEAKING:
            self._safe_transition(AssistantState.READY)
        return ServiceReply("Stopped speaking.", kind=ReplyKind.ASSISTANT)

    def on_speech_finished(self) -> None:
        """Called by the TTS thread when the spoken queue drains."""
        if self._state.state is AssistantState.SPEAKING:
            self._safe_transition(AssistantState.READY)

    def begin_listening(self) -> bool:
        """Enter LISTENING for a manual push-to-talk capture."""
        with self._lock:
            if self._locks.busy:
                return False
            if self._state.state not in {
                AssistantState.READY,
                AssistantState.ERROR,
            }:
                return False
            self._state.transition(AssistantState.LISTENING)
            return True

    def mark_transcribing(self) -> None:
        if self._state.state is AssistantState.LISTENING:
            self._state.transition(AssistantState.TRANSCRIBING)

    def cancel_voice_state(self) -> None:
        if self._state.state in {
            AssistantState.LISTENING,
            AssistantState.TRANSCRIBING,
        }:
            self._safe_transition(AssistantState.READY)

    def _run_call(self, call: IntentCall) -> ServiceReply:
        if call.intent is Intent.STOP_SPEAKING:
            self.stop_speaking()
            self._safe_transition(AssistantState.READY)
            return ServiceReply(
                "Stopped speaking.",
                kind=ReplyKind.ASSISTANT,
            )

        if call.intent is Intent.CHAT:
            text = str(getattr(call.arguments, "message", "")).strip()
            if not text:
                return self._fail(
                    "I don't have a reply for that.", "empty_chat_reply"
                )
            self._history.add_assistant(text)
            self._state.transition(AssistantState.SPEAKING)
            self._speak(text)
            return ServiceReply(text, call=call)

        self._state.transition(AssistantState.RUNNING_TOOL)
        result = self._registry.execute(
            call.intent,
            call.arguments,
            context=self._tool_context,
        )
        if not result.ok:
            return self._fail(
                result.message,
                result.error_code or "tool_error",
                tool_result=result,
            )

        self._history.add_assistant(result.history_text or result.message)
        self._state.transition(AssistantState.SPEAKING)
        self._speak(result.message)
        return ServiceReply(
            result.message,
            call=call,
            tool_result=result,
        )

    def _fail(
        self,
        message: str,
        code: str,
        *,
        tool_result: ToolResult | None = None,
    ) -> ServiceReply:
        # Keep the error visible in the HUD until the next request begins.
        self._safe_transition(AssistantState.ERROR)
        return ServiceReply(
            message,
            kind=ReplyKind.ERROR,
            tool_result=tool_result,
            error_code=code,
        )

    def _speak(self, text: str) -> None:
        speaker = self._speaker
        if speaker is None or not bool(getattr(speaker, "enabled", True)):
            self._safe_transition(AssistantState.READY)
            return
        try:
            started = speaker.speak(text)
        except Exception as error:
            logger.warning("Speech output failed error=%s", type(error).__name__)
            self._safe_transition(AssistantState.READY)
            return
        if started is False:
            # The speaker sanitized or rejected the text; nothing is playing.
            self._safe_transition(AssistantState.READY)

    def _interrupt_speech(self) -> None:
        if self._speaker is not None:
            try:
                self._speaker.stop()
            except Exception as error:
                logger.warning(
                    "Speaker stop failed error=%s", type(error).__name__
                )
        self._safe_transition(AssistantState.READY)

    def _safe_transition(self, state: AssistantState) -> None:
        try:
            self._state.transition(state)
        except InvalidStateTransition:
            logger.warning(
                "Ignored illegal state transition to %s", state.value
            )
