"""Strict data models for the assistant's tool protocol.

Nothing in this module performs I/O. It exists to turn untrusted model
output into a small set of typed, validated calls, and to carry results
back to the service and UI.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    ValidationError,
    field_validator,
    model_validator,
)

MAX_AI_RESPONSE_CHARS: Final[int] = 8_000

# Newlines/tabs are allowed only in free-form bodies; everything else is
# rejected so control characters never reach a tool, URL, or the TTS engine.
_SINGLE_LINE_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_MULTILINE_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_FENCED_JSON = re.compile(
    r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE
)
_ALIAS_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+&()'-]{0,79}$")


class Intent(StrEnum):
    """Every action the AI is allowed to request. Nothing else runs."""

    CHAT = "chat"
    OPEN_APPLICATION = "open_application"
    OPEN_WEBSITE = "open_website"
    SEARCH_BROWSER = "search_browser"
    GET_NEWS = "get_news"
    GET_WEATHER = "get_weather"
    LIST_UNREAD_EMAILS = "list_unread_emails"
    READ_EMAIL = "read_email"
    LIST_GMAIL_DRAFTS = "list_gmail_drafts"
    CREATE_GMAIL_DRAFT = "create_gmail_draft"
    SEND_GMAIL_DRAFT = "send_gmail_draft"
    DELETE_GMAIL_DRAFT = "delete_gmail_draft"
    TAKE_SCREENSHOT = "take_screenshot"
    SET_VOLUME = "set_volume"
    MUTE_VOLUME = "mute_volume"
    SET_TIMER = "set_timer"
    LIST_TIMERS = "list_timers"
    CANCEL_TIMER = "cancel_timer"
    GET_SYSTEM_STATUS = "get_system_status"
    PLAY_YOUTUBE = "play_youtube"
    STOP_SPEAKING = "stop_speaking"


class AssistantState(StrEnum):
    """States surfaced by the HUD and enforced by the service."""

    READY = "ready"
    LISTENING = "listening"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    RUNNING_TOOL = "running_tool"
    WAITING_FOR_CONFIRMATION = "waiting_for_confirmation"
    SPEAKING = "speaking"
    ERROR = "error"


class _ArgsModel(BaseModel):
    """Base for tool arguments: no unknown keys, immutable once validated."""

    model_config = ConfigDict(extra="forbid", frozen=True)


def _clean_single_line(value: str) -> str:
    value = value.strip()
    if _SINGLE_LINE_CONTROL.search(value):
        raise ValueError("contains unsupported control characters")
    if not value:
        raise ValueError("must not be empty")
    return value


def _clean_multiline(value: str) -> str:
    value = value.strip()
    if _MULTILINE_CONTROL.search(value):
        raise ValueError("contains unsupported control characters")
    if not value:
        raise ValueError("must not be empty")
    return value


def _clean_optional_line(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    if _SINGLE_LINE_CONTROL.search(value):
        raise ValueError("contains unsupported control characters")
    return value or None


class ChatArgs(_ArgsModel):
    message: str = Field(min_length=1, max_length=2_000)

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        return _clean_multiline(value)


class OpenApplicationArgs(_ArgsModel):
    application: str = Field(min_length=1, max_length=80)

    @field_validator("application")
    @classmethod
    def _validate_application(cls, value: str) -> str:
        value = _clean_single_line(value)
        if not _ALIAS_RE.fullmatch(value):
            raise ValueError("must be an application alias, not a path")
        if "/" in value or "\\" in value or ".." in value:
            raise ValueError("must be an application alias, not a path")
        return value


class OpenWebsiteArgs(_ArgsModel):
    url: str = Field(min_length=8, max_length=2_048)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        value = _clean_single_line(value)
        if any(character.isspace() for character in value):
            raise ValueError("URL must not contain whitespace")
        parsed = urlparse(value)
        if parsed.scheme.lower() not in {"http", "https"}:
            raise ValueError("only http and https URLs are allowed")
        if not parsed.hostname:
            raise ValueError("URL must include a host")
        if parsed.username or parsed.password:
            raise ValueError("URLs with embedded credentials are not allowed")
        return value


class SearchBrowserArgs(_ArgsModel):
    query: str = Field(min_length=1, max_length=300)
    browser: str | None = Field(default=None, max_length=30)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _clean_single_line(value)

    @field_validator("browser")
    @classmethod
    def _validate_browser(cls, value: str | None) -> str | None:
        return _clean_optional_line(value)


class GetNewsArgs(_ArgsModel):
    limit: int = Field(default=5, ge=1, le=10)


class GetWeatherArgs(_ArgsModel):
    location: str | None = Field(default=None, max_length=100)

    @field_validator("location")
    @classmethod
    def _validate_location(cls, value: str | None) -> str | None:
        return _clean_optional_line(value)


class ListUnreadEmailsArgs(_ArgsModel):
    limit: int = Field(default=5, ge=1, le=10)


class ReadEmailArgs(_ArgsModel):
    index: int = Field(default=1, ge=1, le=50)
    unread_only: bool = True


class ListGmailDraftsArgs(_ArgsModel):
    limit: int = Field(default=10, ge=1, le=10)


class CreateGmailDraftArgs(_ArgsModel):
    """A draft preview.

    ``to`` may be a name ("Alex") while the user fills in the address in the
    confirmation dialog; the Gmail tool refuses to create a draft until it
    is a valid address.
    """

    to: str = Field(min_length=1, max_length=254)
    subject: str = Field(default="", max_length=200)
    body: str = Field(min_length=1, max_length=5_000)

    @field_validator("to")
    @classmethod
    def _validate_recipient(cls, value: str) -> str:
        value = _clean_single_line(value)
        if any(character in value for character in (",", ";")):
            raise ValueError("only one recipient is allowed")
        return value

    @field_validator("subject")
    @classmethod
    def _validate_subject(cls, value: str) -> str:
        value = value.strip()
        if _SINGLE_LINE_CONTROL.search(value):
            raise ValueError("contains unsupported control characters")
        return value

    @field_validator("body")
    @classmethod
    def _validate_body(cls, value: str) -> str:
        return _clean_multiline(value)


class _GmailDraftSelectorArgs(_ArgsModel):
    """Select a Gmail draft by its list position or exact id."""

    draft_id: str | None = Field(default=None, max_length=200)
    draft_index: int | None = Field(default=None, ge=1, le=10)

    @field_validator("draft_id")
    @classmethod
    def _validate_draft_id(cls, value: str | None) -> str | None:
        return _clean_optional_line(value)

    @model_validator(mode="after")
    def _only_one_selector(self) -> "_GmailDraftSelectorArgs":
        if self.draft_id is not None and self.draft_index is not None:
            raise ValueError("choose one draft selector")
        return self


class SendGmailDraftArgs(_GmailDraftSelectorArgs):
    """A draft to send.

    The service resolves the selector before confirmation and replaces it
    with the exact draft id, so a different draft cannot be substituted after
    the user approves the preview.
    """


class DeleteGmailDraftArgs(_GmailDraftSelectorArgs):
    """A draft to delete permanently after confirmation."""


class TakeScreenshotArgs(_ArgsModel):
    pass


class SetVolumeArgs(_ArgsModel):
    level: int = Field(ge=0, le=100)


class MuteVolumeArgs(_ArgsModel):
    muted: bool = True


class SetTimerArgs(_ArgsModel):
    duration_seconds: int = Field(ge=10, le=86_400)
    label: str | None = Field(default=None, max_length=60)

    @field_validator("label")
    @classmethod
    def _validate_label(cls, value: str | None) -> str | None:
        return _clean_optional_line(value)


class ListTimersArgs(_ArgsModel):
    pass


class CancelTimerArgs(_ArgsModel):
    timer_id: str | None = Field(default=None, max_length=32)

    @field_validator("timer_id")
    @classmethod
    def _validate_timer_id(cls, value: str | None) -> str | None:
        return _clean_optional_line(value)


class GetSystemStatusArgs(_ArgsModel):
    pass


class PlayYoutubeArgs(_ArgsModel):
    query: str = Field(min_length=1, max_length=200)

    @field_validator("query")
    @classmethod
    def _validate_query(cls, value: str) -> str:
        return _clean_single_line(value)


class StopSpeakingArgs(_ArgsModel):
    pass


INTENT_ARG_MODELS: Final[dict[Intent, type[BaseModel]]] = {
    Intent.CHAT: ChatArgs,
    Intent.OPEN_APPLICATION: OpenApplicationArgs,
    Intent.OPEN_WEBSITE: OpenWebsiteArgs,
    Intent.SEARCH_BROWSER: SearchBrowserArgs,
    Intent.GET_NEWS: GetNewsArgs,
    Intent.GET_WEATHER: GetWeatherArgs,
    Intent.LIST_UNREAD_EMAILS: ListUnreadEmailsArgs,
    Intent.READ_EMAIL: ReadEmailArgs,
    Intent.LIST_GMAIL_DRAFTS: ListGmailDraftsArgs,
    Intent.CREATE_GMAIL_DRAFT: CreateGmailDraftArgs,
    Intent.SEND_GMAIL_DRAFT: SendGmailDraftArgs,
    Intent.DELETE_GMAIL_DRAFT: DeleteGmailDraftArgs,
    Intent.TAKE_SCREENSHOT: TakeScreenshotArgs,
    Intent.SET_VOLUME: SetVolumeArgs,
    Intent.MUTE_VOLUME: MuteVolumeArgs,
    Intent.SET_TIMER: SetTimerArgs,
    Intent.LIST_TIMERS: ListTimersArgs,
    Intent.CANCEL_TIMER: CancelTimerArgs,
    Intent.GET_SYSTEM_STATUS: GetSystemStatusArgs,
    Intent.PLAY_YOUTUBE: PlayYoutubeArgs,
    Intent.STOP_SPEAKING: StopSpeakingArgs,
}

SUPPORTED_INTENTS: Final[tuple[Intent, ...]] = tuple(Intent)


class AIResponseEnvelope(BaseModel):
    """The only shape accepted from the AI: a single tool request."""

    model_config = ConfigDict(extra="forbid")

    intent: Intent
    arguments: dict[str, Any] = Field(default_factory=dict)
    requires_confirmation: StrictBool = False


@dataclass(frozen=True, slots=True)
class IntentCall:
    """A validated tool request. Arguments are an immutable pydantic model."""

    intent: Intent
    arguments: BaseModel
    requires_confirmation: bool = False

    @property
    def arguments_dict(self) -> dict[str, Any]:
        return self.arguments.model_dump()


class IntentValidationError(ValueError):
    """Untrusted model output could not become a safe tool call."""

    def __init__(
        self, message: str, *, code: str = "invalid_ai_response"
    ) -> None:
        super().__init__(message)
        self.code = code


class ToolResult(BaseModel):
    """A safe, speakable outcome returned by every tool."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    ok: bool
    message: str = Field(min_length=1, max_length=1_000)
    data: dict[str, Any] = Field(default_factory=dict)
    error_code: str | None = None
    # Safe replacement for the rolling AI context when ``message`` contains
    # private content (for example an email snippet).
    history_text: str | None = Field(default=None, max_length=300)

    @classmethod
    def success(
        cls,
        message: str,
        *,
        history_text: str | None = None,
        **data: Any,
    ) -> "ToolResult":
        return cls(
            ok=True,
            message=message,
            data=data,
            history_text=history_text,
        )

    @classmethod
    def failure(
        cls, message: str, code: str = "tool_error"
    ) -> "ToolResult":
        return cls(ok=False, message=message, error_code=code)


def parse_ai_response(raw: str) -> IntentCall:
    """Validate one AI response, or raise without executing anything."""
    if not isinstance(raw, str):
        raise IntentValidationError(
            "The assistant did not return text.", code="empty_ai_response"
        )
    candidate = raw.strip()
    if not candidate:
        raise IntentValidationError(
            "The assistant returned an empty response.",
            code="empty_ai_response",
        )
    if len(candidate) > MAX_AI_RESPONSE_CHARS:
        raise IntentValidationError(
            "The assistant's response was too large.", code="invalid_ai_response"
        )

    fenced = _FENCED_JSON.match(candidate)
    if fenced:
        candidate = fenced.group(1).strip()

    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        raise IntentValidationError(
            "The assistant's response was not valid JSON."
        ) from None

    if not isinstance(payload, dict):
        raise IntentValidationError(
            "The assistant's response was not a JSON object."
        )

    try:
        envelope = AIResponseEnvelope.model_validate(payload)
    except ValidationError as error:
        unknown_intent = any(
            item.get("loc", ())[:1] == ("intent",)
            and item.get("type") in {"enum", "literal_error"}
            for item in error.errors()
        )
        raise IntentValidationError(
            "The assistant requested an action that is not available."
            if unknown_intent
            else "The assistant's response did not match the expected format.",
            code="unknown_intent" if unknown_intent else "invalid_ai_response",
        ) from None

    args_model = INTENT_ARG_MODELS[envelope.intent]
    try:
        arguments = args_model.model_validate(envelope.arguments)
    except ValidationError:
        raise IntentValidationError(
            "The assistant's request was missing or contained invalid details.",
            code="invalid_arguments",
        ) from None

    return IntentCall(
        intent=envelope.intent,
        arguments=arguments,
        requires_confirmation=bool(envelope.requires_confirmation),
    )
