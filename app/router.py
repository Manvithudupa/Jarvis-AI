"""Intent routing: validated cloud AI first, conservative local rules second.

The router never executes anything. It only produces a typed ``IntentCall``
whose arguments have already been validated by pydantic.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ValidationError

from ai.base import AIClient, AIError
from app.models import (
    CancelTimerArgs,
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    GetNewsArgs,
    GetSystemStatusArgs,
    GetWeatherArgs,
    Intent,
    IntentCall,
    ListGmailDraftsArgs,
    ListTimersArgs,
    ListUnreadEmailsArgs,
    MuteVolumeArgs,
    OpenApplicationArgs,
    OpenWebsiteArgs,
    PlayYoutubeArgs,
    ReadEmailArgs,
    SearchBrowserArgs,
    SendGmailDraftArgs,
    SetTimerArgs,
    SetVolumeArgs,
    StopSpeakingArgs,
    TakeScreenshotArgs,
)

logger = logging.getLogger(__name__)


class RoutingError(Exception):
    """The message could not become a safe action."""

    def __init__(self, message: str, *, code: str = "routing_error") -> None:
        super().__init__(message)
        self.code = code


_ADDRESS_PREFIX = re.compile(r"^(?:hey\s+)?jarvis\b[,:\s]*", re.IGNORECASE)
_PLEASE_PREFIX = re.compile(r"^(?:please\s+)+", re.IGNORECASE)
_PLEASE_SUFFIX = re.compile(r"[\s,]+please[.!?]*$", re.IGNORECASE)

_STOP_PHRASES = frozenset(
    {
        "stop speaking",
        "stop talking",
        "stop the speech",
        "stop audio",
        "be quiet",
        "silence",
        "shut up",
    }
)

_SEND_DRAFT_PHRASES = frozenset(
    {
        "send it",
        "send it now",
        "send this",
        "send this email",
        "send this draft",
        "send that",
        "send that email",
        "send that draft",
        "send the draft",
        "send the draft now",
        "send the draft email",
        "send the drafted email",
        "send the drafted mail",
        "send the email",
        "send the email draft",
        "send the mail",
        "send my draft",
        "send my email",
        "send the latest draft",
        "send the newest draft",
        "send my latest draft",
        "send my newest draft",
        "send the existing draft",
        "send my existing draft",
        "send the saved draft",
        "send my saved draft",
    }
)

_DELETE_DRAFT_PHRASES = frozenset(
    {
        "delete draft",
        "delete the draft",
        "delete this draft",
        "delete that draft",
        "delete my draft",
        "delete the drafted email",
        "delete the drafted mail",
        "delete the draft email",
        "delete the email draft",
        "delete my latest draft",
        "delete the latest draft",
        "delete my newest draft",
        "delete the newest draft",
        "delete my existing draft",
        "delete the existing draft",
        "delete my saved draft",
        "delete the saved draft",
        "delete my last draft",
        "delete the last draft",
        "delete the draft i just made",
        "delete the draft i just created",
        "delete the draft i just wrote",
        "remove draft",
        "remove the draft",
        "remove this draft",
        "remove that draft",
        "remove my draft",
        "remove the latest draft",
        "remove my latest draft",
        "remove the newest draft",
        "remove my newest draft",
    }
)

_LIST_DRAFT_PHRASES = frozenset(
    {
        "list drafts",
        "list my drafts",
        "list gmail drafts",
        "list my gmail drafts",
        "show drafts",
        "show my drafts",
        "show me my drafts",
        "show gmail drafts",
        "show my gmail drafts",
        "check my drafts",
        "check gmail drafts",
        "read my drafts",
        "my drafts",
        "gmail drafts",
        "what drafts do i have",
        "what's in my drafts",
        "what is in my drafts",
        "do i have any drafts",
        "any drafts",
    }
)

_DRAFT_INDEX_PATTERN = (
    r"\d{1,2}(?:st|nd|rd|th)?|first|second|third|fourth|fifth|sixth|"
    r"seventh|eighth|ninth|tenth"
)
_SEND_DRAFT_SELECTOR = re.compile(
    r"^send(?:\s+me)?\s+(?:my\s+|the\s+)?(?:draft\s+)?"
    r"(?:number\s+)?(?P<selector>" + _DRAFT_INDEX_PATTERN + r")"
    r"(?:\s+draft)?$"
)
_DELETE_DRAFT_SELECTOR = re.compile(
    r"^(?:delete|remove)(?:\s+me)?\s+(?:my\s+|the\s+)?"
    r"(?:draft\s+)?(?:number\s+)?(?P<selector>"
    + _DRAFT_INDEX_PATTERN
    + r")(?:\s+draft)?$"
)
_DRAFT_ORDINALS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
}


def _draft_index(raw_selector: str) -> int:
    numeric = re.match(r"\d+", raw_selector)
    return (
        int(numeric.group())
        if numeric is not None
        else _DRAFT_ORDINALS[raw_selector]
    )

_SYSTEM_PATTERNS = (
    re.compile(r"(?:what(?:'s| is) )?(?:my )?battery(?: (?:percentage|level))?"),
    re.compile(r"(?:what(?:'s| is) )?(?:my )?system (?:status|info)"),
    re.compile(r"(?:what(?:'s| is) )?(?:my )?(?:cpu|ram|memory) usage"),
    re.compile(r"how is my system(?: doing)?"),
)

_NEWS_PHRASES = frozenset(
    {
        "news",
        "latest news",
        "news headlines",
        "latest headlines",
        "headlines",
        "what's the news",
        "what is the news",
        "what's the latest news",
        "what is the latest news",
        "show me the news",
        "show me the latest news",
        "tell me the news",
        "tell me the latest news",
        "get news",
        "fetch news",
    }
)

_WEATHER_PATTERN = re.compile(
    r"(?:what(?:'s| is)|how(?:'s| is))? ?(?:the )?weather"
    r"(?: like)?(?: in (?P<location>.+))?",
    re.IGNORECASE,
)

_DURATION_PART = re.compile(
    r"(?P<value>\d+(?:\.\d+)?|[a-z]+) ?"
    r"(?P<unit>hours?|hrs?|minutes?|mins?|seconds?|secs?)",
    re.IGNORECASE,
)
_NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "ninety": 90,
    "a": 1,
    "an": 1,
    "half": 0.5,
}
_UNIT_SECONDS = {
    "hour": 3_600,
    "hr": 3_600,
    "minute": 60,
    "min": 60,
    "second": 1,
    "sec": 1,
}

_WEBSITE_SHORTCUTS = {
    "gmail": "https://mail.google.com/",
    "github": "https://github.com/",
    "youtube": "https://www.youtube.com/",
    "google": "https://www.google.com/",
}

_DOMAIN_PATTERN = re.compile(
    r"^(?:www\.)?[\w-]+(?:\.[\w-]+)+(?:/\S*)?$", re.IGNORECASE
)
_URL_SCHEME_PATTERN = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)
_UNSAFE_EXTENSIONS = (".exe", ".bat", ".cmd", ".ps1", ".py", ".vbs")

_SEARCH_PATTERN = re.compile(
    r"(?:search(?:\s+the\s+web)?|google|look up)\s+(?:for\s+)?"
    r"(?P<query>.+?)"
    r"(?:\s+(?:in|on|using|with)\s+"
    r"(?P<browser>google chrome|microsoft edge|chrome|edge|firefox|brave))?"
    r"[.!?]*$",
    re.IGNORECASE,
)
_YOUTUBE_PATTERNS = (
    re.compile(r"(?:play|put on)\s+(?P<query>.+?)(?:\s+on\s+youtube)?[.!?]*$", re.IGNORECASE),
    re.compile(
        r"(?:search\s+youtube\s+for|youtube\s+search(?:\s+for)?|youtube)\s+"
        r"(?P<query>.+)[.!?]*$",
        re.IGNORECASE,
    ),
)


def _call(
    intent: Intent,
    model: type[BaseModel],
    **values: Any,
) -> IntentCall:
    try:
        arguments = model(**values)
    except ValidationError:
        raise RoutingError(
            "I couldn't understand those details. Please rephrase.",
            code="invalid_arguments",
        ) from None
    return IntentCall(intent=intent, arguments=arguments)


def _parse_duration(text: str) -> int | None:
    """Parse '10 minutes', '1 hour 30 minutes', 'ten minutes' into seconds."""
    matches = list(_DURATION_PART.finditer(text))
    if not matches:
        return None

    total = 0.0
    for match in matches:
        raw_value = match.group("value").casefold()
        if raw_value[0].isdigit():
            value = float(raw_value)
        else:
            value = _NUMBER_WORDS.get(raw_value)
            if value is None:
                return None
        unit = match.group("unit").casefold().rstrip("s")
        seconds = _UNIT_SECONDS.get(unit)
        if seconds is None:
            return None
        total += value * seconds

    remainder = _DURATION_PART.sub("", text)
    remainder = re.sub(r"\band\b|[\s,]+", "", remainder, flags=re.IGNORECASE)
    if remainder:
        return None
    if total <= 0:
        return None
    return int(round(total))


def _prepare(text: str) -> tuple[str, str]:
    cleaned = _ADDRESS_PREFIX.sub("", text.strip())
    cleaned = _PLEASE_PREFIX.sub("", cleaned)
    cleaned = _PLEASE_SUFFIX.sub("", cleaned).strip()
    core = cleaned.casefold().rstrip(" ?!.").strip()
    return cleaned, core


class Router:
    """Turns user text into a validated tool call, or raises ``RoutingError``."""

    def __init__(
        self,
        ai_client: AIClient | None,
        *,
        assistant_name: str = "JARVIS",
        user_name: str = "Manvith",
    ) -> None:
        self._ai = ai_client
        self._assistant_name = assistant_name
        self._user_name = user_name

    @property
    def ai_available(self) -> bool:
        return self._ai is not None

    def route(
        self,
        message: str,
        *,
        history: Sequence[tuple[str, str]] = (),
    ) -> IntentCall:
        if not isinstance(message, str) or not message.strip():
            raise RoutingError(
                "Type or say a command first.", code="empty_input"
            )

        original = message.strip()
        cleaned, core = _prepare(original)
        if not core:
            raise RoutingError(
                "Type or say a command first.", code="empty_input"
            )

        # Stop must be instant and must never depend on a network call.
        if core in _STOP_PHRASES:
            return IntentCall(
                intent=Intent.STOP_SPEAKING,
                arguments=StopSpeakingArgs(),
            )

        # Draft listing, sending, and deletion are deterministic. Sending
        # and deletion still go through the service's confirmation preview.
        if core in _LIST_DRAFT_PHRASES:
            return _call(Intent.LIST_GMAIL_DRAFTS, ListGmailDraftsArgs)

        selector = _SEND_DRAFT_SELECTOR.fullmatch(core)
        if selector:
            return _call(
                Intent.SEND_GMAIL_DRAFT,
                SendGmailDraftArgs,
                draft_index=_draft_index(selector.group("selector")),
            )

        # Sending the tracked or newest draft is always confirmed.
        if core in _SEND_DRAFT_PHRASES:
            return _call(Intent.SEND_GMAIL_DRAFT, SendGmailDraftArgs)

        delete_selector = _DELETE_DRAFT_SELECTOR.fullmatch(core)
        if delete_selector:
            return _call(
                Intent.DELETE_GMAIL_DRAFT,
                DeleteGmailDraftArgs,
                draft_index=_draft_index(delete_selector.group("selector")),
            )

        # Deleting the tracked or newest draft is always confirmed.
        if core in _DELETE_DRAFT_PHRASES:
            return _call(Intent.DELETE_GMAIL_DRAFT, DeleteGmailDraftArgs)

        if self._ai is not None:
            try:
                return self._ai.interpret(original, history=history)
            except AIError as error:
                logger.warning(
                    "AI routing failed code=%s; trying local rules",
                    error.code,
                )

        local = self._match_local(cleaned, core)
        if local is not None:
            return local

        if self._ai is None:
            raise RoutingError(
                "Cloud AI isn't configured yet. Add GEMINI_API_KEY and "
                "AI_MODEL to .env for complex commands.",
                code="ai_not_configured",
            )
        raise RoutingError(
            "I couldn't turn that into a safe action. Please rephrase.",
            code="unrecognized_request",
        )

    def _match_local(self, text: str, core: str) -> IntentCall | None:
        if core in {
            "take a screenshot",
            "take screenshot",
            "screenshot",
            "capture the screen",
            "capture screen",
        }:
            return _call(Intent.TAKE_SCREENSHOT, TakeScreenshotArgs)

        if any(pattern.fullmatch(core) for pattern in _SYSTEM_PATTERNS):
            return _call(Intent.GET_SYSTEM_STATUS, GetSystemStatusArgs)

        if core in _NEWS_PHRASES:
            return _call(Intent.GET_NEWS, GetNewsArgs)

        weather = _WEATHER_PATTERN.fullmatch(text)
        if weather:
            return _call(
                Intent.GET_WEATHER,
                GetWeatherArgs,
                location=weather.group("location"),
            )

        timer_match = re.fullmatch(
            r"(?:set|start|create)\s+(?:a\s+)?timer\s+(?:for\s+)?(.+)",
            text,
            re.IGNORECASE,
        ) or re.fullmatch(
            r"(?:a\s+)?timer\s+for\s+(.+)", text, re.IGNORECASE
        ) or re.fullmatch(r"remind\s+me\s+in\s+(.+)", text, re.IGNORECASE)
        if timer_match:
            seconds = _parse_duration(timer_match.group(1))
            if seconds is None:
                raise RoutingError(
                    "I couldn't read that duration. Try 'set a timer for "
                    "10 minutes'.",
                    code="invalid_duration",
                )
            if seconds < 10 or seconds > 86_400:
                raise RoutingError(
                    "Timers must be between 10 seconds and 24 hours.",
                    code="invalid_duration",
                )
            return _call(
                Intent.SET_TIMER, SetTimerArgs, duration_seconds=seconds
            )

        if core in {"list timers", "show timers", "my timers"}:
            return _call(Intent.LIST_TIMERS, ListTimersArgs)

        cancel_timer = re.fullmatch(
            r"cancel\s+(?:the\s+)?timer(?:\s+([a-z0-9_-]{1,32}))?", core
        )
        if cancel_timer:
            return _call(
                Intent.CANCEL_TIMER,
                CancelTimerArgs,
                timer_id=cancel_timer.group(1),
            )

        volume = re.fullmatch(
            r"(?:set\s+)?(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})(?:\s*%|\s*percent)?",
            core,
        )
        if volume:
            level = int(volume.group(1))
            if not 0 <= level <= 100:
                raise RoutingError(
                    "Volume must be between 0 and 100.", code="invalid_volume"
                )
            return _call(Intent.SET_VOLUME, SetVolumeArgs, level=level)

        if re.fullmatch(
            r"(?:mute|silence)(?:\s+(?:the\s+)?(?:volume|audio|sound))?", core
        ):
            return _call(Intent.MUTE_VOLUME, MuteVolumeArgs, muted=True)

        if re.fullmatch(
            r"unmute(?:\s+(?:the\s+)?(?:volume|audio|sound))?", core
        ):
            return _call(Intent.MUTE_VOLUME, MuteVolumeArgs, muted=False)

        if re.fullmatch(
            r"(?:read|show|check)\s+(?:my\s+)?unread\s+(?:emails?|mail)",
            core,
        ) or core in {"read my emails", "check my emails"}:
            return _call(Intent.LIST_UNREAD_EMAILS, ListUnreadEmailsArgs)

        latest_email = re.fullmatch(
            r"(?:read|show|check)\s+(?:my\s+)?(?:latest|newest|last)\s+email",
            core,
        )
        if latest_email:
            return _call(Intent.READ_EMAIL, ReadEmailArgs, index=1)

        indexed_email = re.fullmatch(
            r"(?:read|show)\s+(?:my\s+)?email\s+(\d{1,2})", core
        )
        if indexed_email:
            index = int(indexed_email.group(1))
            if not 1 <= index <= 50:
                raise RoutingError(
                    "Email numbers must be between 1 and 50.",
                    code="invalid_email_index",
                )
            return _call(Intent.READ_EMAIL, ReadEmailArgs, index=index)

        for pattern in _YOUTUBE_PATTERNS:
            youtube = pattern.fullmatch(text)
            if youtube:
                return _call(
                    Intent.PLAY_YOUTUBE,
                    PlayYoutubeArgs,
                    query=youtube.group("query").strip(),
                )

        search = _SEARCH_PATTERN.fullmatch(text)
        if search:
            return _call(
                Intent.SEARCH_BROWSER,
                SearchBrowserArgs,
                query=search.group("query").strip(),
                browser=search.group("browser"),
            )

        target_match = re.fullmatch(
            r"(?:open|launch|start)\s+(.+)", text, re.IGNORECASE
        )
        if target_match:
            target = target_match.group(1).strip().strip("\"'").strip()
            target = re.sub(r"[.!?]+$", "", target).strip()
            lowered = target.casefold()

            if lowered in _WEBSITE_SHORTCUTS:
                return _call(
                    Intent.OPEN_WEBSITE,
                    OpenWebsiteArgs,
                    url=_WEBSITE_SHORTCUTS[lowered],
                )

            if (
                "/" in target
                or "\\" in target
                or lowered.endswith(_UNSAFE_EXTENSIONS)
            ):
                if _URL_SCHEME_PATTERN.match(target):
                    if not lowered.startswith(("http://", "https://")):
                        raise RoutingError(
                            "Only http and https web links can be opened.",
                            code="unsafe_url",
                        )
                    return _call(
                        Intent.OPEN_WEBSITE, OpenWebsiteArgs, url=target
                    )
                raise RoutingError(
                    "I can open installed applications by name, not file "
                    "paths.",
                    code="unsafe_path",
                )

            if _DOMAIN_PATTERN.fullmatch(target):
                return _call(
                    Intent.OPEN_WEBSITE,
                    OpenWebsiteArgs,
                    url=f"https://{target}",
                )

            return _call(
                Intent.OPEN_APPLICATION,
                OpenApplicationArgs,
                application=target,
            )

        return None
