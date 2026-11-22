"""Provider-independent AI interface and the tool-selection prompt."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Final

from app.models import Intent, IntentCall


class AIError(Exception):
    """Base class for safe, expected AI failures."""

    code = "ai_error"

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code or type(self).code


class AIConfigurationError(AIError):
    code = "ai_not_configured"


class AIUnavailableError(AIError):
    code = "ai_unavailable"


class AIRateLimitedError(AIUnavailableError):
    code = "ai_rate_limited"


class AIResponseError(AIError):
    code = "invalid_ai_response"


class AIClient(ABC):
    """A brain that turns one user message into one validated tool call."""

    @abstractmethod
    def interpret(
        self,
        text: str,
        *,
        history: Sequence[tuple[str, str]] = (),
    ) -> IntentCall:
        """Return a validated call or raise an :class:`AIError`."""


# Kept intentionally compact: this is sent on every request on a CPU-only
# laptop, so a full JSON-schema dump would waste tokens.
TOOL_INSTRUCTIONS: Final[dict[Intent, str]] = {
    Intent.CHAT: (
        "chat: no computer action; put the assistant's short reply in "
        '{"message": "..."}'
    ),
    Intent.OPEN_APPLICATION: (
        "open_application: launch an installed app by alias, e.g. "
        '{"application": "Chrome"}'
    ),
    Intent.OPEN_WEBSITE: (
        'open_website: open an http(s) link, e.g. {"url": "https://github.com"}'
    ),
    Intent.SEARCH_BROWSER: (
        "search_browser: search the web, e.g. "
        '{"query": "Python tutorials", "browser": null}'
    ),
    Intent.GET_NEWS: 'get_news: headlines, e.g. {"limit": 5}',
    Intent.GET_WEATHER: 'get_weather: current weather, e.g. {"location": null}',
    Intent.LIST_UNREAD_EMAILS: 'list_unread_emails: e.g. {"limit": 5}',
    Intent.READ_EMAIL: (
        'read_email: e.g. {"index": 1, "unread_only": true} '
        "(index 1 is the newest)"
    ),
    Intent.LIST_GMAIL_DRAFTS: (
        'list_gmail_drafts: list existing Gmail drafts, e.g. {"limit": 10}'
    ),
    Intent.CREATE_GMAIL_DRAFT: (
        "create_gmail_draft: create a draft but do not send it, e.g. "
        '{"to": "alex@example.com", "subject": "Meeting", '
        '"body": "I will join at 4 PM."}'
    ),
    Intent.SEND_GMAIL_DRAFT: (
        "send_gmail_draft: send a Gmail draft only when the user explicitly "
        'asks; use {"draft_index": 2} for a numbered draft, or {} for the '
        "newest or session draft"
    ),
    Intent.DELETE_GMAIL_DRAFT: (
        "delete_gmail_draft: permanently delete a Gmail draft only when the "
        'user explicitly asks; use {"draft_index": 2} for a numbered draft, '
        "or {} for the newest or session draft"
    ),
    Intent.TAKE_SCREENSHOT: "take_screenshot: e.g. {}",
    Intent.SET_VOLUME: 'set_volume: e.g. {"level": 40} (0-100)',
    Intent.MUTE_VOLUME: 'mute_volume: e.g. {"muted": true}',
    Intent.SET_TIMER: (
        'set_timer: e.g. {"duration_seconds": 600, "label": "tea"} '
        "(10 seconds to 24 hours)"
    ),
    Intent.LIST_TIMERS: "list_timers: e.g. {}",
    Intent.CANCEL_TIMER: (
        'cancel_timer: e.g. {"timer_id": null} (null cancels the newest)'
    ),
    Intent.GET_SYSTEM_STATUS: "get_system_status: e.g. {}",
    Intent.PLAY_YOUTUBE: 'play_youtube: e.g. {"query": "relaxing music"}',
    Intent.STOP_SPEAKING: "stop_speaking: e.g. {}",
}

if set(TOOL_INSTRUCTIONS) != set(Intent):
    raise RuntimeError("Tool instructions are out of sync with supported intents")


def build_system_instruction(assistant_name: str, user_name: str) -> str:
    """Build the compact system prompt used by every AI request."""
    tool_lines = "\n".join(
        f"- {TOOL_INSTRUCTIONS[intent]}" for intent in Intent
    )
    return (
        f"You are {assistant_name}, a careful Windows desktop assistant "
        f"for {user_name}.\n"
        "Return exactly one JSON object and nothing else:\n"
        '{"intent": "<allowed intent>", "arguments": {...}, '
        '"requires_confirmation": false}\n\n'
        "Allowed intents and argument shapes:\n"
        f"{tool_lines}\n\n"
        "Rules:\n"
        "- Use chat for conversation, direct answers, and anything that is "
        "not a computer action.\n"
        "- Keep chat replies under three sentences.\n"
        "- Copy names, subjects, bodies, and search queries from the user's "
        "request without changing their case or wording.\n"
        "- Never return shell commands, Python, PowerShell, code, file "
        "paths, URLs for tools that do not take a URL, or intents not "
        "listed above.\n"
        "- The application validates every request and decides whether "
        "confirmation is needed, so requires_confirmation is advisory.\n"
        "- If the request is unclear, use chat to ask one short question."
    )


def build_user_prompt(
    text: str,
    history: Sequence[tuple[str, str]] = (),
) -> str:
    """Build the user turn, keeping only a few short history entries."""
    parts: list[str] = []
    recent = tuple(history)[-4:]
    if recent:
        parts.append("Recent conversation:")
        for role, content in recent:
            label = "User" if role == "user" else "Assistant"
            compact = " ".join(str(content).split())[:400]
            parts.append(f"{label}: {compact}")
        parts.append("")
    parts.append("User request:")
    parts.append(text.strip())
    return "\n".join(parts)
