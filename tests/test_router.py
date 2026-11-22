"""Validation and routing tests.

The first half covers strict parsing of untrusted AI output. The second
half covers the conservative local rules used when no cloud AI is
configured or the AI call fails.
"""

import json

import pytest

from ai.base import AIUnavailableError
from ai.mock_client import MockAIClient
from app.models import (
    ChatArgs,
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    Intent,
    IntentValidationError,
    ListGmailDraftsArgs,
    OpenWebsiteArgs,
    SearchBrowserArgs,
    SendGmailDraftArgs,
    TakeScreenshotArgs,
    parse_ai_response,
)
from app.router import Router, RoutingError


def _payload(intent: str, arguments: dict, **extra) -> str:
    return json.dumps({"intent": intent, "arguments": arguments, **extra})


# --- Untrusted AI output validation ------------------------------------


def test_parses_valid_search_intent() -> None:
    call = parse_ai_response(
        _payload(
            "search_browser",
            {"query": "best Python tutorials", "browser": None},
        )
    )

    assert call.intent is Intent.SEARCH_BROWSER
    assert isinstance(call.arguments, SearchBrowserArgs)
    assert call.arguments.query == "best Python tutorials"
    assert call.arguments.browser is None
    assert call.requires_confirmation is False


def test_parses_json_wrapped_in_a_code_fence() -> None:
    raw = '```json\n{"intent": "chat", "arguments": {"message": "Hello"}}\n```'

    call = parse_ai_response(raw)

    assert call.intent is Intent.CHAT
    assert isinstance(call.arguments, ChatArgs)


def test_preserves_case_and_punctuation_in_draft_content() -> None:
    call = parse_ai_response(
        _payload(
            "create_gmail_draft",
            {
                "to": "Alex",
                "subject": "Meeting update",
                "body": "I will join the meeting at 4 PM.",
            },
        )
    )

    assert isinstance(call.arguments, CreateGmailDraftArgs)
    assert call.arguments.subject == "Meeting update"
    assert call.arguments.body == "I will join the meeting at 4 PM."


def test_parses_the_send_draft_intent() -> None:
    call = parse_ai_response(_payload("send_gmail_draft", {}))

    assert call.intent is Intent.SEND_GMAIL_DRAFT
    assert isinstance(call.arguments, SendGmailDraftArgs)


def test_parses_numbered_send_draft_intent() -> None:
    call = parse_ai_response(
        _payload("send_gmail_draft", {"draft_index": 2})
    )

    assert call.intent is Intent.SEND_GMAIL_DRAFT
    assert call.arguments.draft_index == 2


def test_parses_the_delete_draft_intent() -> None:
    call = parse_ai_response(
        _payload("delete_gmail_draft", {"draft_index": 2})
    )

    assert call.intent is Intent.DELETE_GMAIL_DRAFT
    assert isinstance(call.arguments, DeleteGmailDraftArgs)
    assert call.arguments.draft_index == 2


def test_parses_the_list_drafts_intent() -> None:
    call = parse_ai_response(
        _payload("list_gmail_drafts", {"limit": 4})
    )

    assert call.intent is Intent.LIST_GMAIL_DRAFTS
    assert isinstance(call.arguments, ListGmailDraftsArgs)
    assert call.arguments.limit == 4


@pytest.mark.parametrize(
    "intent", ("send_gmail_draft", "delete_gmail_draft")
)
def test_rejects_two_draft_selectors(intent: str) -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response(
            _payload(
                intent,
                {"draft_id": "draft-1", "draft_index": 2},
            )
        )

    assert caught.value.code == "invalid_arguments"


def test_accepts_empty_arguments_for_screenshot() -> None:
    call = parse_ai_response(_payload("take_screenshot", {}))

    assert isinstance(call.arguments, TakeScreenshotArgs)


def test_rejects_invalid_json() -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response("not json at all")

    assert caught.value.code == "invalid_ai_response"


def test_rejects_non_object_json() -> None:
    with pytest.raises(IntentValidationError):
        parse_ai_response("[1, 2, 3]")


def test_rejects_unknown_intent() -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response(_payload("run_shell_command", {"command": "dir"}))

    assert caught.value.code == "unknown_intent"


def test_rejects_unknown_envelope_field() -> None:
    with pytest.raises(IntentValidationError):
        parse_ai_response(
            _payload("chat", {"message": "Hi"}, execute="rm -rf /")
        )


def test_rejects_missing_required_arguments() -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response(_payload("open_application", {}))

    assert caught.value.code == "invalid_arguments"


def test_rejects_extra_tool_arguments() -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response(
            _payload(
                "search_browser",
                {"query": "news", "shell": "calc.exe"},
            )
        )

    assert caught.value.code == "invalid_arguments"


def test_rejects_javascript_and_file_urls() -> None:
    for url in ("javascript:alert(1)", "file:///C:/Windows/System32/calc.exe"):
        with pytest.raises(IntentValidationError):
            parse_ai_response(_payload("open_website", {"url": url}))


def test_accepts_https_url() -> None:
    call = parse_ai_response(
        _payload("open_website", {"url": "https://github.com/"})
    )

    assert isinstance(call.arguments, OpenWebsiteArgs)
    assert call.arguments.url == "https://github.com/"


def test_rejects_application_paths() -> None:
    with pytest.raises(IntentValidationError):
        parse_ai_response(
            _payload(
                "open_application",
                {"application": "C:\\Windows\\System32\\calc.exe"},
            )
        )


def test_rejects_non_boolean_confirmation_flag() -> None:
    with pytest.raises(IntentValidationError):
        parse_ai_response(
            _payload(
                "chat",
                {"message": "Hi"},
                requires_confirmation="false",
            )
        )


def test_rejects_oversized_response() -> None:
    with pytest.raises(IntentValidationError):
        parse_ai_response(
            json.dumps(
                {"intent": "chat", "arguments": {"message": "x" * 8_001}}
            )
        )


def test_rejects_empty_response() -> None:
    with pytest.raises(IntentValidationError) as caught:
        parse_ai_response("   ")

    assert caught.value.code == "empty_ai_response"


# --- Local deterministic routing ---------------------------------------


def _route(text: str, ai=None):
    return Router(ai).route(text)


def test_local_rule_opens_application_by_alias() -> None:
    call = _route("Open Chrome")

    assert call.intent is Intent.OPEN_APPLICATION
    assert call.arguments.application == "Chrome"


def test_local_rule_opens_gmail_shortcut() -> None:
    call = _route("Jarvis, open Gmail please")

    assert call.intent is Intent.OPEN_WEBSITE
    assert "mail.google.com" in call.arguments.url


def test_local_rule_adds_https_to_a_domain() -> None:
    call = _route("open github.com")

    assert call.intent is Intent.OPEN_WEBSITE
    assert call.arguments.url == "https://github.com"


def test_local_rule_accepts_full_https_url() -> None:
    call = _route("open https://example.com/docs")

    assert call.intent is Intent.OPEN_WEBSITE
    assert call.arguments.url == "https://example.com/docs"


def test_local_rule_rejects_file_paths_and_unsafe_schemes() -> None:
    for command in (
        "open C:\\Windows\\System32\\calc.exe",
        "open file:///C:/Windows/System32/calc.exe",
    ):
        with pytest.raises(RoutingError):
            _route(command)


def test_local_rule_searches_web_and_keeps_case() -> None:
    call = _route("Search for Python tutorials")

    assert call.intent is Intent.SEARCH_BROWSER
    assert call.arguments.query == "Python tutorials"
    assert call.arguments.browser is None


def test_local_rule_detects_requested_browser() -> None:
    call = _route("Search for laptop reviews in Chrome")

    assert call.arguments.query == "laptop reviews"
    assert call.arguments.browser == "Chrome"


def test_local_rule_sends_the_session_draft() -> None:
    call = _route("send the drafted email")

    assert call.intent is Intent.SEND_GMAIL_DRAFT
    assert isinstance(call.arguments, SendGmailDraftArgs)
    assert call.arguments.draft_id is None
    assert call.arguments.draft_index is None


def test_local_rule_lists_existing_gmail_drafts() -> None:
    for command in (
        "list my drafts",
        "show my Gmail drafts",
        "what drafts do I have",
    ):
        call = _route(command)
        assert call.intent is Intent.LIST_GMAIL_DRAFTS
        assert isinstance(call.arguments, ListGmailDraftsArgs)


def test_local_rule_selects_a_numbered_draft() -> None:
    for command, index in (
        ("send draft 2", 2),
        ("send my second draft", 2),
        ("send the 2nd draft", 2),
    ):
        call = _route(command)
        assert call.intent is Intent.SEND_GMAIL_DRAFT
        assert call.arguments.draft_index == index


def test_local_rule_deletes_a_numbered_draft() -> None:
    for command, index in (
        ("delete draft 2", 2),
        ("remove my second draft", 2),
        ("delete the 2nd draft", 2),
    ):
        call = _route(command)
        assert call.intent is Intent.DELETE_GMAIL_DRAFT
        assert isinstance(call.arguments, DeleteGmailDraftArgs)
        assert call.arguments.draft_index == index


def test_local_rule_deletes_the_session_draft() -> None:
    for command in (
        "delete the draft",
        "delete the drafted email",
        "remove my latest draft",
    ):
        call = _route(command)
        assert call.intent is Intent.DELETE_GMAIL_DRAFT
        assert isinstance(call.arguments, DeleteGmailDraftArgs)
        assert call.arguments.draft_id is None
        assert call.arguments.draft_index is None


def test_explicit_send_draft_command_skips_the_ai() -> None:
    class ExplodingAI:
        def interpret(self, *args, **kwargs):
            raise AssertionError("the AI should not be called for this command")

    call = Router(ExplodingAI()).route("send it")

    assert call.intent is Intent.SEND_GMAIL_DRAFT


def test_explicit_delete_draft_command_skips_the_ai() -> None:
    class ExplodingAI:
        def interpret(self, *args, **kwargs):
            raise AssertionError("the AI should not be called for this command")

    call = Router(ExplodingAI()).route("delete my latest draft")

    assert call.intent is Intent.DELETE_GMAIL_DRAFT


def test_local_rule_does_not_send_to_a_new_recipient() -> None:
    with pytest.raises(RoutingError):
        _route("send an email to alex@example.com")


def test_local_rule_plays_youtube_query() -> None:
    call = _route("Play relaxing music on YouTube")

    assert call.intent is Intent.PLAY_YOUTUBE
    assert call.arguments.query == "relaxing music"


def test_local_rule_parses_word_timer_duration() -> None:
    call = _route("set a timer for ten minutes")

    assert call.intent is Intent.SET_TIMER
    assert call.arguments.duration_seconds == 600


def test_local_rule_parses_compound_timer_duration() -> None:
    call = _route("set a timer for 1 hour 30 minutes")

    assert call.arguments.duration_seconds == 5_400


def test_local_rule_rejects_too_short_and_unreadable_timers() -> None:
    with pytest.raises(RoutingError) as too_short:
        _route("set a timer for 5 seconds")
    assert too_short.value.code == "invalid_duration"

    with pytest.raises(RoutingError):
        _route("set a timer for soon")


def test_local_rule_reads_latest_email() -> None:
    call = _route("read my latest email")

    assert call.intent is Intent.READ_EMAIL
    assert call.arguments.index == 1


def test_local_rule_lists_unread_email() -> None:
    call = _route("read my unread emails")

    assert call.intent is Intent.LIST_UNREAD_EMAILS


def test_local_rule_reads_numbered_email() -> None:
    call = _route("read email 3")

    assert call.intent is Intent.READ_EMAIL
    assert call.arguments.index == 3


def test_local_rule_reports_system_status() -> None:
    for command in (
        "What is my battery percentage?",
        "system status",
        "what's my CPU usage",
    ):
        call = _route(command)
        assert call.intent is Intent.GET_SYSTEM_STATUS


def test_local_rule_gets_news_and_weather() -> None:
    assert _route("what's the latest news").intent is Intent.GET_NEWS
    weather = _route("weather in London")
    assert weather.intent is Intent.GET_WEATHER
    assert weather.arguments.location == "London"


def test_local_rule_controls_volume() -> None:
    volume = _route("set volume to 40")
    assert volume.intent is Intent.SET_VOLUME
    assert volume.arguments.level == 40

    mute = _route("mute volume")
    assert mute.intent is Intent.MUTE_VOLUME
    assert mute.arguments.muted is True

    unmute = _route("unmute")
    assert unmute.arguments.muted is False

    with pytest.raises(RoutingError) as bad_level:
        _route("set volume to 150")
    assert bad_level.value.code == "invalid_volume"


def test_local_rule_stop_speaking() -> None:
    call = _route("Jarvis, stop speaking")

    assert call.intent is Intent.STOP_SPEAKING


def test_local_rule_timers_list_and_cancel() -> None:
    listed = _route("list timers")
    assert listed.intent is Intent.LIST_TIMERS

    cancelled = _route("cancel timer abc123")
    assert cancelled.intent is Intent.CANCEL_TIMER
    assert cancelled.arguments.timer_id == "abc123"


def test_empty_input_is_rejected() -> None:
    with pytest.raises(RoutingError) as caught:
        _route("   ")

    assert caught.value.code == "empty_input"


def test_complex_command_without_ai_is_rejected_with_setup_hint() -> None:
    with pytest.raises(RoutingError) as caught:
        _route("Write me a poem about the ocean")

    assert caught.value.code == "ai_not_configured"
    assert "GEMINI_API_KEY" in str(caught.value)


# --- Cloud AI path and fallback ----------------------------------------


def test_ai_response_is_used_when_valid() -> None:
    ai = MockAIClient(
        [
            _payload(
                "chat",
                {"message": "Good evening, Manvith."},
            )
        ]
    )

    call = Router(ai).route("Hello")

    assert call.intent is Intent.CHAT
    assert call.arguments.message == "Good evening, Manvith."
    assert ai.calls == ["Hello"]


def test_ai_failure_falls_back_to_local_rules() -> None:
    ai = MockAIClient([AIUnavailableError("offline")])

    call = Router(ai).route("open calculator")

    assert call.intent is Intent.OPEN_APPLICATION
    assert call.arguments.application == "calculator"


def test_invalid_ai_output_falls_back_to_local_rules() -> None:
    ai = MockAIClient(["{not valid json"])

    call = Router(ai).route("take a screenshot")

    assert call.intent is Intent.TAKE_SCREENSHOT


def test_stop_speaking_never_calls_the_ai() -> None:
    ai = MockAIClient()

    call = Router(ai).route("stop speaking")

    assert call.intent is Intent.STOP_SPEAKING
    assert ai.calls == []
