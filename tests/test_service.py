"""Service orchestration tests, fully offline."""

import json
import threading
from types import SimpleNamespace

import pytest

from ai.base import (
    AIConfigurationError,
    AIRateLimitedError,
    AIResponseError,
    AIUnavailableError,
)
from ai.gemini_client import GeminiClient
from ai.mock_client import MockAIClient
from app.history import ConversationHistory
from app.models import (
    AssistantState,
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    GetSystemStatusArgs,
    Intent,
    SendGmailDraftArgs,
    ToolResult,
)
from app.service import AssistantService, ReplyKind
from app.state import InvalidStateTransition, StateMachine
from config import load_settings
from tools.gmail import GmailDraftMissing
from tools.registry import ToolContext, ToolRegistry, ToolSpec


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSpeaker:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.spoken: list[str] = []
        self.stops = 0

    def speak(self, text: str) -> None:
        self.spoken.append(text)

    def stop(self) -> None:
        self.stops += 1


@pytest.fixture()
def settings(tmp_path):
    return load_settings({}, root=tmp_path)


@pytest.fixture()
def status_registry():
    registry = ToolRegistry()
    calls: list[ToolContext] = []

    def handler(args, context):
        calls.append(context)
        return ToolResult.success("Battery is at 80 percent.")

    registry.register(
        ToolSpec(
            intent=Intent.GET_SYSTEM_STATUS,
            args_model=GetSystemStatusArgs,
            handler=handler,
        )
    )
    return registry, calls


def _draft_registry():
    registry = ToolRegistry()
    calls: list[CreateGmailDraftArgs] = []

    def handler(args, context):
        calls.append(args)
        return ToolResult.success(
            "Draft created for Alex.", draft_id="draft-1"
        )

    registry.register(
        ToolSpec(
            intent=Intent.CREATE_GMAIL_DRAFT,
            args_model=CreateGmailDraftArgs,
            handler=handler,
            requires_confirmation=True,
        )
    )
    return registry, calls


def _service(
    settings,
    registry,
    *,
    ai_client=None,
    speaker=None,
    clock=None,
    on_state_change=None,
    tool_services=None,
):
    return AssistantService(
        settings=settings,
        registry=registry,
        ai_client=ai_client,
        speaker=speaker,
        clock=clock or FakeClock(),
        on_state_change=on_state_change,
        tool_services=tool_services,
    )


def _draft_json(requires_confirmation: bool = False) -> str:
    return json.dumps(
        {
            "intent": "create_gmail_draft",
            "arguments": {
                "to": "Alex",
                "subject": "Meeting",
                "body": "I will join the meeting at 4 PM.",
            },
            "requires_confirmation": requires_confirmation,
        }
    )


def _send_json(draft_index=None) -> str:
    arguments = (
        {} if draft_index is None else {"draft_index": draft_index}
    )
    return json.dumps(
        {"intent": "send_gmail_draft", "arguments": arguments}
    )


def _gmail_draft(
    draft_id: str = "draft-1",
    to: str = "alex@example.com",
    subject: str = "Meeting",
    body: str = "I will join the meeting at 4 PM.",
):
    return SimpleNamespace(
        draft_id=draft_id,
        to=to,
        subject=subject,
        body=body,
    )


class _FakeGmailSession:
    def __init__(self, *drafts):
        self.drafts = tuple(drafts)
        self.last_draft = self.drafts[0] if self.drafts else None
        self.resolve_calls = []

    def resolve_draft(self, *, draft_id=None, draft_index=None):
        self.resolve_calls.append((draft_id, draft_index))
        if not self.drafts:
            raise GmailDraftMissing(
                "You don't have any Gmail drafts to send."
            )
        if draft_id is not None:
            for draft in self.drafts:
                if draft.draft_id == draft_id:
                    return draft
            raise GmailDraftMissing("I couldn't find that Gmail draft.")
        if draft_index is not None:
            if draft_index > len(self.drafts):
                raise GmailDraftMissing(
                    f"I only found {len(self.drafts)} Gmail drafts."
                )
            return self.drafts[draft_index - 1]
        return self.last_draft


def _send_registry():
    registry = ToolRegistry()
    calls: list[SendGmailDraftArgs] = []

    def handler(args, context):
        calls.append(args)
        return ToolResult.success(
            "Email sent to alex@example.com.",
            to="alex@example.com",
            subject="Meeting",
        )

    registry.register(
        ToolSpec(
            intent=Intent.SEND_GMAIL_DRAFT,
            args_model=SendGmailDraftArgs,
            handler=handler,
            requires_confirmation=True,
        )
    )
    return registry, calls


def _delete_registry():
    registry = ToolRegistry()
    calls: list[DeleteGmailDraftArgs] = []

    def handler(args, context):
        calls.append(args)
        return ToolResult.success(
            "Deleted the Gmail draft to alex@example.com.",
            to="alex@example.com",
            subject="Meeting",
        )

    registry.register(
        ToolSpec(
            intent=Intent.DELETE_GMAIL_DRAFT,
            args_model=DeleteGmailDraftArgs,
            handler=handler,
            requires_confirmation=True,
        )
    )
    return registry, calls


# --- Core lifecycle ----------------------------------------------------


def test_deterministic_command_runs_without_ai(
    settings, status_registry
) -> None:
    registry, calls = status_registry
    speaker = FakeSpeaker()
    service = _service(settings, registry, speaker=speaker)

    reply = service.handle_text("What is my system status?")

    assert reply.kind is ReplyKind.ASSISTANT
    assert reply.text == "Battery is at 80 percent."
    assert reply.tool_result is not None and reply.tool_result.ok
    assert len(calls) == 1
    assert calls[0].settings is settings
    assert speaker.spoken == ["Battery is at 80 percent."]
    assert service.state is AssistantState.SPEAKING

    service.on_speech_finished()
    assert service.state is AssistantState.READY


def test_duplicate_request_is_suppressed(settings, status_registry) -> None:
    registry, calls = status_registry
    clock = FakeClock()
    service = _service(
        settings, registry, speaker=FakeSpeaker(), clock=clock
    )

    first = service.handle_text("system status")
    duplicate = service.handle_text("system status")

    assert first.kind is ReplyKind.ASSISTANT
    assert duplicate.kind is ReplyKind.DUPLICATE
    assert duplicate.error_code == "duplicate"
    assert len(calls) == 1

    clock.advance(3.0)
    again = service.handle_text("system status")

    assert again.kind is ReplyKind.ASSISTANT
    assert len(calls) == 2


def test_failed_request_can_be_retried_immediately(settings) -> None:
    registry = ToolRegistry()
    should_fail = [True]
    calls: list[int] = []

    def handler(args, context):
        calls.append(1)
        if should_fail[0]:
            return ToolResult.failure(
                "Battery information is unavailable.", "sensor_error"
            )
        return ToolResult.success("Battery is at 80 percent.")

    registry.register(
        ToolSpec(
            intent=Intent.GET_SYSTEM_STATUS,
            args_model=GetSystemStatusArgs,
            handler=handler,
        )
    )
    service = _service(settings, registry, speaker=FakeSpeaker())

    failed = service.handle_text("system status")
    assert failed.kind is ReplyKind.ERROR
    assert service.state is AssistantState.ERROR

    should_fail[0] = False
    retried = service.handle_text("system status")

    assert retried.kind is ReplyKind.ASSISTANT
    assert len(calls) == 2


def test_concurrent_request_is_rejected_as_busy(
    settings, status_registry
) -> None:
    registry, _ = status_registry
    started = threading.Event()
    release = threading.Event()

    slow_registry = ToolRegistry()

    def slow_handler(args, context):
        started.set()
        release.wait(3)
        return ToolResult.success("Finished.")

    slow_registry.register(
        ToolSpec(
            intent=Intent.GET_SYSTEM_STATUS,
            args_model=GetSystemStatusArgs,
            handler=slow_handler,
        )
    )
    service = _service(settings, slow_registry, speaker=FakeSpeaker())
    results = []

    worker = threading.Thread(
        target=lambda: results.append(service.handle_text("system status"))
    )
    worker.start()
    assert started.wait(2)

    busy = service.handle_text("system status")
    assert busy.kind is ReplyKind.ERROR
    assert busy.error_code == "busy"

    release.set()
    worker.join(3)
    assert not worker.is_alive()
    assert results and results[0].kind is ReplyKind.ASSISTANT


def test_empty_input_does_not_change_state(settings, status_registry) -> None:
    registry, _ = status_registry
    service = _service(settings, registry, speaker=FakeSpeaker())

    reply = service.handle_text("   ")

    assert reply.kind is ReplyKind.ERROR
    assert reply.error_code == "empty_input"
    assert service.state is AssistantState.READY


def test_offline_routing_error_then_recovery(
    settings, status_registry
) -> None:
    registry, _ = status_registry
    service = _service(settings, registry, speaker=FakeSpeaker())

    failed = service.handle_text("Write me a poem about the ocean.")
    assert failed.kind is ReplyKind.ERROR
    assert failed.error_code == "ai_not_configured"
    assert service.state is AssistantState.ERROR

    recovered = service.handle_text("system status")
    assert recovered.kind is ReplyKind.ASSISTANT


def test_ai_chat_reply_is_spoken_and_stored(
    settings, status_registry
) -> None:
    registry, _ = status_registry
    ai = MockAIClient(
        [
            json.dumps(
                {
                    "intent": "chat",
                    "arguments": {"message": "Good evening, Manvith."},
                }
            )
        ]
    )
    speaker = FakeSpeaker()
    service = _service(
        settings, registry, ai_client=ai, speaker=speaker
    )

    reply = service.handle_text("Hello")

    assert reply.text == "Good evening, Manvith."
    assert speaker.spoken == ["Good evening, Manvith."]
    assert service.state is AssistantState.SPEAKING


def test_ai_unavailable_falls_back_to_rule(
    settings, status_registry
) -> None:
    registry, calls = status_registry
    ai = MockAIClient([AIUnavailableError("offline")])
    service = _service(settings, registry, ai_client=ai, speaker=FakeSpeaker())

    reply = service.handle_text("system status")

    assert reply.kind is ReplyKind.ASSISTANT
    assert len(calls) == 1


def test_tool_failure_is_sanitized_and_not_spoken(
    settings, status_registry
) -> None:
    registry = ToolRegistry()

    def failing(args, context):
        raise RuntimeError("SECRET inbox contents")

    registry.register(
        ToolSpec(
            intent=Intent.GET_SYSTEM_STATUS,
            args_model=GetSystemStatusArgs,
            handler=failing,
        )
    )
    speaker = FakeSpeaker()
    service = _service(settings, registry, speaker=speaker)

    reply = service.handle_text("system status")

    assert reply.kind is ReplyKind.ERROR
    assert reply.error_code == "tool_error"
    assert "SECRET" not in reply.text
    assert speaker.spoken == []
    assert service.state is AssistantState.ERROR


def test_speaker_disabled_returns_to_ready(
    settings, status_registry
) -> None:
    registry, _ = status_registry
    speaker = FakeSpeaker(enabled=False)
    service = _service(settings, registry, speaker=speaker)

    service.handle_text("system status")

    assert speaker.spoken == []
    assert service.state is AssistantState.READY


def test_voice_listening_state_flow(settings, status_registry) -> None:
    registry, _ = status_registry
    service = _service(settings, registry, speaker=FakeSpeaker())

    assert service.begin_listening() is True
    assert service.state is AssistantState.LISTENING

    blocked = service.handle_text("system status")
    assert blocked.error_code == "busy"
    assert service.state is AssistantState.LISTENING

    service.mark_transcribing()
    assert service.state is AssistantState.TRANSCRIBING

    reply = service.handle_text("system status", from_voice=True)
    assert reply.kind is ReplyKind.ASSISTANT
    assert service.state is AssistantState.SPEAKING


def test_voice_state_cancels_cleanly(settings, status_registry) -> None:
    registry, _ = status_registry
    service = _service(settings, registry, speaker=FakeSpeaker())

    assert service.begin_listening() is True
    service.cancel_voice_state()

    assert service.state is AssistantState.READY


def test_stop_speaking_clears_playback(settings, status_registry) -> None:
    registry, _ = status_registry
    ai = MockAIClient(
        [
            json.dumps(
                {"intent": "chat", "arguments": {"message": "A long answer."}}
            )
        ]
    )
    speaker = FakeSpeaker()
    service = _service(
        settings, registry, ai_client=ai, speaker=speaker
    )
    service.handle_text("Hello")
    assert service.state is AssistantState.SPEAKING

    reply = service.stop_speaking()

    assert reply.text == "Stopped speaking."
    assert speaker.stops == 1
    assert service.state is AssistantState.READY


# --- Confirmation round-trip ------------------------------------------


def test_confirmation_is_required_even_when_ai_says_no(
    settings,
) -> None:
    registry, draft_calls = _draft_registry()
    ai = MockAIClient([_draft_json(requires_confirmation=False)])
    speaker = FakeSpeaker()
    service = _service(
        settings, registry, ai_client=ai, speaker=speaker
    )

    reply = service.handle_text(
        "Create a draft email to Alex saying I will join at 4 PM."
    )

    assert reply.kind is ReplyKind.CONFIRMATION
    assert reply.pending is not None
    assert reply.pending.call.requires_confirmation is False
    assert dict(reply.pending.preview.fields)["To"] == "Alex"
    assert draft_calls == []
    assert speaker.spoken == []
    assert service.state is AssistantState.WAITING_FOR_CONFIRMATION

    blocked = service.handle_text("system status")
    assert blocked.error_code == "confirmation_pending"


def test_confirming_creates_the_draft(settings) -> None:
    registry, draft_calls = _draft_registry()
    ai = MockAIClient([_draft_json()])
    speaker = FakeSpeaker()
    service = _service(
        settings, registry, ai_client=ai, speaker=speaker
    )
    pending_reply = service.handle_text(
        "Create a draft email to Alex saying I will join at 4 PM."
    )
    assert pending_reply.pending is not None

    resolved = service.resolve_confirmation(
        pending_reply.pending.confirmation_id, approved=True
    )

    assert resolved.kind is ReplyKind.ASSISTANT
    assert resolved.text == "Draft created for Alex."
    assert len(draft_calls) == 1
    assert draft_calls[0].to == "Alex"
    assert speaker.spoken == ["Draft created for Alex."]
    assert service.state is AssistantState.SPEAKING

    again = service.resolve_confirmation(
        pending_reply.pending.confirmation_id, approved=False
    )
    assert again.error_code == "no_pending_confirmation"


def test_denying_creates_nothing(settings) -> None:
    registry, draft_calls = _draft_registry()
    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_draft_json()]),
        speaker=FakeSpeaker(),
    )
    pending_reply = service.handle_text("draft an email to Alex")
    assert pending_reply.pending is not None

    resolved = service.resolve_confirmation(
        pending_reply.pending.confirmation_id, approved=False
    )

    assert resolved.text == "Cancelled. Nothing was created."
    assert draft_calls == []
    assert service.state is AssistantState.READY


def test_confirmation_accepts_edited_fields(settings) -> None:
    registry, draft_calls = _draft_registry()
    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_draft_json()]),
        speaker=FakeSpeaker(),
    )
    pending_reply = service.handle_text("draft an email to Alex")
    assert pending_reply.pending is not None

    resolved = service.resolve_confirmation(
        pending_reply.pending.confirmation_id,
        approved=True,
        arguments={
            "to": "alex@example.com",
            "subject": "Updated subject",
            "body": "Updated body.",
        },
    )

    assert resolved.kind is ReplyKind.ASSISTANT
    assert draft_calls[0].to == "alex@example.com"
    assert draft_calls[0].subject == "Updated subject"


def test_invalid_edit_keeps_confirmation_pending(settings) -> None:
    registry, draft_calls = _draft_registry()
    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_draft_json()]),
        speaker=FakeSpeaker(),
    )
    pending_reply = service.handle_text("draft an email to Alex")
    assert pending_reply.pending is not None

    invalid = service.resolve_confirmation(
        pending_reply.pending.confirmation_id,
        approved=True,
        arguments={"to": "", "subject": "x", "body": "y"},
    )
    assert invalid.kind is ReplyKind.ERROR
    assert invalid.error_code == "invalid_arguments"
    assert service.state is AssistantState.WAITING_FOR_CONFIRMATION
    assert draft_calls == []

    valid = service.resolve_confirmation(
        pending_reply.pending.confirmation_id, approved=True
    )
    assert valid.kind is ReplyKind.ASSISTANT
    assert len(draft_calls) == 1


def test_sending_a_draft_requires_confirmation(settings) -> None:
    registry, send_calls = _send_registry()
    session = _FakeGmailSession(_gmail_draft())

    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_send_json()]),
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )

    reply = service.handle_text("send the drafted email")

    assert reply.kind is ReplyKind.CONFIRMATION
    assert reply.pending is not None
    fields = dict(reply.pending.preview.fields)
    assert fields["To"] == "alex@example.com"
    assert fields["Subject"] == "Meeting"
    assert reply.pending.call.arguments.draft_id == "draft-1"
    assert send_calls == []
    assert service.state is AssistantState.WAITING_FOR_CONFIRMATION

    resolved = service.resolve_confirmation(
        reply.pending.confirmation_id,
        approved=True,
    )

    assert resolved.kind is ReplyKind.ASSISTANT
    assert resolved.text == "Email sent to alex@example.com."
    assert len(send_calls) == 1
    assert send_calls[0].draft_id == "draft-1"


def test_denying_a_send_keeps_the_draft_unsent(settings) -> None:
    registry, send_calls = _send_registry()
    session = _FakeGmailSession(_gmail_draft())

    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_send_json()]),
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )
    reply = service.handle_text("send the drafted email")
    assert reply.pending is not None

    resolved = service.resolve_confirmation(
        reply.pending.confirmation_id,
        approved=False,
    )

    assert resolved.text == "Cancelled. Nothing was sent."
    assert send_calls == []


def test_sending_without_any_gmail_draft_is_rejected(settings) -> None:
    registry, send_calls = _send_registry()
    session = _FakeGmailSession()

    service = _service(
        settings,
        registry,
        ai_client=MockAIClient([_send_json()]),
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )

    reply = service.handle_text("send the drafted email")

    assert reply.kind is ReplyKind.ERROR
    assert reply.error_code == "gmail_draft_missing"
    assert send_calls == []


def test_existing_gmail_draft_can_be_selected_by_number(settings) -> None:
    registry, send_calls = _send_registry()
    session = _FakeGmailSession(
        _gmail_draft("draft-1", subject="Newest draft"),
        _gmail_draft("draft-2", subject="Older draft"),
    )

    service = _service(
        settings,
        registry,
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )

    reply = service.handle_text("send draft 2")

    assert reply.kind is ReplyKind.CONFIRMATION
    assert reply.pending is not None
    assert reply.pending.call.arguments.draft_id == "draft-2"
    fields = dict(reply.pending.preview.fields)
    assert fields["To"] == "alex@example.com"
    assert fields["Subject"] == "Older draft"
    assert session.resolve_calls == [(None, 2)]
    assert send_calls == []

    resolved = service.resolve_confirmation(
        reply.pending.confirmation_id,
        approved=True,
        arguments={},
    )

    assert resolved.kind is ReplyKind.ASSISTANT
    assert len(send_calls) == 1
    assert send_calls[0].draft_id == "draft-2"


def test_deleting_a_draft_requires_confirmation_and_freezes_id(
    settings,
) -> None:
    registry, delete_calls = _delete_registry()
    session = _FakeGmailSession(
        _gmail_draft("draft-1", subject="Newest draft"),
        _gmail_draft("draft-2", subject="Older draft"),
    )
    service = _service(
        settings,
        registry,
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )

    reply = service.handle_text("delete draft 2")

    assert reply.kind is ReplyKind.CONFIRMATION
    assert reply.pending is not None
    assert reply.pending.preview.title == "Delete Gmail draft"
    fields = dict(reply.pending.preview.fields)
    assert fields["Action"] == "Permanently delete this draft from Gmail."
    assert fields["To"] == "alex@example.com"
    assert fields["Subject"] == "Older draft"
    assert reply.pending.call.arguments.draft_id == "draft-2"
    assert session.resolve_calls == [(None, 2)]
    assert delete_calls == []

    resolved = service.resolve_confirmation(
        reply.pending.confirmation_id,
        approved=True,
        arguments={"draft_id": "draft-1"},
    )

    assert resolved.kind is ReplyKind.ASSISTANT
    assert resolved.text == "Deleted the Gmail draft to alex@example.com."
    assert len(delete_calls) == 1
    assert delete_calls[0].draft_id == "draft-2"


def test_denying_a_delete_keeps_the_draft(settings) -> None:
    registry, delete_calls = _delete_registry()
    session = _FakeGmailSession(_gmail_draft())
    service = _service(
        settings,
        registry,
        speaker=FakeSpeaker(),
        tool_services={"gmail_service": session},
    )
    reply = service.handle_text("delete the draft")
    assert reply.pending is not None

    resolved = service.resolve_confirmation(
        reply.pending.confirmation_id,
        approved=False,
    )

    assert resolved.text == "Cancelled. Nothing was deleted."
    assert delete_calls == []


# --- History and state -------------------------------------------------


def test_history_is_bounded_and_compact() -> None:
    history = ConversationHistory(max_messages=3, max_chars_per_message=20)

    history.add_user("  hello\nworld  ")
    assert history.items[0] == ("user", "hello world")

    history.add_user("x" * 50)
    assert len(history.items[-1][1]) == 20

    for index in range(3):
        history.add_assistant(f"message {index}")

    assert len(history) == 3
    assert history.recent_pairs(2)[-1][0] == "assistant"


def test_history_is_passed_to_the_ai(settings, status_registry) -> None:
    registry, _ = status_registry
    ai = MockAIClient(
        [
            json.dumps(
                {"intent": "chat", "arguments": {"message": "Hello there."}}
            ),
            json.dumps(
                {"intent": "chat", "arguments": {"message": "You said hello."}}
            ),
        ]
    )
    service = _service(
        settings, registry, ai_client=ai, speaker=FakeSpeaker()
    )

    service.handle_text("Hello")
    service.handle_text("What did I say?")

    second_history = ai.histories[1]
    assert ("user", "Hello") in second_history
    assert ("assistant", "Hello there.") in second_history
    assert ("user", "What did I say?") in second_history


def test_state_machine_rejects_illegal_transition() -> None:
    machine = StateMachine()

    with pytest.raises(InvalidStateTransition):
        machine.transition(AssistantState.RUNNING_TOOL)


def test_state_machine_notifies_once_per_change() -> None:
    seen: list[AssistantState] = []
    machine = StateMachine(seen.append)

    machine.transition(AssistantState.THINKING)
    machine.transition(AssistantState.THINKING)
    machine.transition(AssistantState.READY)

    assert seen == [AssistantState.THINKING, AssistantState.READY]


def test_state_listener_failure_is_isolated() -> None:
    def broken_listener(state):
        raise RuntimeError("broken HUD")

    machine = StateMachine(broken_listener)

    machine.transition(AssistantState.THINKING)

    assert machine.state is AssistantState.THINKING


# --- Gemini behavior (no network) -------------------------------------


class _StatusError(Exception):
    def __init__(self, status: int) -> None:
        super().__init__("sdk error")
        self.code = status


def _gemini(generate, **kwargs) -> GeminiClient:
    return GeminiClient(
        api_key="test-key-not-real",
        model="test-model",
        assistant_name="JARVIS",
        user_name="Manvith",
        generate_content=generate,
        **kwargs,
    )


def test_gemini_requires_api_key_and_model() -> None:
    with pytest.raises(AIConfigurationError):
        GeminiClient(
            api_key="",
            model="test-model",
            assistant_name="JARVIS",
            user_name="Manvith",
        )

    with pytest.raises(AIConfigurationError):
        GeminiClient(
            api_key="test-key-not-real",
            model="",
            assistant_name="JARVIS",
            user_name="Manvith",
        )


def test_gemini_returns_validated_tool_call() -> None:
    def generate(**kwargs):
        return SimpleNamespace(
            text=json.dumps(
                {"intent": "chat", "arguments": {"message": "Hello."}}
            )
        )

    call = _gemini(generate).interpret("Hi")

    assert call.intent is Intent.CHAT
    assert call.arguments.message == "Hello."


def test_gemini_rejects_unusable_output() -> None:
    def generate(**kwargs):
        return SimpleNamespace(text="{not json")

    with pytest.raises(AIResponseError) as caught:
        _gemini(generate).interpret("Hi")

    assert caught.value.code == "invalid_ai_response"


def test_gemini_rejects_empty_output() -> None:
    def generate(**kwargs):
        return SimpleNamespace(text="")

    with pytest.raises(AIResponseError) as caught:
        _gemini(generate).interpret("Hi")

    assert caught.value.code == "empty_ai_response"


def test_gemini_retries_rate_limit_once() -> None:
    calls: list[int] = []
    sleeps: list[float] = []

    def generate(**kwargs):
        calls.append(1)
        raise _StatusError(429)

    client = _gemini(generate, max_retries=1, sleep=sleeps.append)

    with pytest.raises(AIRateLimitedError):
        client.interpret("Hi")

    assert len(calls) == 2
    assert sleeps == [0.75]


def test_gemini_does_not_retry_bad_requests() -> None:
    calls: list[int] = []

    def generate(**kwargs):
        calls.append(1)
        raise _StatusError(400)

    client = _gemini(generate, sleep=lambda seconds: None)

    with pytest.raises(AIUnavailableError):
        client.interpret("Hi")

    assert len(calls) == 1
