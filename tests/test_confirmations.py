"""Confirmation policy and token tests."""

import pytest

from app.confirmations import (
    ConfirmationError,
    ConfirmationManager,
    ConfirmationPolicy,
    ConfirmationPreview,
)
from app.models import (
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    GetSystemStatusArgs,
    Intent,
    IntentCall,
    SendGmailDraftArgs,
)


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _draft_call(**overrides) -> IntentCall:
    values = {
        "to": "alex@example.com",
        "subject": "Meeting",
        "body": "I will join the meeting at 4 PM.",
    }
    values.update(overrides)
    return IntentCall(
        intent=Intent.CREATE_GMAIL_DRAFT,
        arguments=CreateGmailDraftArgs(**values),
        requires_confirmation=False,
    )


def _send_call() -> IntentCall:
    return IntentCall(
        intent=Intent.SEND_GMAIL_DRAFT,
        arguments=SendGmailDraftArgs(),
        requires_confirmation=False,
    )


def _delete_call() -> IntentCall:
    return IntentCall(
        intent=Intent.DELETE_GMAIL_DRAFT,
        arguments=DeleteGmailDraftArgs(),
        requires_confirmation=False,
    )


def test_policy_requires_confirmation_for_sensitive_actions() -> None:
    policy = ConfirmationPolicy()

    assert policy.requires_confirmation(Intent.CREATE_GMAIL_DRAFT) is True
    assert policy.requires_confirmation(Intent.SEND_GMAIL_DRAFT) is True
    assert policy.requires_confirmation(Intent.DELETE_GMAIL_DRAFT) is True
    assert policy.requires_confirmation(Intent.SEARCH_BROWSER) is False
    assert policy.requires_confirmation(Intent.TAKE_SCREENSHOT) is False


def test_preview_contains_recipient_subject_and_body() -> None:
    pending = ConfirmationManager().create(_draft_call())

    assert pending.preview.title == "Create Gmail draft"
    fields = dict(pending.preview.fields)
    assert fields["To"] == "alex@example.com"
    assert fields["Subject"] == "Meeting"
    assert fields["Body"] == "I will join the meeting at 4 PM."


def test_send_preview_can_show_the_tracked_draft() -> None:
    preview = ConfirmationPreview(
        title="Send Gmail draft",
        fields=(
            ("To", "alex@example.com"),
            ("Subject", "Meeting"),
        ),
    )

    pending = ConfirmationManager().create(_send_call(), preview=preview)

    assert pending.preview == preview
    assert pending.call.intent is Intent.SEND_GMAIL_DRAFT


def test_delete_preview_describes_a_permanent_action() -> None:
    pending = ConfirmationManager().create(_delete_call())

    assert pending.preview.title == "Delete Gmail draft"
    assert dict(pending.preview.fields)["Action"] == (
        "Permanently delete the selected Gmail draft."
    )
    assert pending.call.intent is Intent.DELETE_GMAIL_DRAFT


def test_ai_confirmation_flag_cannot_bypass_policy() -> None:
    call = _draft_call()
    assert call.requires_confirmation is False

    pending = ConfirmationManager().create(call)

    assert pending.call.intent is Intent.CREATE_GMAIL_DRAFT


def test_non_sensitive_action_cannot_create_a_token() -> None:
    call = IntentCall(
        intent=Intent.GET_SYSTEM_STATUS,
        arguments=GetSystemStatusArgs(),
    )

    with pytest.raises(ConfirmationError) as caught:
        ConfirmationManager().create(call)

    assert caught.value.code == "not_sensitive"


def test_token_is_single_use() -> None:
    manager = ConfirmationManager()
    pending = manager.create(_draft_call())

    approved_call = manager.resolve(pending.confirmation_id, approved=True)
    assert approved_call is not None

    with pytest.raises(ConfirmationError) as caught:
        manager.resolve(pending.confirmation_id, approved=True)
    assert caught.value.code == "not_found_or_expired"


def test_denial_returns_none_and_consumes_token() -> None:
    manager = ConfirmationManager()
    pending = manager.create(_draft_call())

    assert (
        manager.resolve(pending.confirmation_id, approved=False) is None
    )
    assert manager.peek(pending.confirmation_id) is None


def test_expired_token_is_rejected() -> None:
    clock = FakeClock()
    manager = ConfirmationManager(ttl_seconds=10, clock=clock)
    pending = manager.create(_draft_call())
    clock.advance(11)

    with pytest.raises(ConfirmationError) as caught:
        manager.resolve(pending.confirmation_id, approved=True)

    assert caught.value.code == "not_found_or_expired"


def test_editing_recipient_is_validated_and_applied() -> None:
    manager = ConfirmationManager()
    pending = manager.create(_draft_call(to="Alex"))

    call = manager.resolve(
        pending.confirmation_id,
        approved=True,
        arguments={
            "to": "alex@example.com",
            "subject": "Updated subject",
            "body": "Updated body.",
        },
    )

    assert call is not None
    assert isinstance(call.arguments, CreateGmailDraftArgs)
    assert call.arguments.to == "alex@example.com"
    assert call.arguments.subject == "Updated subject"


def test_invalid_edit_keeps_the_token_alive() -> None:
    manager = ConfirmationManager()
    pending = manager.create(_draft_call())

    with pytest.raises(ConfirmationError) as caught:
        manager.resolve(
            pending.confirmation_id,
            approved=True,
            arguments={"to": "", "subject": "x", "body": "y"},
        )

    assert caught.value.code == "invalid_arguments"
    assert manager.peek(pending.confirmation_id) is not None

    approved = manager.resolve(pending.confirmation_id, approved=True)
    assert approved is not None


def test_pending_limit_is_enforced() -> None:
    manager = ConfirmationManager(max_pending=2)
    manager.create(_draft_call())
    manager.create(_draft_call())

    with pytest.raises(ConfirmationError) as caught:
        manager.create(_draft_call())

    assert caught.value.code == "too_many_pending"
