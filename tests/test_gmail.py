"""Offline Gmail tests with a mocked API service."""

import base64
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser

import pytest

from app.models import (
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    ListGmailDraftsArgs,
    ListUnreadEmailsArgs,
    ReadEmailArgs,
    SendGmailDraftArgs,
)
from config import load_settings
from tools.gmail import (
    COMPOSE_SCOPE,
    READONLY_SCOPE,
    SCOPES,
    EmailDetail,
    EmailSummary,
    GmailAuthError,
    GmailDraft,
    GmailDraftMissing,
    GmailNotConfigured,
    GmailService,
    InvalidRecipient,
    build_draft_mime,
    create_gmail_draft,
    delete_gmail_draft,
    list_gmail_drafts,
    list_unread_emails,
    read_email,
    send_gmail_draft,
    validate_recipient,
)
from tools.registry import ToolContext


def _raw_email(*, html: bool = False) -> str:
    message = EmailMessage(policy=policy.default)
    message["From"] = "Sender One <one@example.com>"
    message["To"] = "me@example.com"
    message["Subject"] = "Subject One"
    message["Date"] = "Mon, 20 Nov 2026 10:00:00 GMT"
    if html:
        message.set_content(
            "<html><body><p>Hello <b>world</b></p></body></html>",
            subtype="html",
        )
    else:
        message.set_content("Body line one.\n\nBody line two.")
    return base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")


class _Exec:
    def __init__(self, value):
        self._value = value

    def execute(self):
        return self._value


class _FakeMessages:
    def __init__(self, raw: str):
        self.raw = raw
        self.list_kwargs = None
        self.get_kwargs = None

    def list(self, **kwargs):
        self.list_kwargs = kwargs
        return _Exec({"messages": [{"id": "m1"}, {"id": "m2"}]})

    def get(self, **kwargs):
        self.get_kwargs = kwargs
        message_id = kwargs["id"]
        if kwargs.get("format") == "raw":
            return _Exec(
                {
                    "id": message_id,
                    "raw": self.raw,
                    "snippet": "fallback snippet",
                }
            )
        return _Exec(
            {
                "id": message_id,
                "payload": {
                    "headers": [
                        {
                            "name": "From",
                            "value": (
                                "Sender One <one@example.com>"
                                if message_id == "m1"
                                else "Sender Two <two@example.com>"
                            ),
                        },
                        {
                            "name": "Subject",
                            "value": (
                                "Subject One"
                                if message_id == "m1"
                                else "Subject Two"
                            ),
                        },
                        {
                            "name": "Date",
                            "value": "Mon, 20 Nov 2026 10:00:00 GMT",
                        },
                    ]
                },
            }
        )


class _FakeDrafts:
    def __init__(self):
        self.created = []
        self.sent = []
        self.deleted = []
        self.list_kwargs = None
        self.get_kwargs = []
        self.order = ("draft-2", "draft-1")
        self.raw_by_id = {
            "draft-2": build_draft_mime(
                "Alex <alex@example.com>",
                "Newest draft",
                "Newest body.",
            ),
            "draft-1": build_draft_mime(
                "Sam <sam@example.com>",
                "Older draft",
                "Older body.",
            ),
        }

    def list(self, **kwargs):
        self.list_kwargs = kwargs
        limit = kwargs.get("maxResults", len(self.order))
        return _Exec(
            {
                "drafts": [
                    {"id": draft_id}
                    for draft_id in self.order[:limit]
                ]
            }
        )

    def get(self, **kwargs):
        self.get_kwargs.append(kwargs)
        draft_id = kwargs["id"]
        return _Exec(
            {
                "id": draft_id,
                "message": {
                    "id": f"message-{draft_id}",
                    "raw": self.raw_by_id[draft_id],
                    "snippet": "fallback snippet",
                },
            }
        )

    def create(self, **kwargs):
        self.created.append(kwargs)
        self.raw_by_id["draft-1"] = kwargs["body"]["message"]["raw"]
        return _Exec({"id": "draft-1"})

    def send(self, **kwargs):
        self.sent.append(kwargs)
        return _Exec({"id": "m1"})

    def delete(self, **kwargs):
        self.deleted.append(kwargs)
        return _Exec({})


class _FakeUsers:
    def __init__(self, messages, drafts):
        self._messages = messages
        self._drafts = drafts

    def messages(self):
        return self._messages

    def drafts(self):
        return self._drafts


class FakeGmailApi:
    def __init__(self, raw: str):
        self.messages = _FakeMessages(raw)
        self.drafts = _FakeDrafts()
        self.users_resource = _FakeUsers(self.messages, self.drafts)

    def users(self):
        return self.users_resource


def _service(tmp_path, raw: str):
    api = FakeGmailApi(raw)
    service = GmailService(
        tmp_path / "credentials.json",
        tmp_path / "token.json",
        api_service=api,
    )
    return service, api


def test_scopes_are_read_only_and_compose_only() -> None:
    assert SCOPES == (READONLY_SCOPE, COMPOSE_SCOPE)
    assert "gmail.send" not in " ".join(SCOPES)


def test_draft_mime_contains_recipient_subject_and_body() -> None:
    raw = build_draft_mime(
        "Alex <alex@example.com>",
        "Meeting update",
        "I will join the meeting at 4 PM.",
    )

    parsed = BytesParser(policy=policy.default).parsebytes(
        base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    )

    assert parsed["To"] == "Alex <alex@example.com>"
    assert parsed["Subject"] == "Meeting update"
    assert "I will join the meeting at 4 PM." in parsed.get_content()


def test_invalid_recipient_is_rejected_before_drafting() -> None:
    with pytest.raises(InvalidRecipient):
        validate_recipient("Alex")

    with pytest.raises(InvalidRecipient):
        build_draft_mime("not-an-address", "Subject", "Body")


def test_list_summaries_uses_unread_query(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())

    summaries = service.list_summaries(limit=2, unread_only=True)

    assert len(summaries) == 2
    assert summaries[0].subject == "Subject One"
    assert summaries[0].sender == "Sender One <one@example.com>"
    assert api.messages.list_kwargs["q"] == "is:unread"
    assert api.messages.list_kwargs["maxResults"] == 2
    assert api.messages.get_kwargs["format"] == "metadata"


def test_read_email_parses_raw_mime(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())

    detail = service.read_email(index=1, unread_only=False)

    assert detail.sender == "Sender One <one@example.com>"
    assert detail.subject == "Subject One"
    assert "Body line one." in detail.body
    assert "Body line two." in detail.body
    assert api.messages.list_kwargs["q"] == "in:inbox"
    assert api.messages.get_kwargs["format"] == "raw"


def test_read_email_converts_html_to_text(tmp_path) -> None:
    service, _ = _service(tmp_path, _raw_email(html=True))

    detail = service.read_email(index=2)

    assert "<b>" not in detail.body
    assert "Hello" in detail.body
    assert "world" in detail.body


def test_missing_credentials_raise_configured_error(tmp_path) -> None:
    service = GmailService(
        tmp_path / "missing-credentials.json",
        tmp_path / "missing-token.json",
    )

    with pytest.raises(GmailNotConfigured):
        service.list_summaries(limit=1)


def test_unreadable_token_raises_auth_error(tmp_path) -> None:
    token = tmp_path / "token.json"
    token.write_text("not valid json", encoding="utf-8")
    service = GmailService(
        tmp_path / "missing-credentials.json",
        token,
    )

    with pytest.raises(GmailAuthError):
        service.list_summaries(limit=1)


def test_draft_is_created_through_the_api(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())

    draft_id = service.create_draft(
        "Alex <alex@example.com>",
        "Meeting",
        "I will join at 4 PM.",
    )

    assert draft_id == "draft-1"
    assert len(api.drafts.created) == 1
    raw = api.drafts.created[0]["body"]["message"]["raw"]
    parsed = BytesParser(policy=policy.default).parsebytes(
        base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    )
    assert parsed["To"] == "Alex <alex@example.com>"
    assert parsed["Subject"] == "Meeting"
    assert "I will join at 4 PM." in parsed.get_content()
    assert service.last_draft == GmailDraft(
        draft_id="draft-1",
        to="Alex <alex@example.com>",
        subject="Meeting",
        body="I will join at 4 PM.",
    )


def test_send_last_draft_uses_the_existing_draft_once(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())
    service.create_draft(
        "Alex <alex@example.com>",
        "Meeting",
        "I will join at 4 PM.",
    )

    draft = service.send_last_draft()

    assert draft.draft_id == "draft-1"
    assert api.drafts.sent == [
        {"userId": "me", "body": {"id": "draft-1"}}
    ]
    assert service.last_draft is None
    with pytest.raises(GmailDraftMissing):
        service.send_last_draft()


def test_list_drafts_reads_existing_gmail_drafts(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())

    drafts = service.list_drafts(limit=2)

    assert [draft.draft_id for draft in drafts] == ["draft-2", "draft-1"]
    assert drafts[0].to == "Alex <alex@example.com>"
    assert drafts[0].subject == "Newest draft"
    assert drafts[0].body == "Newest body."
    assert api.drafts.list_kwargs == {"userId": "me", "maxResults": 2}
    assert api.drafts.get_kwargs[0]["format"] == "raw"


def test_resolve_draft_by_index_without_a_session(tmp_path) -> None:
    service, _ = _service(tmp_path, _raw_email())

    draft = service.resolve_draft(draft_index=2)

    assert draft.draft_id == "draft-1"
    assert draft.subject == "Older draft"


def test_resolve_draft_defaults_to_the_newest_existing(tmp_path) -> None:
    service, _ = _service(tmp_path, _raw_email())

    draft = service.resolve_draft()

    assert draft.draft_id == "draft-2"
    assert draft.subject == "Newest draft"


def test_send_draft_by_id_does_not_require_a_session(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())

    draft = service.send_draft("draft-2")

    assert draft.draft_id == "draft-2"
    assert api.drafts.sent == [
        {"userId": "me", "body": {"id": "draft-2"}}
    ]
    assert service.last_draft is None


def test_delete_draft_uses_the_api_and_clears_the_session(tmp_path) -> None:
    service, api = _service(tmp_path, _raw_email())
    service.create_draft(
        "Alex <alex@example.com>",
        "Meeting",
        "I will join at 4 PM.",
    )

    draft = service.delete_draft("draft-1")

    assert draft.draft_id == "draft-1"
    assert api.drafts.deleted == [
        {"userId": "me", "id": "draft-1"}
    ]
    assert service.last_draft is None


# --- Tool handlers -----------------------------------------------------


class FakeGmailTools:
    def __init__(self) -> None:
        self.draft_arguments = None
        self.sent_draft_id = None
        self.deleted_draft_id = None

    def list_summaries(self, *, limit, unread_only):
        return (
            EmailSummary(
                message_id="m1",
                sender="Sender One <one@example.com>",
                subject="Subject One",
                date="Today",
            ),
        )

    def read_email(self, *, index, unread_only):
        return EmailDetail(
            message_id="m1",
            sender="Sender One <one@example.com>",
            subject="Subject One",
            date="Today",
            body="A short private body.",
        )

    def list_drafts(self, *, limit):
        return (
            GmailDraft(
                draft_id="draft-2",
                to="alex@example.com",
                subject="Hello",
                body="Body.",
            ),
        )

    def create_draft(self, to, subject, body):
        self.draft_arguments = (to, subject, body)
        return "draft-2"

    def resolve_draft(self, *, draft_id=None, draft_index=None):
        return GmailDraft(
            draft_id="draft-2",
            to="alex@example.com",
            subject="Hello",
            body="Body.",
        )

    def send_draft(self, draft_id):
        self.sent_draft_id = draft_id
        return GmailDraft(
            draft_id=draft_id,
            to="alex@example.com",
            subject="Hello",
            body="Body.",
        )

    def delete_draft(self, draft_id):
        self.deleted_draft_id = draft_id
        return GmailDraft(
            draft_id=draft_id,
            to="alex@example.com",
            subject="Hello",
            body="Body.",
        )


def _tool_context(tmp_path, service):
    settings = load_settings({}, root=tmp_path)
    return ToolContext(
        settings=settings, services={"gmail_service": service}
    )


def test_list_tool_formats_a_safe_summary(tmp_path) -> None:
    context = _tool_context(tmp_path, FakeGmailTools())

    result = list_unread_emails(
        ListUnreadEmailsArgs(limit=3), context
    )

    assert result.ok is True
    assert "Subject One" in result.message
    assert result.history_text == "Listed unread email."
    assert result.data["count"] == 1


def test_read_tool_returns_an_excerpt_without_storing_it(
    tmp_path,
) -> None:
    context = _tool_context(tmp_path, FakeGmailTools())

    result = read_email(ReadEmailArgs(index=1), context)

    assert result.ok is True
    assert "A short private body." in result.message
    assert result.history_text == "Read an email."
    assert "excerpt" in result.data


def test_draft_tool_returns_success_message(tmp_path) -> None:
    fake = FakeGmailTools()
    context = _tool_context(tmp_path, fake)

    result = create_gmail_draft(
        CreateGmailDraftArgs(
            to="alex@example.com",
            subject="Hello",
            body="Body.",
        ),
        context,
    )

    assert result.ok is True
    assert result.data["draft_id"] == "draft-2"
    assert fake.draft_arguments == (
        "alex@example.com",
        "Hello",
        "Body.",
    )
    assert result.history_text == "Created a Gmail draft."


def test_list_draft_tool_formats_a_numbered_summary(tmp_path) -> None:
    context = _tool_context(tmp_path, FakeGmailTools())

    result = list_gmail_drafts(ListGmailDraftsArgs(limit=3), context)

    assert result.ok is True
    assert "1. Hello - alex@example.com" in result.message
    assert result.history_text == "Listed Gmail drafts."
    assert result.data["count"] == 1
    assert "body" not in result.data["drafts"][0]


def test_send_tool_reports_the_confirmed_draft_recipient(tmp_path) -> None:
    fake = FakeGmailTools()
    context = _tool_context(tmp_path, fake)

    result = send_gmail_draft(SendGmailDraftArgs(), context)

    assert result.ok is True
    assert fake.sent_draft_id == "draft-2"
    assert result.message == "Email sent to alex@example.com."
    assert result.history_text == "Sent the Gmail draft."
    assert result.data == {
        "to": "alex@example.com",
        "subject": "Hello",
    }


def test_send_tool_uses_a_frozen_existing_draft_id(tmp_path) -> None:
    fake = FakeGmailTools()
    context = _tool_context(tmp_path, fake)

    result = send_gmail_draft(
        SendGmailDraftArgs(draft_id="draft-7"), context
    )

    assert result.ok is True
    assert fake.sent_draft_id == "draft-7"


def test_delete_tool_uses_a_frozen_existing_draft_id(tmp_path) -> None:
    fake = FakeGmailTools()
    context = _tool_context(tmp_path, fake)

    result = delete_gmail_draft(
        DeleteGmailDraftArgs(draft_id="draft-7"), context
    )

    assert result.ok is True
    assert fake.deleted_draft_id == "draft-7"
    assert result.message == "Deleted the Gmail draft to alex@example.com."
    assert result.history_text == "Deleted the Gmail draft."
    assert result.data == {
        "to": "alex@example.com",
        "subject": "Hello",
    }


def test_delete_tool_can_resolve_a_numbered_draft(tmp_path) -> None:
    fake = FakeGmailTools()
    context = _tool_context(tmp_path, fake)

    result = delete_gmail_draft(
        DeleteGmailDraftArgs(draft_index=1), context
    )

    assert result.ok is True
    assert fake.deleted_draft_id == "draft-2"


def test_gmail_tool_surfaces_configuration_error(tmp_path) -> None:
    class Broken:
        def list_summaries(self, **kwargs):
            raise GmailNotConfigured("Gmail isn't set up yet.")

    context = _tool_context(tmp_path, Broken())

    result = list_unread_emails(ListUnreadEmailsArgs(), context)

    assert result.ok is False
    assert result.error_code == "gmail_not_configured"
