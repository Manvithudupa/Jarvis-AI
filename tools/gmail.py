"""Gmail integration with desktop OAuth and read-only + compose scopes.

Drafts can be listed, created, sent, and deleted. Sending and deletion
always require a confirmation showing the exact recipient, subject, and
body. The broader gmail.send scope is not requested. Tokens, bodies, and
API keys are never logged.
"""

from __future__ import annotations

import base64
import logging
import re
import threading
from dataclasses import dataclass
from email import policy
from email.message import EmailMessage
from email.parser import BytesParser
from email.utils import formataddr, parseaddr
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from app.models import (
    CreateGmailDraftArgs,
    DeleteGmailDraftArgs,
    Intent,
    ListGmailDraftsArgs,
    ListUnreadEmailsArgs,
    ReadEmailArgs,
    SendGmailDraftArgs,
    ToolResult,
)
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)

READONLY_SCOPE = "https://www.googleapis.com/auth/gmail.readonly"
COMPOSE_SCOPE = "https://www.googleapis.com/auth/gmail.compose"
SCOPES = (READONLY_SCOPE, COMPOSE_SCOPE)
MAX_BODY_CHARS = 4_000
MAX_LISTED = 10

_EMAIL_RE = re.compile(r"^[^@\s,;<>]+@[^@\s,;<>]+\.[A-Za-z]{2,}$")


class GmailError(Exception):
    code = "gmail_error"


class GmailNotConfigured(GmailError):
    code = "gmail_not_configured"


class GmailAuthError(GmailError):
    code = "gmail_auth_error"


class GmailUnavailable(GmailError):
    code = "gmail_unavailable"


class InvalidRecipient(GmailError):
    code = "invalid_recipient"


class GmailDraftMissing(GmailError):
    code = "gmail_draft_missing"


@dataclass(frozen=True, slots=True)
class EmailSummary:
    message_id: str
    sender: str
    subject: str
    date: str


@dataclass(frozen=True, slots=True)
class EmailDetail(EmailSummary):
    body: str


@dataclass(frozen=True, slots=True)
class GmailDraft:
    draft_id: str
    to: str
    subject: str
    body: str


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        if tag.casefold() in {"script", "style"}:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.casefold() in {"script", "style"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            self.parts.append(data)


def _html_to_text(value: str) -> str:
    parser = _HTMLTextExtractor()
    try:
        parser.feed(value)
        parser.close()
    except Exception:
        return value
    return " ".join(parser.parts)


def _flatten(value: str, limit: int) -> str:
    return " ".join(str(value).split())[:limit].strip()


def validate_recipient(value: str) -> str:
    name, address = parseaddr((value or "").strip())
    if (
        not address
        or not _EMAIL_RE.fullmatch(address)
        or any(character in address for character in ",;<>")
    ):
        raise InvalidRecipient(
            "I need a complete email address before creating the draft."
        )
    display = _flatten(name, 100)
    return formataddr((display, address)) if display else address


def build_draft_mime(to: str, subject: str, body: str) -> str:
    """Build the base64url RFC 2822 message used by the Gmail drafts API."""
    recipient = validate_recipient(to)
    message = EmailMessage(policy=policy.default)
    message["To"] = recipient
    if subject:
        message["Subject"] = subject
    message.set_content(body, subtype="plain", charset="utf-8")
    return base64.urlsafe_b64encode(message.as_bytes()).decode("ascii")


def _decode_raw_message(raw: str) -> bytes:
    padded = raw + "=" * (-len(raw) % 4)
    return base64.urlsafe_b64decode(padded)


def _extract_body(message) -> str:
    try:
        part = message.get_body(preferencelist=("plain", "html"))
        if part is None:
            return ""
        content = part.get_content()
        if not isinstance(content, str):
            return ""
        if part.get_content_subtype() == "html":
            content = _html_to_text(content)
    except Exception:
        return ""

    content = content.replace("\r\n", "\n").replace("\r", "\n")
    content = re.sub(r"\n{3,}", "\n\n", content).strip()
    return content[:MAX_BODY_CHARS]


def _headers_from_message(message) -> tuple[str, str, str]:
    sender = _flatten(str(message.get("From", "Unknown sender")), 200)
    subject = _flatten(str(message.get("Subject", "(no subject)")), 200)
    date = _flatten(str(message.get("Date", "")), 80)
    return sender, subject, date


def _summary_from_metadata(
    message: dict[str, Any], fallback_id: str
) -> EmailSummary:
    payload = message.get("payload") or {}
    headers = {
        str(header.get("name", "")).casefold(): str(
            header.get("value", "")
        )
        for header in payload.get("headers") or []
        if isinstance(header, dict)
    }
    return EmailSummary(
        message_id=str(message.get("id") or fallback_id),
        sender=_flatten(headers.get("from", "Unknown sender"), 200),
        subject=_flatten(headers.get("subject", "(no subject)"), 200),
        date=_flatten(headers.get("date", ""), 80),
    )


def _draft_from_response(
    draft: dict[str, Any], fallback_id: str
) -> GmailDraft:
    """Parse a Gmail draft resource without exposing its body in history."""
    draft_id = str(draft.get("id") or fallback_id)
    message = draft.get("message") or {}
    if not isinstance(message, dict):
        message = {}

    raw = message.get("raw")
    if raw:
        try:
            parsed = BytesParser(policy=policy.default).parsebytes(
                _decode_raw_message(str(raw))
            )
        except Exception:
            parsed = None
        if parsed is not None:
            to = _flatten(str(parsed.get("To") or ""), 500)
            subject = _flatten(str(parsed.get("Subject") or ""), 200)
            body = _extract_body(parsed)
            if not body:
                body = _flatten(str(message.get("snippet") or ""), 1_000)
            return GmailDraft(
                draft_id=draft_id,
                to=to,
                subject=subject,
                body=body,
            )

    payload = message.get("payload") or {}
    headers = {
        str(header.get("name", "")).casefold(): str(
            header.get("value", "")
        )
        for header in payload.get("headers") or []
        if isinstance(header, dict)
    }
    return GmailDraft(
        draft_id=draft_id,
        to=_flatten(headers.get("to", ""), 500),
        subject=_flatten(headers.get("subject", ""), 200),
        body=_flatten(str(message.get("snippet") or ""), 1_000),
    )


class GmailService:
    """Lazily authenticated Gmail client with an injectable API for tests."""

    def __init__(
        self,
        credentials_path: Path,
        token_path: Path,
        *,
        scopes: tuple[str, ...] = SCOPES,
        api_service: Any = None,
        flow_factory: Any = None,
    ) -> None:
        self._credentials_path = Path(credentials_path)
        self._token_path = Path(token_path)
        self._scopes = tuple(scopes)
        self._api = api_service
        self._flow_factory = flow_factory
        self._lock = threading.Lock()
        self._last_draft: GmailDraft | None = None

    @property
    def last_draft(self) -> GmailDraft | None:
        return self._last_draft

    def _save_token(self, credentials) -> None:
        try:
            self._token_path.write_text(
                credentials.to_json(), encoding="utf-8"
            )
            self._token_path.chmod(0o600)
        except OSError:
            logger.warning("Could not save the Gmail authorization token.")

    def _authorize(self):
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        if self._token_path.exists():
            try:
                credentials = Credentials.from_authorized_user_file(
                    str(self._token_path), list(self._scopes)
                )
            except Exception:
                raise GmailAuthError(
                    "Gmail's saved authorization is unreadable. "
                    "Delete token.json and try again."
                ) from None

            if not credentials.valid:
                if credentials.expired and credentials.refresh_token:
                    try:
                        credentials.refresh(Request())
                    except Exception:
                        raise GmailAuthError(
                            "Gmail authorization has expired. Delete "
                            "token.json and reconnect Gmail."
                        ) from None
                    self._save_token(credentials)
                else:
                    raise GmailAuthError(
                        "Gmail needs to be reconnected. Delete token.json "
                        "and try again."
                    )
            return credentials

        if not self._credentials_path.is_file():
            raise GmailNotConfigured(
                "Gmail isn't set up yet. Save your Google OAuth desktop "
                "credentials as credentials.json in the project folder."
            )

        try:
            if self._flow_factory is not None:
                flow = self._flow_factory()
            else:
                from google_auth_oauthlib.flow import InstalledAppFlow

                flow = InstalledAppFlow.from_client_secrets_file(
                    str(self._credentials_path), list(self._scopes)
                )
            credentials = flow.run_local_server(port=0)
        except Exception:
            raise GmailAuthError(
                "Gmail authorization didn't complete. Please try again."
            ) from None
        if not credentials or not getattr(credentials, "valid", False):
            raise GmailAuthError("Gmail authorization did not succeed.")
        self._save_token(credentials)
        return credentials

    def _get_api(self):
        with self._lock:
            if self._api is not None:
                return self._api

            credentials = self._authorize()
            try:
                from googleapiclient.discovery import build

                self._api = build(
                    "gmail",
                    "v1",
                    credentials=credentials,
                    cache_discovery=False,
                )
            except Exception:
                raise GmailAuthError(
                    "Gmail could not be opened with those credentials."
                ) from None
            return self._api

    def _get_draft(self, api, draft_id: str) -> GmailDraft:
        try:
            draft = (
                api.users()
                .drafts()
                .get(userId="me", id=draft_id, format="raw")
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't read that Gmail draft."
            ) from None
        return _draft_from_response(draft, draft_id)

    def list_drafts(
        self, *, limit: int = 5
    ) -> tuple[GmailDraft, ...]:
        limit = max(1, min(int(limit), MAX_LISTED))
        api = self._get_api()
        try:
            response = (
                api.users()
                .drafts()
                .list(userId="me", maxResults=limit)
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't reach Gmail right now."
            ) from None

        drafts: list[GmailDraft] = []
        for item in response.get("drafts") or []:
            if not isinstance(item, dict) or not item.get("id"):
                continue
            drafts.append(self._get_draft(api, str(item["id"])))
        return tuple(drafts)

    def get_draft(self, draft_id: str) -> GmailDraft:
        return self._get_draft(self._get_api(), draft_id)

    def resolve_draft(
        self,
        *,
        draft_id: str | None = None,
        draft_index: int | None = None,
    ) -> GmailDraft:
        if draft_id:
            return self.get_draft(draft_id)
        if draft_index is not None:
            drafts = self.list_drafts(
                limit=min(max(int(draft_index), 5), MAX_LISTED)
            )
            if not drafts:
                raise GmailDraftMissing("You don't have any Gmail drafts.")
            if draft_index > len(drafts):
                count = len(drafts)
                raise GmailDraftMissing(
                    f"I only found {count} Gmail draft"
                    f"{'s' if count != 1 else ''}."
                )
            return drafts[draft_index - 1]
        if self._last_draft is not None:
            return self._last_draft
        drafts = self.list_drafts(limit=1)
        if not drafts:
            raise GmailDraftMissing("You don't have any Gmail drafts.")
        return drafts[0]

    def list_summaries(
        self, *, limit: int = 5, unread_only: bool = True
    ) -> tuple[EmailSummary, ...]:
        limit = max(1, min(int(limit), MAX_LISTED))
        api = self._get_api()
        query = "is:unread" if unread_only else "in:inbox"
        try:
            response = (
                api.users()
                .messages()
                .list(userId="me", q=query, maxResults=limit)
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't reach Gmail right now."
            ) from None

        message_ids = [
            str(item["id"])
            for item in (response.get("messages") or [])
            if isinstance(item, dict) and item.get("id")
        ][:limit]
        summaries: list[EmailSummary] = []
        for message_id in message_ids:
            try:
                message = (
                    api.users()
                    .messages()
                    .get(
                        userId="me",
                        id=message_id,
                        format="metadata",
                        metadataHeaders=["From", "Subject", "Date"],
                    )
                    .execute()
                ) or {}
            except Exception:
                raise GmailUnavailable(
                    "I couldn't read your email list right now."
                ) from None
            summaries.append(
                _summary_from_metadata(message, message_id)
            )
        return tuple(summaries)

    def read_email(
        self, *, index: int = 1, unread_only: bool = True
    ) -> EmailDetail:
        if index < 1:
            raise GmailError(
                "Email numbers start at 1.", code="invalid_email_index"
            )

        api = self._get_api()
        query = "is:unread" if unread_only else "in:inbox"
        try:
            response = (
                api.users()
                .messages()
                .list(
                    userId="me",
                    q=query,
                    maxResults=min(max(index, 5), 50),
                )
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't reach Gmail right now."
            ) from None

        message_ids = [
            str(item["id"])
            for item in (response.get("messages") or [])
            if isinstance(item, dict) and item.get("id")
        ]
        if not message_ids:
            raise GmailError(
                "You have no unread emails."
                if unread_only
                else "I couldn't find any emails.",
                code="no_emails",
            )
        if index > len(message_ids):
            raise GmailError(
                f"I only found {len(message_ids)} emails.",
                code="email_not_found",
            )

        try:
            message = (
                api.users()
                .messages()
                .get(
                    userId="me",
                    id=message_ids[index - 1],
                    format="raw",
                )
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't read that email right now."
            ) from None

        raw = message.get("raw")
        if not raw:
            raise GmailUnavailable("That email has no readable content.")
        try:
            parsed = BytesParser(policy=policy.default).parsebytes(
                _decode_raw_message(str(raw))
            )
        except Exception:
            raise GmailUnavailable(
                "That email has no readable content."
            ) from None

        sender, subject, date = _headers_from_message(parsed)
        body = _extract_body(parsed)
        if not body:
            body = _flatten(str(message.get("snippet", "")), 500)
        return EmailDetail(
            message_id=str(message.get("id") or message_ids[index - 1]),
            sender=sender,
            subject=subject,
            date=date,
            body=body,
        )

    def create_draft(self, to: str, subject: str, body: str) -> str:
        raw = build_draft_mime(to, subject, body)
        api = self._get_api()
        try:
            draft = (
                api.users()
                .drafts()
                .create(userId="me", body={"message": {"raw": raw}})
                .execute()
            ) or {}
        except Exception:
            raise GmailUnavailable(
                "I couldn't create the draft in Gmail."
            ) from None
        draft_id = str(draft.get("id", ""))
        if not draft_id:
            raise GmailUnavailable(
                "Gmail did not return a draft identifier."
            )
        self._last_draft = GmailDraft(
            draft_id=draft_id,
            to=to,
            subject=subject,
            body=body,
        )
        return draft_id

    def send_draft(self, draft_id: str) -> GmailDraft:
        draft = self.get_draft(draft_id)
        api = self._get_api()
        try:
            (
                api.users()
                .drafts()
                .send(userId="me", body={"id": draft_id})
                .execute()
            )
        except Exception:
            raise GmailUnavailable(
                "I couldn't send that draft. It may have been deleted, or "
                "Gmail is unavailable."
            ) from None
        if (
            self._last_draft is not None
            and self._last_draft.draft_id == draft_id
        ):
            self._last_draft = None
        return draft

    def send_last_draft(self) -> GmailDraft:
        draft = self._last_draft
        if draft is None:
            raise GmailDraftMissing(
                "I don't have a draft from this session. Create a draft first."
            )
        return self.send_draft(draft.draft_id)

    def delete_draft(self, draft_id: str) -> GmailDraft:
        draft = self.get_draft(draft_id)
        api = self._get_api()
        try:
            (
                api.users()
                .drafts()
                .delete(userId="me", id=draft_id)
                .execute()
            )
        except Exception:
            raise GmailUnavailable(
                "I couldn't delete that draft. It may already have been "
                "deleted, or Gmail is unavailable."
            ) from None
        if (
            self._last_draft is not None
            and self._last_draft.draft_id == draft_id
        ):
            self._last_draft = None
        return draft


def get_gmail_service(context: ToolContext):
    existing = context.services.get("gmail_service")
    if existing is not None:
        return existing
    service = GmailService(
        context.settings.credentials_path,
        context.settings.token_path,
    )
    context.services["gmail_service"] = service
    return service


def _truncate(message: str, limit: int = 1_000) -> str:
    return message if len(message) <= limit else message[: limit - 3] + "..."


@tool(
    Intent.LIST_UNREAD_EMAILS,
    ListUnreadEmailsArgs,
    description="List a few unread Gmail messages.",
)
def list_unread_emails(
    args: ListUnreadEmailsArgs, context: ToolContext
) -> ToolResult:
    service = get_gmail_service(context)
    try:
        emails = service.list_summaries(
            limit=args.limit, unread_only=True
        )
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    if not emails:
        return ToolResult.success(
            "You have no unread emails.",
            history_text="Checked unread email.",
            count=0,
        )

    lines = [
        f"{index}. {email.subject} - {email.sender}"
        for index, email in enumerate(emails, start=1)
    ]
    message = (
        f"You have {len(emails)} unread email"
        f"{'s' if len(emails) != 1 else ''}:\n" + "\n".join(lines)
    )
    return ToolResult.success(
        _truncate(message),
        history_text="Listed unread email.",
        count=len(emails),
        emails=[
            {
                "message_id": email.message_id,
                "sender": email.sender,
                "subject": email.subject,
                "date": email.date,
            }
            for email in emails
        ],
    )


@tool(
    Intent.READ_EMAIL,
    ReadEmailArgs,
    description="Read a short excerpt of one email without logging it.",
)
def read_email(args: ReadEmailArgs, context: ToolContext) -> ToolResult:
    service = get_gmail_service(context)
    try:
        email = service.read_email(
            index=args.index, unread_only=args.unread_only
        )
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    excerpt = _flatten(email.body, 350)
    message = (
        f"From {email.sender}. {email.subject}. "
        f"{excerpt or 'This email has no readable text.'}"
    )
    return ToolResult.success(
        _truncate(message),
        history_text="Read an email.",
        sender=email.sender,
        subject=email.subject,
        date=email.date,
        excerpt=excerpt,
    )


@tool(
    Intent.LIST_GMAIL_DRAFTS,
    ListGmailDraftsArgs,
    description="List existing Gmail drafts without sending them.",
)
def list_gmail_drafts(
    args: ListGmailDraftsArgs, context: ToolContext
) -> ToolResult:
    service = get_gmail_service(context)
    try:
        drafts = service.list_drafts(limit=args.limit)
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    if not drafts:
        return ToolResult.success(
            "You don't have any Gmail drafts.",
            history_text="Checked Gmail drafts.",
            count=0,
        )

    lines = [
        f"{index}. {draft.subject or '(no subject)'} - "
        f"{draft.to or '(no recipient)'}"
        for index, draft in enumerate(drafts, start=1)
    ]
    message = (
        f"You have {len(drafts)} Gmail draft"
        f"{'s' if len(drafts) != 1 else ''}:\n" + "\n".join(lines)
    )
    return ToolResult.success(
        _truncate(message),
        history_text="Listed Gmail drafts.",
        count=len(drafts),
        drafts=[
            {
                "number": index,
                "to": draft.to,
                "subject": draft.subject,
            }
            for index, draft in enumerate(drafts, start=1)
        ],
    )


@tool(
    Intent.CREATE_GMAIL_DRAFT,
    CreateGmailDraftArgs,
    requires_confirmation=True,
    description="Create a Gmail draft; sending needs separate confirmation.",
)
def create_gmail_draft(
    args: CreateGmailDraftArgs, context: ToolContext
) -> ToolResult:
    service = get_gmail_service(context)
    try:
        draft_id = service.create_draft(
            args.to, args.subject, args.body
        )
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    return ToolResult.success(
        f"Draft created for {args.to}.",
        history_text="Created a Gmail draft.",
        draft_id=draft_id,
    )


@tool(
    Intent.SEND_GMAIL_DRAFT,
    SendGmailDraftArgs,
    requires_confirmation=True,
    description="Send an existing Gmail draft after confirmation.",
)
def send_gmail_draft(
    args: SendGmailDraftArgs, context: ToolContext
) -> ToolResult:
    service = get_gmail_service(context)
    try:
        if args.draft_id is not None:
            draft = service.send_draft(args.draft_id)
        else:
            selected = service.resolve_draft(
                draft_index=args.draft_index
            )
            draft = service.send_draft(selected.draft_id)
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    return ToolResult.success(
        f"Email sent to {draft.to}.",
        history_text="Sent the Gmail draft.",
        to=draft.to,
        subject=draft.subject,
    )


@tool(
    Intent.DELETE_GMAIL_DRAFT,
    DeleteGmailDraftArgs,
    requires_confirmation=True,
    description="Permanently delete an existing Gmail draft after confirmation.",
)
def delete_gmail_draft(
    args: DeleteGmailDraftArgs, context: ToolContext
) -> ToolResult:
    service = get_gmail_service(context)
    try:
        if args.draft_id is not None:
            draft = service.delete_draft(args.draft_id)
        else:
            selected = service.resolve_draft(
                draft_index=args.draft_index
            )
            draft = service.delete_draft(selected.draft_id)
    except GmailError as error:
        return ToolResult.failure(str(error), error.code)

    message = (
        f"Deleted the Gmail draft to {draft.to}."
        if draft.to
        else "Deleted the Gmail draft."
    )
    return ToolResult.success(
        message,
        history_text="Deleted the Gmail draft.",
        to=draft.to,
        subject=draft.subject,
    )
