"""A scriptable, offline AI client for tests and demos."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence

from ai.base import AIClient, AIResponseError
from app.models import (
    ChatArgs,
    Intent,
    IntentCall,
    IntentValidationError,
    parse_ai_response,
)


class MockAIClient(AIClient):
    """Returns queued responses; falls back to a harmless chat reply.

    Items may be raw JSON strings, already validated ``IntentCall`` objects,
    or exceptions to raise. Nothing here touches the network.
    """

    def __init__(
        self,
        responses: Iterable[str | IntentCall | Exception] = (),
    ) -> None:
        self._responses: deque[str | IntentCall | Exception] = deque(
            responses
        )
        self.calls: list[str] = []
        self.histories: list[tuple[tuple[str, str], ...]] = []

    def interpret(
        self,
        text: str,
        *,
        history: Sequence[tuple[str, str]] = (),
    ) -> IntentCall:
        self.calls.append(text)
        self.histories.append(tuple(history))

        if not self._responses:
            return IntentCall(
                intent=Intent.CHAT,
                arguments=ChatArgs(message="Mock response."),
            )

        item = self._responses.popleft()
        if isinstance(item, Exception):
            raise item
        if isinstance(item, IntentCall):
            return item
        try:
            return parse_ai_response(item)
        except IntentValidationError as error:
            raise AIResponseError(
                "The mock AI returned an unusable response.",
                code=error.code,
            ) from None
