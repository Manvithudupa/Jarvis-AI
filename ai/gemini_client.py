"""Gemini implementation of the AI client.

The API key is held only in memory, never logged, and never placed in an
exception message. All model output is re-validated by ``parse_ai_response``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, Final

from ai.base import (
    AIClient,
    AIConfigurationError,
    AIResponseError,
    AIRateLimitedError,
    AIUnavailableError,
    build_system_instruction,
    build_user_prompt,
)
from app.models import IntentCall, IntentValidationError, parse_ai_response

logger = logging.getLogger(__name__)

_RATE_LIMIT_STATUS: Final[int] = 429
_RETRYABLE_STATUS: Final[frozenset[int]] = frozenset(
    {429, 500, 502, 503, 504}
)


def _http_status(error: Exception) -> int | None:
    """Best-effort status extraction without depending on SDK internals."""
    for attribute in ("code", "status_code"):
        value = getattr(error, attribute, None)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            continue
    response = getattr(error, "response", None)
    if response is not None:
        try:
            return int(getattr(response, "status_code"))
        except (TypeError, ValueError):
            return None
    return None


class GeminiClient(AIClient):
    """Cloud brain backed by Google AI Studio's Gemini API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        assistant_name: str,
        user_name: str,
        timeout_seconds: float = 20.0,
        max_retries: int = 1,
        generate_content: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key or not model:
            raise AIConfigurationError(
                "Gemini is not configured. Add GEMINI_API_KEY and AI_MODEL "
                "to .env, then restart."
            )
        self._api_key = api_key
        self._model = model
        self._timeout_seconds = max(5.0, min(float(timeout_seconds), 120.0))
        self._max_retries = max(0, min(int(max_retries), 2))
        self._generate_content = generate_content
        self._sleep = sleep
        self._sdk_client: Any = None
        self._system_instruction = build_system_instruction(
            assistant_name, user_name
        )

    def _config(self) -> dict[str, Any]:
        return {
            "system_instruction": self._system_instruction,
            "response_mime_type": "application/json",
            "temperature": 0.2,
            "max_output_tokens": 1_024,
        }

    def _generate(self, prompt: str) -> Any:
        if self._generate_content is not None:
            return self._generate_content(
                model=self._model,
                contents=prompt,
                config=self._config(),
            )

        if self._sdk_client is None:
            # Imported lazily so the app can start without this optional path
            # and so tests never need the SDK or network access.
            from google import genai
            from google.genai import types as genai_types

            self._sdk_client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(
                    timeout=int(self._timeout_seconds * 1_000)
                ),
            )

        return self._sdk_client.models.generate_content(
            model=self._model,
            contents=prompt,
            config=self._config(),
        )

    def interpret(
        self,
        text: str,
        *,
        history: Sequence[tuple[str, str]] = (),
    ) -> IntentCall:
        prompt = build_user_prompt(text, history)
        attempts = 1 + self._max_retries
        last_rate_limit = False

        for attempt in range(attempts):
            last_rate_limit = False
            try:
                response = self._generate(prompt)
            except Exception as error:
                status = _http_status(error)
                last_rate_limit = status == _RATE_LIMIT_STATUS
                can_retry = (
                    status in _RETRYABLE_STATUS and attempt + 1 < attempts
                )
                if can_retry:
                    self._sleep(0.75 if last_rate_limit else 0.5)
                    continue
                logger.warning(
                    "AI request failed status=%s attempt=%s",
                    status,
                    attempt + 1,
                )
                if last_rate_limit:
                    raise AIRateLimitedError(
                        "The AI service is rate limiting requests. "
                        "Please try again in a moment."
                    ) from None
                raise AIUnavailableError(
                    "The AI service is unavailable right now."
                ) from None

            raw = getattr(response, "text", None)
            if not isinstance(raw, str) or not raw.strip():
                raise AIResponseError(
                    "The AI returned an empty response.",
                    code="empty_ai_response",
                )
            try:
                return parse_ai_response(raw)
            except IntentValidationError as error:
                logger.warning("AI returned unusable output code=%s", error.code)
                raise AIResponseError(
                    "The AI returned a response I couldn't safely use.",
                    code=error.code,
                ) from None

        if last_rate_limit:
            raise AIRateLimitedError(
                "The AI service is rate limiting requests. "
                "Please try again in a moment."
            )
        raise AIUnavailableError("The AI service is unavailable right now.")
