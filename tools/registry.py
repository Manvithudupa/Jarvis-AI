"""The static tool allowlist and the only execution path in the app.

There is no dynamic import, no eval, and no shell. A tool runs only when
its intent was registered here at import time and its arguments validate.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from app.models import Intent, ToolResult

if TYPE_CHECKING:
    from config import Settings

logger = logging.getLogger(__name__)

ToolHandler = Callable[[BaseModel, Any], ToolResult]


@dataclass(slots=True)
class ToolContext:
    """Dependencies injected into tools; never controlled by the AI."""

    settings: "Settings"
    speaker: Any = None
    services: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    """Everything the registry knows about one permitted action."""

    intent: Intent
    args_model: type[BaseModel]
    handler: ToolHandler
    requires_confirmation: bool = False
    timeout_seconds: float = 10.0
    description: str = ""


class ToolRegistry:
    """An allowlist of tools, safe to instantiate per test or app."""

    def __init__(self) -> None:
        self._tools: dict[Intent, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not isinstance(spec.args_model, type) or not issubclass(
            spec.args_model, BaseModel
        ):
            raise TypeError("args_model must be a pydantic BaseModel subclass")
        if not callable(spec.handler):
            raise TypeError("handler must be callable")
        if spec.intent in self._tools:
            raise ValueError(
                f"A tool is already registered for {spec.intent.value!r}"
            )
        if spec.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        self._tools[spec.intent] = spec

    def get(self, intent: Intent) -> ToolSpec | None:
        return self._tools.get(intent)

    def __contains__(self, intent: object) -> bool:
        return intent in self._tools

    @property
    def specs(self) -> tuple[ToolSpec, ...]:
        return tuple(self._tools[intent] for intent in sorted(self._tools))

    def execute(
        self,
        intent: Intent | str,
        arguments: BaseModel | dict[str, Any] | None = None,
        *,
        context: Any = None,
    ) -> ToolResult:
        """Validate again, then run exactly one registered handler."""
        try:
            resolved_intent = Intent(intent)
        except ValueError:
            return ToolResult.failure(
                "That action isn't available.", code="unknown_intent"
            )

        spec = self._tools.get(resolved_intent)
        if spec is None:
            return ToolResult.failure(
                "That action isn't available.", code="unknown_intent"
            )

        if isinstance(arguments, BaseModel):
            payload = arguments.model_dump()
        elif isinstance(arguments, dict):
            payload = arguments
        elif arguments is None:
            payload = {}
        else:
            return ToolResult.failure(
                "I couldn't validate that request.", code="invalid_arguments"
            )

        try:
            validated = spec.args_model.model_validate(payload)
        except ValidationError:
            # Never log the payload: it may contain private email content.
            logger.warning(
                "Rejected invalid arguments for intent=%s",
                resolved_intent.value,
            )
            return ToolResult.failure(
                "I couldn't validate that request.", code="invalid_arguments"
            )

        try:
            result = spec.handler(validated, context)
        except Exception as error:
            # Log the exception type only; messages can contain private text.
            logger.error(
                "Tool execution failed for intent=%s error=%s",
                resolved_intent.value,
                type(error).__name__,
            )
            return ToolResult.failure("That action failed.", code="tool_error")

        if not isinstance(result, ToolResult):
            logger.error(
                "Tool for intent=%s returned an invalid result",
                resolved_intent.value,
            )
            return ToolResult.failure(
                "That action returned an unexpected result.",
                code="tool_error",
            )
        return result


# Default registry used by the application. Tools self-register in Phase 4.
registry = ToolRegistry()


def tool(
    intent: Intent,
    args_model: type[BaseModel],
    *,
    requires_confirmation: bool = False,
    timeout_seconds: float = 10.0,
    description: str = "",
) -> Callable[[ToolHandler], ToolHandler]:
    """Decorator that adds a handler to the default registry."""

    def decorator(handler: ToolHandler) -> ToolHandler:
        registry.register(
            ToolSpec(
                intent=intent,
                args_model=args_model,
                handler=handler,
                requires_confirmation=requires_confirmation,
                timeout_seconds=timeout_seconds,
                description=description,
            )
        )
        return handler

    return decorator
