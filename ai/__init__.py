"""AI client abstractions used by the router and service."""

from ai.base import (
    AIClient,
    AIConfigurationError,
    AIError,
    AIRateLimitedError,
    AIResponseError,
    AIUnavailableError,
)
from ai.gemini_client import GeminiClient
from ai.mock_client import MockAIClient

__all__ = [
    "AIClient",
    "AIConfigurationError",
    "AIError",
    "AIRateLimitedError",
    "AIResponseError",
    "AIUnavailableError",
    "GeminiClient",
    "MockAIClient",
]
