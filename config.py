"""Application settings and secret-safe logging.

This module is deliberately dependency-light: it reads the environment,
validates the values the rest of the app relies on, and builds a log
pipeline that redacts credentials before anything reaches a file.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_NEWS_RSS_URL: Final[str] = (
    "https://news.google.com/rss?hl=en-IN&gl=IN&ceid=IN:en"
)
SUPPORTED_AI_PROVIDERS: Final[frozenset[str]] = frozenset({"gemini"})

_STT_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(?:-[A-Za-z]{2,8})?$")
_HTTP_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class Settings:
    """Validated, immutable application configuration."""

    ai_provider: str
    ai_model: str
    gemini_api_key: str
    user_name: str
    assistant_name: str
    stt_model: str
    stt_language: str
    news_rss_url: str
    weather_location: str
    project_root: Path

    @property
    def ai_enabled(self) -> bool:
        """True only when the cloud brain is fully configured."""
        return (
            self.ai_provider in SUPPORTED_AI_PROVIDERS
            and bool(self.ai_model)
            and bool(self.gemini_api_key)
        )

    @property
    def credentials_path(self) -> Path:
        return self.project_root / "credentials.json"

    @property
    def token_path(self) -> Path:
        return self.project_root / "token.json"

    @property
    def screenshots_dir(self) -> Path:
        return self.project_root / "screenshots"

    @property
    def logs_dir(self) -> Path:
        return self.project_root / "logs"

    @property
    def cache_dir(self) -> Path:
        return self.project_root / ".cache"

    def __repr__(self) -> str:
        # Never allow the API key to leak through repr/debug logging.
        masked_key = "***" if self.gemini_api_key else ""
        return (
            f"Settings(ai_provider={self.ai_provider!r}, "
            f"ai_model={self.ai_model!r}, gemini_api_key={masked_key!r}, "
            f"user_name={self.user_name!r}, "
            f"assistant_name={self.assistant_name!r}, "
            f"stt_model={self.stt_model!r}, "
            f"stt_language={self.stt_language!r}, "
            f"news_rss_url={self.news_rss_url!r}, "
            f"weather_location={self.weather_location!r}, "
            f"project_root={str(self.project_root)!r})"
        )


def _text(source: Mapping[str, str], key: str, default: str) -> str:
    value = source.get(key)
    if not isinstance(value, str):
        return default
    value = value.strip()
    return value or default


def load_settings(
    environ: Mapping[str, str] | None = None,
    *,
    root: Path | str | None = None,
) -> Settings:
    """Load settings from ``.env`` and the process environment.

    Passing ``environ`` skips dotenv loading, which keeps tests hermetic.
    Missing values never raise: the app must start without an API key.
    """
    project_root = Path(root).resolve() if root is not None else PROJECT_ROOT
    if environ is None:
        load_dotenv(dotenv_path=project_root / ".env", override=False)
        source: Mapping[str, str] = os.environ
    else:
        source = environ

    provider = _text(source, "AI_PROVIDER", "gemini").casefold()
    ai_model = _text(source, "AI_MODEL", "")
    api_key = _text(source, "GEMINI_API_KEY", "")
    user_name = _text(source, "USER_NAME", "Manvith")
    assistant_name = _text(source, "ASSISTANT_NAME", "JARVIS")

    stt_model = _text(source, "STT_MODEL", "base.en")
    if not _STT_MODEL_RE.fullmatch(stt_model):
        stt_model = "base.en"

    stt_language = _text(source, "STT_LANGUAGE", "en")
    if not _LANGUAGE_RE.fullmatch(stt_language):
        stt_language = "en"

    news_rss_url = _text(source, "NEWS_RSS_URL", DEFAULT_NEWS_RSS_URL)
    if not _HTTP_URL_RE.match(news_rss_url):
        news_rss_url = DEFAULT_NEWS_RSS_URL

    weather_location = _text(source, "WEATHER_LOCATION", "")[:100]
    weather_location = "".join(
        character for character in weather_location if character.isprintable()
    ).strip()

    return Settings(
        ai_provider=provider,
        ai_model=ai_model,
        gemini_api_key=api_key,
        user_name=user_name,
        assistant_name=assistant_name,
        stt_model=stt_model,
        stt_language=stt_language,
        news_rss_url=news_rss_url,
        weather_location=weather_location,
        project_root=project_root,
    )


# --- Secret redaction ---------------------------------------------------

_REDACTION_PATTERNS: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?"
            r"-----END [A-Z ]*PRIVATE KEY-----",
            re.DOTALL,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bya29\.[0-9A-Za-z._\-]+"), "[REDACTED_TOKEN]"),
    (re.compile(r"\b1//[0-9A-Za-z._\-]{10,}"), "[REDACTED_TOKEN]"),
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=\-]{8,}"),
        "Bearer [REDACTED]",
    ),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|"
            r"token|client[_-]?secret|secret|password)\b(\s*[=:]\s*)"
            r"(\"[^\"]*\"|'[^']*'|[^\s,;}\]]+)"
        ),
        r"\1\2[REDACTED]",
    ),
)


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    """Mask credentials in free-form text before it is logged or shown."""
    if not text:
        return text
    for secret in secrets:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[REDACTED]")
    for pattern, replacement in _REDACTION_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


class RedactingFormatter(logging.Formatter):
    """Formatter that scrubs secrets after the full record is rendered."""

    def __init__(
        self,
        fmt: str | None = None,
        datefmt: str | None = None,
        *,
        secrets: Iterable[str] = (),
    ) -> None:
        super().__init__(fmt, datefmt)
        self._secrets = tuple(secret for secret in secrets if secret)

    def format(self, record: logging.LogRecord) -> str:
        return redact(super().format(record), self._secrets)


def setup_logging(
    settings: Settings,
    level: int = logging.INFO,
    *,
    console: bool = True,
) -> logging.Logger:
    """Configure rotating file + console logging with redaction.

    Safe to call more than once: only handlers installed here are replaced.
    """
    root = logging.getLogger()
    root.setLevel(level)
    for handler in list(root.handlers):
        if getattr(handler, "_jarvis_managed", False):
            root.removeHandler(handler)
            handler.close()

    formatter = RedactingFormatter(
        "%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        "%Y-%m-%d %H:%M:%S",
        secrets=(settings.gemini_api_key,),
    )

    if console:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler._jarvis_managed = True  # type: ignore[attr-defined]
        root.addHandler(stream_handler)

    try:
        settings.logs_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            settings.logs_dir / "jarvis.log",
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError:
        logging.getLogger(__name__).warning(
            "File logging is unavailable; continuing with console logging."
        )
    else:
        file_handler.setFormatter(formatter)
        file_handler._jarvis_managed = True  # type: ignore[attr-defined]
        root.addHandler(file_handler)

    for noisy_logger in ("httpx", "urllib3", "googleapiclient"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logging.getLogger("jarvis")
