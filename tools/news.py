"""Key-free RSS news with a short in-memory cache."""

from __future__ import annotations

import html
import logging
import re
import threading
import time
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import feedparser

from app.models import GetNewsArgs, Intent, ToolResult
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)

MAX_ITEMS = 10
MAX_FEED_BYTES = 2_000_000
NEWS_TIMEOUT_SECONDS = 8.0
DEFAULT_CACHE_SECONDS = 600.0
_TAG_RE = re.compile(r"<[^>]+>")
_MAX_TITLE_CHARS = 160


class NewsError(Exception):
    def __init__(
        self, message: str, *, code: str = "news_unavailable"
    ) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True, slots=True)
class NewsItem:
    title: str
    source: str
    link: str
    published: str


@dataclass(frozen=True, slots=True)
class HeadlineBatch:
    items: tuple[NewsItem, ...]
    stale: bool = False


def _clean_text(value: str, limit: int = _MAX_TITLE_CHARS) -> str:
    text = html.unescape(_TAG_RE.sub("", value or ""))
    text = " ".join(text.split())
    return text[:limit].strip()


def _is_http_url(value: str) -> bool:
    parsed = urlparse(value)
    return parsed.scheme.lower() in {"http", "https"} and bool(
        parsed.hostname
    )


def _download_feed(url: str, timeout: float) -> bytes:
    request = Request(url, headers={"User-Agent": "JARVIS/0.1"})
    with urlopen(request, timeout=timeout) as response:
        return response.read(MAX_FEED_BYTES + 1)[:MAX_FEED_BYTES]


def parse_feed(raw: bytes) -> tuple[NewsItem, ...]:
    try:
        feed = feedparser.parse(raw)
    except Exception:
        raise NewsError("I couldn't read the news feed.") from None

    entries = getattr(feed, "entries", None) or []
    items: list[NewsItem] = []
    for entry in entries[:MAX_ITEMS]:
        title = _clean_text(str(entry.get("title", "")))
        link = str(entry.get("link", "")).strip()
        if not title or not _is_http_url(link):
            continue

        source_value = entry.get("source") or {}
        source = ""
        if hasattr(source_value, "get"):
            source = _clean_text(str(source_value.get("title", "")), 80)
        if not source:
            feed_title = (getattr(feed, "feed", None) or {}).get("title", "")
            source = _clean_text(str(feed_title), 80)

        published = str(
            entry.get("published") or entry.get("updated") or ""
        )[:80]
        items.append(
            NewsItem(
                title=title,
                source=source,
                link=link,
                published=published,
            )
        )

    if not items:
        raise NewsError("I couldn't find any headlines in that feed.")
    return tuple(items)


class NewsService:
    def __init__(
        self,
        *,
        fetch_bytes=None,
        clock=time.monotonic,
        cache_seconds: float = DEFAULT_CACHE_SECONDS,
    ) -> None:
        self._fetch_bytes = fetch_bytes or _download_feed
        self._clock = clock
        self._cache_seconds = max(30.0, float(cache_seconds))
        self._cache: dict[str, tuple[float, tuple[NewsItem, ...]]] = {}
        self._lock = threading.Lock()

    def headlines(
        self, url: str, limit: int, timeout: float = NEWS_TIMEOUT_SECONDS
    ) -> HeadlineBatch:
        limit = max(1, min(int(limit), MAX_ITEMS))
        with self._lock:
            cached = self._cache.get(url)
            if (
                cached is not None
                and self._clock() - cached[0] < self._cache_seconds
            ):
                return HeadlineBatch(cached[1][:limit])

        try:
            items = parse_feed(self._fetch_bytes(url, timeout))
        except Exception as error:
            logger.warning(
                "News fetch failed error=%s", type(error).__name__
            )
            with self._lock:
                stale = self._cache.get(url)
            if stale is not None:
                return HeadlineBatch(stale[1][:limit], stale=True)
            if isinstance(error, NewsError):
                raise
            raise NewsError(
                "I couldn't reach the news service."
            ) from None

        with self._lock:
            self._cache[url] = (self._clock(), items)
        return HeadlineBatch(items[:limit])

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()


default_news_service = NewsService()


def get_news_service(context: ToolContext):
    service = context.services.get("news_service")
    return service if service is not None else default_news_service


@tool(
    Intent.GET_NEWS,
    GetNewsArgs,
    description="Fetch a few current headlines from a free RSS feed.",
)
def get_news(args: GetNewsArgs, context: ToolContext) -> ToolResult:
    service = get_news_service(context)
    try:
        batch = service.headlines(
            context.settings.news_rss_url, args.limit
        )
    except NewsError as error:
        return ToolResult.failure(str(error), error.code)

    lines: list[str] = []
    used = 0
    for index, item in enumerate(batch.items, start=1):
        suffix = f" - {item.source}" if item.source else ""
        line = f"{index}. {item.title}{suffix}"
        if used + len(line) > 900:
            break
        lines.append(line)
        used += len(line) + 1

    prefix = (
        "The feed is unavailable, so here are cached headlines:\n"
        if batch.stale
        else "Latest headlines:\n"
    )
    message = (prefix + "\n".join(lines)).strip()[:1_000]
    return ToolResult.success(
        message,
        history_text=f"Shared {len(batch.items)} news headlines.",
        items=[asdict(item) for item in batch.items],
        stale=batch.stale,
    )
