"""Offline RSS news tests."""

import pytest

from app.models import GetNewsArgs
from config import load_settings
from tools.news import NewsError, NewsService, get_news, parse_feed
from tools.registry import ToolContext

_RSS = b"""<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0">
  <channel>
    <title>Test Feed</title>
    <item>
      <title>First &amp; Best</title>
      <link>https://example.com/first</link>
      <pubDate>Mon, 20 Nov 2026 10:00:00 GMT</pubDate>
      <source url="https://example.com">Example Wire</source>
    </item>
    <item>
      <title>Second story</title>
      <link>https://example.com/second</link>
    </item>
    <item>
      <title>Unsafe story</title>
      <link>javascript:alert(1)</link>
    </item>
  </channel>
</rss>
"""


class FakeClock:
    def __init__(self, now: float = 1_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_parse_feed_extracts_titles_sources_and_safe_links() -> None:
    items = parse_feed(_RSS)

    assert len(items) == 2
    assert items[0].title == "First & Best"
    assert items[0].link == "https://example.com/first"
    assert items[0].source
    assert items[1].title == "Second story"
    assert all(item.link.startswith("https://") for item in items)


def test_parse_feed_rejects_feed_without_entries() -> None:
    with pytest.raises(NewsError):
        parse_feed(b"<html>not a feed</html>")


def test_cache_reuses_headlines_within_ttl() -> None:
    calls: list[str] = []
    clock = FakeClock()

    def fetch(url, timeout):
        calls.append(url)
        return _RSS

    service = NewsService(fetch_bytes=fetch, clock=clock)
    first = service.headlines("https://news.example/rss", 2)
    second = service.headlines("https://news.example/rss", 1)

    assert len(first.items) == 2
    assert len(second.items) == 1
    assert calls == ["https://news.example/rss"]

    clock.advance(601)
    service.headlines("https://news.example/rss", 1)
    assert len(calls) == 2


def test_stale_cache_is_used_when_the_feed_fails() -> None:
    clock = FakeClock()
    state = {"fail": False}

    def fetch(url, timeout):
        if state["fail"]:
            raise OSError("network down")
        return _RSS

    service = NewsService(fetch_bytes=fetch, clock=clock)
    service.headlines("https://news.example/rss", 2)

    state["fail"] = True
    clock.advance(601)
    batch = service.headlines("https://news.example/rss", 1)

    assert batch.stale is True
    assert len(batch.items) == 1


def test_failure_without_cache_raises() -> None:
    def fetch(url, timeout):
        raise OSError("network down")

    service = NewsService(fetch_bytes=fetch)

    with pytest.raises(NewsError) as caught:
        service.headlines("https://news.example/rss", 3)

    assert caught.value.code == "news_unavailable"


def test_news_tool_returns_headlines(monkeypatch, tmp_path) -> None:
    settings = load_settings({}, root=tmp_path)
    service = NewsService(fetch_bytes=lambda url, timeout: _RSS)
    context = ToolContext(
        settings=settings, services={"news_service": service}
    )

    result = get_news(GetNewsArgs(limit=2), context)

    assert result.ok is True
    assert "First & Best" in result.message
    assert result.history_text == "Shared 2 news headlines."
    assert len(result.data["items"]) == 2


def test_news_tool_returns_safe_failure(tmp_path) -> None:
    settings = load_settings({}, root=tmp_path)

    def fetch(url, timeout):
        raise OSError("offline")

    service = NewsService(fetch_bytes=fetch)
    context = ToolContext(
        settings=settings, services={"news_service": service}
    )

    result = get_news(GetNewsArgs(limit=3), context)

    assert result.ok is False
    assert result.error_code == "news_unavailable"
