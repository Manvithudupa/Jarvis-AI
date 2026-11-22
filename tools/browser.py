"""Browser tools built on Python's standard ``webbrowser`` module only."""

from __future__ import annotations

import logging
import os
import subprocess
import webbrowser
from urllib.parse import quote_plus, urlparse

from app.models import (
    Intent,
    OpenWebsiteArgs,
    PlayYoutubeArgs,
    SearchBrowserArgs,
    ToolResult,
)
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)

_GMAIL_URL = "https://mail.google.com/"
_GITHUB_URL = "https://github.com/"
_BROWSER_NAMES = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "edge": "edge",
    "microsoft edge": "edge",
    "firefox": "firefox",
    "brave": "brave",
}


class BrowserError(Exception):
    """A browser could not be opened safely."""


def build_search_url(query: str) -> str:
    return f"https://www.google.com/search?q={quote_plus(query)}"


def build_youtube_url(query: str) -> str:
    return f"https://www.youtube.com/results?search_query={quote_plus(query)}"


def _open_with_application(name: str, url: str) -> None:
    # The alias allowlist and the already-validated URL are the only inputs;
    # no shell is involved and the AI cannot supply either one.
    from tools.applications import resolve_application

    resolved = resolve_application(name)
    if resolved is None:
        raise BrowserError(f"I couldn't find {name} on this laptop.")
    try:
        if resolved.is_shortcut:
            os.startfile(  # type: ignore[attr-defined]
                str(resolved.path), arguments=url
            )
        else:
            subprocess.Popen(
                [str(resolved.path), url],
                shell=False,
                close_fds=True,
            )
    except Exception:
        raise BrowserError(f"I couldn't open {name}.") from None


def _open_url(url: str, browser: str | None = None) -> None:
    parsed = urlparse(url)
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname:
        raise BrowserError("Only http and https web links can be opened.")

    if browser:
        name = _BROWSER_NAMES.get(browser.strip().casefold())
        if name is None:
            raise BrowserError(f"I don't know a browser called {browser!r}.")
        _open_with_application(name, url)
        return
    else:
        try:
            opened = webbrowser.open(url, new=2, autoraise=True)
        except webbrowser.Error:
            raise BrowserError("I couldn't open the default browser.") from None

    if opened is False:
        raise BrowserError("The browser did not accept the link.")


@tool(Intent.OPEN_WEBSITE, OpenWebsiteArgs, description="Open a web page.")
def open_website(args: OpenWebsiteArgs, context: ToolContext) -> ToolResult:
    try:
        _open_url(args.url)
    except BrowserError as error:
        return ToolResult.failure(str(error), "browser_error")
    display = args.url if len(args.url) <= 120 else args.url[:117] + "..."
    return ToolResult.success(f"Opened {display}.", url=args.url)


@tool(
    Intent.SEARCH_BROWSER,
    SearchBrowserArgs,
    description="Search the web in the default or requested browser.",
)
def search_browser(
    args: SearchBrowserArgs, context: ToolContext
) -> ToolResult:
    url = build_search_url(args.query)
    try:
        _open_url(url, args.browser)
    except BrowserError as error:
        return ToolResult.failure(str(error), "browser_error")
    return ToolResult.success(
        f"Searching the web for {args.query}.",
        url=url,
        browser=args.browser,
    )


@tool(
    Intent.PLAY_YOUTUBE,
    PlayYoutubeArgs,
    description="Open YouTube search results for a query.",
)
def play_youtube(args: PlayYoutubeArgs, context: ToolContext) -> ToolResult:
    url = build_youtube_url(args.query)
    try:
        _open_url(url)
    except BrowserError as error:
        return ToolResult.failure(str(error), "browser_error")
    return ToolResult.success(
        f"Searching YouTube for {args.query}.",
        url=url,
    )


# Small helper endpoints used by deterministic routing and future intents.
def open_gmail() -> None:
    _open_url(_GMAIL_URL)


def open_github() -> None:
    _open_url(_GITHUB_URL)
