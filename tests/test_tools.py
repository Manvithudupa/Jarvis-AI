"""Registry and tool tests, with all OS and network effects mocked."""

import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.models import (
    CancelTimerArgs,
    ChatArgs,
    GetSystemStatusArgs,
    GetWeatherArgs,
    Intent,
    ListTimersArgs,
    MuteVolumeArgs,
    OpenApplicationArgs,
    OpenWebsiteArgs,
    PlayYoutubeArgs,
    SearchBrowserArgs,
    SetTimerArgs,
    SetVolumeArgs,
    TakeScreenshotArgs,
    ToolResult,
)
from config import load_settings
from tools import applications, browser as browser_tools, system as system_tools
from tools import timers as timer_tools
from tools.applications import ResolvedApplication, resolve_application
from tools.browser import build_search_url, build_youtube_url
from tools.registry import (
    ToolContext,
    ToolRegistry,
    ToolSpec,
    registry as default_registry,
)
from tools.timers import TimerManager


def _echo_handler(args, context):
    return ToolResult.success(f"echo: {args.message}", length=len(args.message))


@pytest.fixture()
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture()
def tool_context(tmp_path) -> ToolContext:
    return ToolContext(settings=load_settings({}, root=tmp_path))


def _register_chat(registry: ToolRegistry, handler=_echo_handler) -> None:
    registry.register(
        ToolSpec(
            intent=Intent.CHAT,
            args_model=ChatArgs,
            handler=handler,
            description="Test chat handler.",
        )
    )


def test_registers_and_executes_tool(registry: ToolRegistry) -> None:
    _register_chat(registry)

    result = registry.execute(Intent.CHAT, {"message": "Hello"})

    assert result.ok is True
    assert result.message == "echo: Hello"
    assert result.data == {"length": 5}


def test_accepts_already_validated_arguments(registry: ToolRegistry) -> None:
    _register_chat(registry)

    result = registry.execute(Intent.CHAT, ChatArgs(message="Typed"))

    assert result.ok is True


def test_rejects_duplicate_registration(registry: ToolRegistry) -> None:
    _register_chat(registry)

    with pytest.raises(ValueError):
        _register_chat(registry)


def test_unregistered_intent_cannot_execute(registry: ToolRegistry) -> None:
    result = registry.execute(Intent.TAKE_SCREENSHOT, {})

    assert result.ok is False
    assert result.error_code == "unknown_intent"


def test_unknown_intent_string_is_rejected(registry: ToolRegistry) -> None:
    result = registry.execute("run_powershell", {"command": "whoami"})

    assert result.ok is False
    assert result.error_code == "unknown_intent"


def test_registry_revalidates_arguments(registry: ToolRegistry) -> None:
    _register_chat(registry)

    for arguments in ({"message": ""}, {"message": "Hi", "extra": True}):
        result = registry.execute(Intent.CHAT, arguments)
        assert result.ok is False
        assert result.error_code == "invalid_arguments"


def test_handler_exception_is_sanitized(registry: ToolRegistry) -> None:
    def exploding_handler(args, context):
        raise RuntimeError("SECRET: C:/private/inbox content")

    _register_chat(registry, exploding_handler)

    result = registry.execute(Intent.CHAT, {"message": "Hi"})

    assert result.ok is False
    assert result.error_code == "tool_error"
    assert result.message == "That action failed."
    assert "SECRET" not in result.message


def test_handler_must_return_tool_result(registry: ToolRegistry) -> None:
    def wrong_type_handler(args, context):
        return {"ok": True}

    _register_chat(registry, wrong_type_handler)

    result = registry.execute(Intent.CHAT, {"message": "Hi"})

    assert result.ok is False
    assert result.error_code == "tool_error"


def test_tool_metadata_is_exposed(registry: ToolRegistry) -> None:
    registry.register(
        ToolSpec(
            intent=Intent.CREATE_GMAIL_DRAFT,
            args_model=ChatArgs,
            handler=_echo_handler,
            requires_confirmation=True,
            timeout_seconds=15.0,
            description="Draft an email.",
        )
    )

    spec = registry.get(Intent.CREATE_GMAIL_DRAFT)

    assert spec is not None
    assert spec.requires_confirmation is True
    assert spec.timeout_seconds == 15.0
    assert registry.specs == (spec,)


def test_default_registry_contains_all_tool_intents() -> None:
    expected = set(Intent) - {Intent.CHAT, Intent.STOP_SPEAKING}
    actual = {spec.intent for spec in default_registry.specs}

    assert actual == expected
    draft = default_registry.get(Intent.CREATE_GMAIL_DRAFT)
    assert draft is not None
    assert draft.requires_confirmation is True
    drafts = default_registry.get(Intent.LIST_GMAIL_DRAFTS)
    assert drafts is not None
    assert drafts.requires_confirmation is False
    send = default_registry.get(Intent.SEND_GMAIL_DRAFT)
    assert send is not None
    assert send.requires_confirmation is True
    delete = default_registry.get(Intent.DELETE_GMAIL_DRAFT)
    assert delete is not None
    assert delete.requires_confirmation is True


# --- Browser -----------------------------------------------------------


def test_search_urls_are_encoded() -> None:
    assert (
        build_search_url("laptop reviews & deals")
        == "https://www.google.com/search?q=laptop+reviews+%26+deals"
    )
    assert (
        build_youtube_url("relaxing music")
        == "https://www.youtube.com/results?search_query=relaxing+music"
    )


def test_open_website_uses_default_browser(
    monkeypatch, tool_context
) -> None:
    opened = []
    monkeypatch.setattr(
        browser_tools.webbrowser,
        "open",
        lambda url, **kwargs: opened.append((url, kwargs)) or True,
    )

    result = browser_tools.open_website(
        OpenWebsiteArgs(url="https://example.com/"), tool_context
    )

    assert result.ok is True
    assert opened[0][0] == "https://example.com/"
    assert opened[0][1]["new"] == 2


def test_search_uses_requested_browser(monkeypatch, tool_context) -> None:
    opened = []
    monkeypatch.setattr(
        browser_tools,
        "_open_with_application",
        lambda name, url: opened.append((name, url)),
    )

    result = browser_tools.search_browser(
        SearchBrowserArgs(query="laptop reviews", browser="Chrome"),
        tool_context,
    )

    assert result.ok is True
    assert opened[0][0] == "chrome"
    assert "laptop+reviews" in opened[0][1]


def test_requested_browser_launch_is_shell_free(monkeypatch) -> None:
    calls = {}

    class FakePopen:
        def __init__(self, args, **kwargs):
            calls["args"] = args
            calls["kwargs"] = kwargs

    monkeypatch.setattr(
        "tools.applications.resolve_application",
        lambda name: ResolvedApplication(
            "Google Chrome", Path(r"C:\Chrome\chrome.exe")
        ),
    )
    monkeypatch.setattr(browser_tools.subprocess, "Popen", FakePopen)

    browser_tools._open_with_application(
        "chrome", "https://example.com/search?q=test"
    )

    assert calls["args"] == [
        r"C:\Chrome\chrome.exe",
        "https://example.com/search?q=test",
    ]
    assert calls["kwargs"]["shell"] is False


def test_missing_requested_browser_fails(monkeypatch, tool_context) -> None:
    def missing(name, url):
        raise browser_tools.BrowserError("not installed")

    monkeypatch.setattr(browser_tools, "_open_with_application", missing)

    result = browser_tools.search_browser(
        SearchBrowserArgs(query="news", browser="Brave"), tool_context
    )

    assert result.ok is False
    assert result.error_code == "browser_error"


def test_play_youtube_opens_search_results(
    monkeypatch, tool_context
) -> None:
    opened = []
    monkeypatch.setattr(
        browser_tools.webbrowser,
        "open",
        lambda url, **kwargs: opened.append(url) or True,
    )

    result = browser_tools.play_youtube(
        PlayYoutubeArgs(query="relaxing music"), tool_context
    )

    assert result.ok is True
    assert opened[0].startswith(
        "https://www.youtube.com/results?search_query="
    )


# --- Applications ------------------------------------------------------


def test_application_alias_resolution(monkeypatch) -> None:
    monkeypatch.setattr(
        applications.shutil,
        "which",
        lambda name: (
            r"C:\fake\chrome.exe"
            if name.casefold() == "chrome.exe"
            else None
        ),
    )
    monkeypatch.setattr(
        applications, "_find_start_menu_shortcut", lambda names: None
    )

    resolved = resolve_application("Google Chrome")

    assert resolved is not None
    assert resolved.display_name == "Google Chrome"
    assert str(resolved.path).endswith("chrome.exe")


def test_unknown_application_is_not_resolved() -> None:
    assert resolve_application("not an installed application") is None


def test_missing_application_returns_clear_failure(tool_context) -> None:
    result = applications.open_application(
        OpenApplicationArgs(application="not installed here"),
        tool_context,
    )

    assert result.ok is False
    assert result.error_code == "application_not_found"
    assert "alias" in result.message


def test_application_launch_uses_a_list_and_no_shell(
    monkeypatch, tool_context
) -> None:
    calls = {}

    class FakePopen:
        def __init__(self, args, **kwargs):
            calls["args"] = args
            calls["kwargs"] = kwargs

    monkeypatch.setattr(applications.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(
        applications,
        "resolve_application",
        lambda name: ResolvedApplication(
            "Notepad", Path(r"C:\Windows\notepad.exe")
        ),
    )

    result = applications.open_application(
        OpenApplicationArgs(application="Notepad"), tool_context
    )

    assert result.ok is True
    assert calls["args"] == [r"C:\Windows\notepad.exe"]
    assert calls["kwargs"]["shell"] is False


# --- System ------------------------------------------------------------


def test_system_status_reports_metrics(monkeypatch, tool_context) -> None:
    monkeypatch.setattr(
        system_tools.psutil,
        "sensors_battery",
        lambda: SimpleNamespace(percent=80.4, power_plugged=True),
    )
    monkeypatch.setattr(
        system_tools.psutil,
        "cpu_percent",
        lambda interval=None: 12.0,
    )
    monkeypatch.setattr(
        system_tools.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(percent=40.0),
    )
    monkeypatch.setattr(
        system_tools.psutil,
        "disk_usage",
        lambda path: SimpleNamespace(percent=30.0),
    )

    result = system_tools.get_system_status(
        GetSystemStatusArgs(), tool_context
    )

    assert result.ok is True
    assert "Battery 80%" in result.message
    assert "CPU 12.0%" in result.message
    assert "RAM 40.0% used" in result.message
    assert result.data["battery_percent"] == 80


def test_screenshot_saves_inside_the_private_folder(
    monkeypatch, tool_context
) -> None:
    captured = []

    def fake_capture(path):
        captured.append(Path(path))
        Path(path).write_bytes(b"png")

    monkeypatch.setattr(system_tools, "_capture_screen", fake_capture)

    result = system_tools.take_screenshot(
        TakeScreenshotArgs(), tool_context
    )

    assert result.ok is True
    path = Path(result.data["path"])
    assert captured == [path]
    assert path.parent == tool_context.settings.screenshots_dir
    assert path.is_file()


def test_volume_and_mute_tools(monkeypatch, tool_context) -> None:
    levels = []
    mutes = []
    monkeypatch.setattr(
        system_tools, "_set_windows_volume", levels.append
    )
    monkeypatch.setattr(system_tools, "_set_windows_mute", mutes.append)

    volume = system_tools.set_volume(
        SetVolumeArgs(level=35), tool_context
    )
    muted = system_tools.mute_volume(
        MuteVolumeArgs(muted=True), tool_context
    )

    assert volume.ok is True
    assert muted.ok is True
    assert levels == [35]
    assert mutes == [True]


def test_weather_uses_keyless_lookup(monkeypatch, tool_context) -> None:
    def fake_fetch(url, timeout):
        if "geocoding" in url:
            return {
                "results": [
                    {
                        "name": "London",
                        "country": "United Kingdom",
                        "latitude": 51.5,
                        "longitude": -0.1,
                    }
                ]
            }
        return {
            "current": {
                "temperature_2m": 18.4,
                "relative_humidity_2m": 70,
                "apparent_temperature": 17.9,
                "weather_code": 3,
                "wind_speed_10m": 12,
            }
        }

    monkeypatch.setattr(system_tools, "_fetch_json", fake_fetch)

    result = system_tools.get_weather(
        GetWeatherArgs(location="London"), tool_context
    )

    assert result.ok is True
    assert "London" in result.message
    assert "18" in result.message
    assert result.data["temperature_c"] == 18


def test_weather_without_location_returns_setup_hint(
    tool_context,
) -> None:
    result = system_tools.get_weather(GetWeatherArgs(), tool_context)

    assert result.ok is False
    assert result.error_code == "weather_not_configured"


# --- Timers ------------------------------------------------------------


def test_timer_tools_create_list_and_cancel(tool_context) -> None:
    manager = TimerManager()
    tool_context.services["timer_manager"] = manager
    try:
        created = timer_tools.set_timer(
            SetTimerArgs(duration_seconds=600), tool_context
        )
        assert created.ok is True
        assert len(manager.list()) == 1

        listed = timer_tools.list_timers(ListTimersArgs(), tool_context)
        assert listed.ok is True
        assert "1 active timer" in listed.message

        cancelled = timer_tools.cancel_timer(
            CancelTimerArgs(), tool_context
        )
        assert cancelled.ok is True
        assert manager.list() == ()
    finally:
        manager.shutdown()


def test_timer_notifies_when_it_finishes() -> None:
    fired = threading.Event()
    received = []

    def on_elapsed(record):
        received.append(record)
        fired.set()

    manager = TimerManager(on_elapsed=on_elapsed)
    try:
        record = manager.start(1, "tea")
        assert fired.wait(3.0)
        assert received
        assert received[0].timer_id == record.timer_id
    finally:
        manager.shutdown()
