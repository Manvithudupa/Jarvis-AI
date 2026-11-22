"""System information, screenshots, volume, and keyless weather."""

from __future__ import annotations

import json
import logging
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import psutil

from app.models import (
    GetSystemStatusArgs,
    GetWeatherArgs,
    Intent,
    MuteVolumeArgs,
    SetVolumeArgs,
    TakeScreenshotArgs,
    ToolResult,
)
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)

WEATHER_TIMEOUT_SECONDS = 6.0
_GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

_WEATHER_CODES = {
    0: "clear skies",
    1: "mainly clear skies",
    2: "partly cloudy skies",
    3: "overcast skies",
    45: "fog",
    48: "icy fog",
    51: "light drizzle",
    53: "drizzle",
    55: "heavy drizzle",
    56: "freezing drizzle",
    57: "heavy freezing drizzle",
    61: "light rain",
    63: "rain",
    65: "heavy rain",
    66: "freezing rain",
    67: "heavy freezing rain",
    71: "light snow",
    73: "snow",
    75: "heavy snow",
    77: "snow grains",
    80: "light rain showers",
    81: "rain showers",
    82: "heavy rain showers",
    85: "snow showers",
    86: "heavy snow showers",
    95: "thunderstorms",
    96: "thunderstorms with hail",
    99: "severe thunderstorms with hail",
}


def collect_system_metrics() -> dict[str, Any]:
    """Shared by the tool and the HUD's periodic metric refresh."""
    battery_percent: int | float | None = None
    power_plugged: bool | None = None

    try:
        battery = psutil.sensors_battery()
    except Exception:
        battery = None
    if battery is not None:
        battery_percent = round(battery.percent)
        power_plugged = bool(battery.power_plugged)

    cpu_percent = round(psutil.cpu_percent(interval=None), 1)
    memory_percent = round(psutil.virtual_memory().percent, 1)

    try:
        system_drive = os.environ.get("SystemDrive", "C:") + "\\"
        disk_free = round(
            100 - psutil.disk_usage(system_drive).percent, 1
        )
    except OSError:
        disk_free = None

    return {
        "battery_percent": battery_percent,
        "power_plugged": power_plugged,
        "cpu_percent": cpu_percent,
        "memory_percent": memory_percent,
        "disk_percent_free": disk_free,
    }


@tool(
    Intent.GET_SYSTEM_STATUS,
    GetSystemStatusArgs,
    description="Report battery, CPU, RAM, and disk usage.",
)
def get_system_status(
    args: GetSystemStatusArgs, context: ToolContext
) -> ToolResult:
    data = collect_system_metrics()
    parts: list[str] = []

    if data["battery_percent"] is not None:
        state = (
            "plugged in" if data["power_plugged"] else "on battery"
        )
        parts.append(
            f"Battery {data['battery_percent']}% ({state})"
        )
    else:
        parts.append("No battery detected")

    parts.append(f"CPU {data['cpu_percent']}%")
    parts.append(f"RAM {data['memory_percent']}% used")
    if data["disk_percent_free"] is not None:
        parts.append(
            f"System disk {data['disk_percent_free']}% free"
        )

    message = "; ".join(parts) + "."
    return ToolResult.success(
        message,
        history_text="Checked battery and system status.",
        **data,
    )


def _capture_screen(path: Path) -> None:
    from PIL import ImageGrab

    image = ImageGrab.grab(all_screens=True)
    image.save(path, format="PNG")


@tool(
    Intent.TAKE_SCREENSHOT,
    TakeScreenshotArgs,
    description="Capture the screen to a local PNG.",
)
def take_screenshot(
    args: TakeScreenshotArgs, context: ToolContext
) -> ToolResult:
    directory = context.settings.screenshots_dir
    filename = (
        f"jarvis_{datetime.now():%Y%m%d_%H%M%S}_"
        f"{secrets.token_hex(2)}.png"
    )
    path = directory / filename

    try:
        directory.mkdir(parents=True, exist_ok=True)
        _capture_screen(path)
    except Exception as error:
        logger.error("Screenshot failed error=%s", type(error).__name__)
        return ToolResult.failure(
            "I couldn't take a screenshot.", "screenshot_failed"
        )

    return ToolResult.success(
        f"Screenshot saved as {filename}.",
        history_text="Took a screenshot.",
        path=str(path),
    )


def _set_windows_volume(level: int) -> None:
    from pycaw.pycaw import AudioUtilities

    volume = AudioUtilities.GetSpeakers().EndpointVolume
    volume.SetMasterVolumeLevelScalar(level / 100.0, None)


def _set_windows_mute(muted: bool) -> None:
    from pycaw.pycaw import AudioUtilities

    volume = AudioUtilities.GetSpeakers().EndpointVolume
    volume.SetMute(bool(muted), None)


@tool(
    Intent.SET_VOLUME,
    SetVolumeArgs,
    description="Set the Windows master volume (0-100).",
)
def set_volume(args: SetVolumeArgs, context: ToolContext) -> ToolResult:
    try:
        _set_windows_volume(args.level)
    except Exception as error:
        logger.error(
            "Volume change failed error=%s", type(error).__name__
        )
        return ToolResult.failure(
            "I couldn't change the volume.", "volume_error"
        )
    return ToolResult.success(
        f"Volume set to {args.level} percent.",
        history_text="Changed the volume.",
        level=args.level,
    )


@tool(
    Intent.MUTE_VOLUME,
    MuteVolumeArgs,
    description="Mute or unmute Windows audio.",
)
def mute_volume(args: MuteVolumeArgs, context: ToolContext) -> ToolResult:
    try:
        _set_windows_mute(args.muted)
    except Exception as error:
        logger.error("Mute failed error=%s", type(error).__name__)
        return ToolResult.failure(
            "I couldn't change mute.", "volume_error"
        )
    state = "muted" if args.muted else "unmuted"
    return ToolResult.success(
        f"Audio {state}.",
        history_text="Changed mute.",
        muted=args.muted,
    )


class WeatherError(Exception):
    def __init__(
        self, message: str, *, code: str = "weather_unavailable"
    ) -> None:
        super().__init__(message)
        self.code = code


def _fetch_json(url: str, timeout: float) -> Any:
    request = Request(url, headers={"User-Agent": "JARVIS/0.1"})
    with urlopen(request, timeout=timeout) as response:
        payload = response.read(500_000)
    return json.loads(payload)


def _describe_weather(code: Any) -> str:
    try:
        numeric = int(code)
    except (TypeError, ValueError):
        return "unsettled weather"
    return _WEATHER_CODES.get(numeric, "unsettled weather")


def _round_number(value: Any) -> int | None:
    try:
        return round(float(value))
    except (TypeError, ValueError):
        return None


def _lookup_weather(
    location: str, timeout: float = WEATHER_TIMEOUT_SECONDS
) -> tuple[str, dict[str, Any]]:
    geocode_url = _GEOCODE_URL + "?" + urlencode(
        {
            "name": location,
            "count": 1,
            "language": "en",
            "format": "json",
        }
    )
    try:
        geocode = _fetch_json(geocode_url, timeout)
        results = geocode.get("results") or []
    except Exception:
        raise WeatherError(
            "I couldn't reach the weather service."
        ) from None
    if not results:
        raise WeatherError(
            f"I couldn't find a place called {location}.",
            code="weather_not_found",
        )

    place = results[0]
    latitude = place.get("latitude")
    longitude = place.get("longitude")
    if latitude is None or longitude is None:
        raise WeatherError("I couldn't locate that place.")

    forecast_url = _FORECAST_URL + "?" + urlencode(
        {
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,"
                "apparent_temperature,weather_code,wind_speed_10m"
            ),
            "timezone": "auto",
        }
    )
    try:
        forecast = _fetch_json(forecast_url, timeout)
        current = forecast.get("current") or {}
    except Exception:
        raise WeatherError(
            "I couldn't reach the weather service."
        ) from None

    temperature = _round_number(current.get("temperature_2m"))
    if temperature is None:
        raise WeatherError("The weather service returned no temperature.")

    description = _describe_weather(current.get("weather_code"))
    label = ", ".join(
        str(part)
        for part in (place.get("name"), place.get("country"))
        if part
    )
    message = (
        f"It's {temperature}°C in {label} with {description}."
    )
    feels_like = _round_number(current.get("apparent_temperature"))
    if feels_like is not None and feels_like != temperature:
        message += f" It feels like {feels_like}°C."

    humidity = _round_number(current.get("relative_humidity_2m"))
    wind = _round_number(current.get("wind_speed_10m"))
    if humidity is not None:
        message += f" Humidity is {humidity}%."
    if wind is not None:
        message += f" Wind is {wind} kilometres per hour."

    return message, {
        "location": label,
        "temperature_c": temperature,
        "feels_like_c": feels_like,
        "humidity_percent": humidity,
        "wind_kmh": wind,
        "description": description,
    }


@tool(
    Intent.GET_WEATHER,
    GetWeatherArgs,
    description="Get current weather from the keyless Open-Meteo API.",
)
def get_weather(args: GetWeatherArgs, context: ToolContext) -> ToolResult:
    location = args.location or context.settings.weather_location
    if not location:
        return ToolResult.failure(
            "Tell me a city, or set WEATHER_LOCATION in .env.",
            "weather_not_configured",
        )

    try:
        message, data = _lookup_weather(location)
    except WeatherError as error:
        return ToolResult.failure(str(error), error.code)
    return ToolResult.success(
        message,
        history_text="Checked the weather.",
        **data,
    )
