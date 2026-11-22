"""Launch installed Windows applications by a small, fixed alias allowlist.

The AI supplies only an alias. It can never supply an executable path, an
argument, or a shell fragment. Resolution is limited to PATH, a handful of
standard install locations, and Start Menu shortcuts found locally.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.models import Intent, OpenApplicationArgs, ToolResult
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ApplicationSpec:
    display_name: str
    aliases: tuple[str, ...]
    executables: tuple[str, ...]
    relative_paths: tuple[tuple[str, str], ...] = ()
    start_menu_names: tuple[str, ...] = ()
    arguments: tuple[str, ...] = ()


_SPECS: tuple[ApplicationSpec, ...] = (
    ApplicationSpec(
        display_name="Google Chrome",
        aliases=("chrome", "google chrome"),
        executables=("chrome.exe",),
        relative_paths=(
            ("PROGRAMFILES", "Google/Chrome/Application/chrome.exe"),
            ("PROGRAMFILES(X86)", "Google/Chrome/Application/chrome.exe"),
            ("LOCALAPPDATA", "Google/Chrome/Application/chrome.exe"),
        ),
        start_menu_names=("Google Chrome", "Chrome"),
    ),
    ApplicationSpec(
        display_name="Microsoft Edge",
        aliases=("edge", "microsoft edge"),
        executables=("msedge.exe",),
        relative_paths=(
            ("PROGRAMFILES", "Microsoft/Edge/Application/msedge.exe"),
            ("PROGRAMFILES(X86)", "Microsoft/Edge/Application/msedge.exe"),
        ),
        start_menu_names=("Microsoft Edge", "Edge"),
    ),
    ApplicationSpec(
        display_name="Mozilla Firefox",
        aliases=("firefox", "mozilla firefox"),
        executables=("firefox.exe",),
        relative_paths=(
            ("PROGRAMFILES", "Mozilla Firefox/firefox.exe"),
            ("PROGRAMFILES(X86)", "Mozilla Firefox/firefox.exe"),
        ),
        start_menu_names=("Firefox", "Mozilla Firefox"),
    ),
    ApplicationSpec(
        display_name="Brave",
        aliases=("brave", "brave browser"),
        executables=("brave.exe",),
        relative_paths=(
            ("PROGRAMFILES", "BraveSoftware/Brave-Browser/Application/brave.exe"),
            ("LOCALAPPDATA", "BraveSoftware/Brave-Browser/Application/brave.exe"),
        ),
        start_menu_names=("Brave",),
    ),
    ApplicationSpec(
        display_name="Visual Studio Code",
        aliases=("vs code", "visual studio code", "vscode", "code"),
        executables=("Code.exe",),
        relative_paths=(
            ("LOCALAPPDATA", "Programs/Microsoft VS Code/Code.exe"),
            ("PROGRAMFILES", "Microsoft VS Code/Code.exe"),
        ),
        start_menu_names=("Visual Studio Code", "VS Code"),
    ),
    ApplicationSpec(
        display_name="Notepad",
        aliases=("notepad", "text editor"),
        executables=("notepad.exe",),
        start_menu_names=("Notepad",),
    ),
    ApplicationSpec(
        display_name="Calculator",
        aliases=("calculator", "calc"),
        executables=("calc.exe",),
        start_menu_names=("Calculator",),
    ),
    ApplicationSpec(
        display_name="File Explorer",
        aliases=("file explorer", "explorer", "files"),
        executables=("explorer.exe",),
        start_menu_names=("File Explorer",),
    ),
    ApplicationSpec(
        display_name="Command Prompt",
        aliases=("command prompt", "cmd", "command line"),
        executables=("cmd.exe",),
        start_menu_names=("Command Prompt",),
    ),
    ApplicationSpec(
        display_name="PowerShell",
        aliases=("powershell", "power shell", "pwsh"),
        executables=("powershell.exe", "pwsh.exe"),
        start_menu_names=("PowerShell",),
    ),
    ApplicationSpec(
        display_name="Discord",
        aliases=("discord",),
        executables=("Discord.exe",),
        relative_paths=(
            ("LOCALAPPDATA", "Discord/Update.exe"),
        ),
        start_menu_names=("Discord",),
        arguments=("--processStart", "Discord.exe"),
    ),
    ApplicationSpec(
        display_name="Spotify",
        aliases=("spotify",),
        executables=("spotify.exe",),
        relative_paths=(("APPDATA", "Spotify/Spotify.exe"),),
        start_menu_names=("Spotify",),
    ),
)


@dataclass(frozen=True, slots=True)
class ResolvedApplication:
    display_name: str
    path: Path
    arguments: tuple[str, ...] = ()

    @property
    def is_shortcut(self) -> bool:
        return self.path.suffix.casefold() == ".lnk"


_ALIAS_INDEX: dict[str, ApplicationSpec] = {}
for _spec in _SPECS:
    for _alias in (_spec.display_name, *_spec.aliases):
        _key = " ".join(_alias.casefold().split())
        if _key in _ALIAS_INDEX and _ALIAS_INDEX[_key] is not _spec:
            raise RuntimeError(f"Duplicate application alias: {_alias!r}")
        _ALIAS_INDEX[_key] = _spec


def _start_menu_dirs() -> tuple[Path, ...]:
    dirs: list[Path] = []
    for env_name in ("APPDATA", "PROGRAMDATA"):
        base = os.environ.get(env_name)
        if base:
            candidate = (
                Path(base) / "Microsoft/Windows/Start Menu/Programs"
            )
            if candidate.is_dir():
                dirs.append(candidate)
    return tuple(dirs)


@lru_cache(maxsize=1)
def _start_menu_index() -> dict[str, Path]:
    index: dict[str, Path] = {}
    for base in _start_menu_dirs():
        try:
            for shortcut in base.rglob("*.lnk"):
                key = " ".join(shortcut.stem.casefold().split())
                index.setdefault(key, shortcut)
        except OSError:
            continue
    return index


def _find_start_menu_shortcut(names: tuple[str, ...]) -> Path | None:
    index = _start_menu_index()
    for name in names:
        key = " ".join(name.casefold().split())
        found = index.get(key)
        if found is not None:
            return found
    return None


def resolve_application(name: str) -> ResolvedApplication | None:
    """Resolve a known alias without ever launching anything."""
    key = " ".join(name.casefold().split())
    spec = _ALIAS_INDEX.get(key)
    if spec is None:
        return None

    for executable in spec.executables:
        found = shutil.which(executable)
        if found:
            return ResolvedApplication(
                spec.display_name, Path(found), spec.arguments
            )

    for env_name, relative in spec.relative_paths:
        base = os.environ.get(env_name)
        if not base:
            continue
        candidate = Path(base).joinpath(*relative.split("/"))
        if "*" in relative:
            # Only a fixed, app-owned pattern is allowed; never user input.
            pattern = relative.replace("/", os.sep)
            try:
                matches = sorted(Path(base).glob(pattern))
            except OSError:
                matches = []
            executable = next(
                (match for match in matches if match.is_file()), None
            )
            if executable is not None:
                return ResolvedApplication(
                    spec.display_name, executable, spec.arguments
                )
            continue
        if candidate.is_file():
            return ResolvedApplication(
                spec.display_name, candidate, spec.arguments
            )

    shortcut = _find_start_menu_shortcut(
        spec.start_menu_names or (spec.display_name,)
    )
    if shortcut is not None:
        return ResolvedApplication(
            spec.display_name, shortcut, spec.arguments
        )
    return None


def launch_application(resolved: ResolvedApplication) -> None:
    """Launch an already-resolved app; never accept paths from the AI."""
    if resolved.is_shortcut:
        os.startfile(str(resolved.path))  # type: ignore[attr-defined]
        return

    subprocess.Popen(
        [str(resolved.path), *resolved.arguments],
        shell=False,
        close_fds=True,
    )


@tool(
    Intent.OPEN_APPLICATION,
    OpenApplicationArgs,
    description="Launch an installed application by alias.",
)
def open_application(
    args: OpenApplicationArgs, context: ToolContext
) -> ToolResult:
    resolved = resolve_application(args.application)
    if resolved is None:
        return ToolResult.failure(
            f"I couldn't find {args.application!r} on this laptop. "
            "Add an alias in tools/applications.py if it is installed.",
            "application_not_found",
        )

    try:
        launch_application(resolved)
    except Exception as error:
        logger.error(
            "Application launch failed error=%s", type(error).__name__
        )
        return ToolResult.failure(
            f"I found {resolved.display_name} but couldn't start it.",
            "application_launch_failed",
        )

    return ToolResult.success(
        f"Opening {resolved.display_name}.",
        application=resolved.display_name,
    )
