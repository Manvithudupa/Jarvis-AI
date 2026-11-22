"""In-memory timers with thread-safe listing and cancellation.

Timers are deliberately not persisted. The completion callback runs on a
timer thread, so the UI layer must marshal it back to its own worker.
"""

from __future__ import annotations

import logging
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from app.models import (
    CancelTimerArgs,
    Intent,
    ListTimersArgs,
    SetTimerArgs,
    ToolResult,
)
from tools.registry import ToolContext, tool

logger = logging.getLogger(__name__)

MAX_ACTIVE_TIMERS = 10


class TimerLimitError(Exception):
    pass


@dataclass(frozen=True, slots=True)
class TimerRecord:
    timer_id: str
    label: str
    duration_seconds: int
    created_at: float
    ends_at: float

    def remaining_seconds(self, now: float | None = None) -> float:
        current = time.monotonic() if now is None else now
        return max(0.0, self.ends_at - current)


class TimerManager:
    def __init__(
        self,
        *,
        max_active: int = MAX_ACTIVE_TIMERS,
        on_elapsed: Callable[[TimerRecord], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_active = max(1, int(max_active))
        self._on_elapsed = on_elapsed
        self._clock = clock
        self._timers: dict[str, TimerRecord] = {}
        self._threads: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()
        self._closing = False

    def start(
        self, duration_seconds: int, label: str | None = None
    ) -> TimerRecord:
        duration = int(duration_seconds)
        if duration <= 0:
            raise ValueError("duration_seconds must be positive")

        with self._lock:
            if self._closing:
                raise TimerLimitError("Timers are shutting down.")
            if len(self._timers) >= self._max_active:
                raise TimerLimitError("Too many active timers.")

            timer_id = secrets.token_hex(3)
            while timer_id in self._timers:
                timer_id = secrets.token_hex(3)

            now = self._clock()
            record = TimerRecord(
                timer_id=timer_id,
                label=(label or "timer")[:60],
                duration_seconds=duration,
                created_at=now,
                ends_at=now + duration,
            )
            thread = threading.Timer(
                duration, self._fire, args=(timer_id,)
            )
            thread.daemon = True
            self._timers[timer_id] = record
            self._threads[timer_id] = thread
            thread.start()
            return record

    def list(self) -> tuple[TimerRecord, ...]:
        with self._lock:
            return tuple(
                sorted(
                    self._timers.values(),
                    key=lambda record: record.created_at,
                )
            )

    def cancel(self, timer_id: str | None = None) -> TimerRecord | None:
        with self._lock:
            if not self._timers:
                return None
            if timer_id is None:
                record = max(
                    self._timers.values(),
                    key=lambda item: item.created_at,
                )
            else:
                record = self._timers.get(timer_id)
            if record is None:
                return None

            self._timers.pop(record.timer_id, None)
            thread = self._threads.pop(record.timer_id, None)
            if thread is not None:
                thread.cancel()
            return record

    def shutdown(self) -> None:
        with self._lock:
            self._closing = True
            threads = list(self._threads.values())
            self._threads.clear()
            self._timers.clear()
        for thread in threads:
            thread.cancel()

    def _fire(self, timer_id: str) -> None:
        with self._lock:
            record = self._timers.pop(timer_id, None)
            self._threads.pop(timer_id, None)
            closing = self._closing
        if record is None or closing or self._on_elapsed is None:
            return
        try:
            self._on_elapsed(record)
        except Exception as error:
            logger.error(
                "Timer callback failed error=%s", type(error).__name__
            )


def get_timer_manager(context: ToolContext) -> TimerManager:
    manager = context.services.get("timer_manager")
    if isinstance(manager, TimerManager):
        return manager
    if manager is None:
        manager = TimerManager()
        context.services["timer_manager"] = manager
    return manager


def _human_duration(seconds: int) -> str:
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3_600)
    minutes, secs = divmod(remainder, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours} hour" + ("s" if hours != 1 else ""))
    if minutes:
        parts.append(f"{minutes} minute" + ("s" if minutes != 1 else ""))
    if secs:
        parts.append(f"{secs} second" + ("s" if secs != 1 else ""))
    return " ".join(parts) or "0 seconds"


@tool(
    Intent.SET_TIMER,
    SetTimerArgs,
    description="Set an in-memory timer that announces when it finishes.",
)
def set_timer(args: SetTimerArgs, context: ToolContext) -> ToolResult:
    manager = get_timer_manager(context)
    try:
        record = manager.start(args.duration_seconds, args.label)
    except TimerLimitError:
        return ToolResult.failure(
            "You already have the maximum number of timers running.",
            "timer_limit",
        )

    suffix = (
        f" for {args.label}" if args.label and args.label != "timer" else ""
    )
    return ToolResult.success(
        f"Timer set for {_human_duration(record.duration_seconds)}{suffix}.",
        history_text="Set a timer.",
        timer_id=record.timer_id,
        duration_seconds=record.duration_seconds,
    )


@tool(
    Intent.LIST_TIMERS,
    ListTimersArgs,
    description="List active timers and remaining time.",
)
def list_timers(
    args: ListTimersArgs, context: ToolContext
) -> ToolResult:
    manager = get_timer_manager(context)
    records = manager.list()
    if not records:
        return ToolResult.success("You have no active timers.")

    now = time.monotonic()
    lines = []
    for index, record in enumerate(records, start=1):
        remaining = _human_duration(round(record.remaining_seconds(now)))
        lines.append(
            f"{index}. {record.label}: {remaining} left "
            f"(id {record.timer_id})"
        )
    message = f"{len(records)} active timer" + (
        "s" if len(records) != 1 else ""
    )
    message += ":\n" + "\n".join(lines)
    return ToolResult.success(
        message[:1_000],
        history_text="Listed timers.",
        timers=[
            {
                "timer_id": record.timer_id,
                "label": record.label,
                "remaining_seconds": round(record.remaining_seconds(now)),
            }
            for record in records
        ],
    )


@tool(
    Intent.CANCEL_TIMER,
    CancelTimerArgs,
    description="Cancel a timer by id, or the newest timer.",
)
def cancel_timer(
    args: CancelTimerArgs, context: ToolContext
) -> ToolResult:
    manager = get_timer_manager(context)
    if not manager.list():
        return ToolResult.failure(
            "You have no active timers.", "timer_not_found"
        )

    record = manager.cancel(args.timer_id)
    if record is None:
        return ToolResult.failure(
            "I couldn't find that timer.", "timer_not_found"
        )
    return ToolResult.success(
        f"Cancelled the {record.label} timer.",
        history_text="Cancelled a timer.",
        timer_id=record.timer_id,
    )
