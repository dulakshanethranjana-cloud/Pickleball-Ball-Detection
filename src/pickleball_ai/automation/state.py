"""Startup state machine for the automatic single-line referee."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional


class AppState(str, Enum):
    WAITING_FOR_CAMERAS = "WAITING_FOR_CAMERAS"
    CAMERA_DISCOVERY = "CAMERA_DISCOVERY"
    CAMERA_INITIALIZATION = "CAMERA_INITIALIZATION"
    CAMERA_VALIDATION = "CAMERA_VALIDATION"
    SYNCHRONIZATION = "SYNCHRONIZATION"
    AUTOMATIC_CALIBRATION = "AUTOMATIC_CALIBRATION"
    LINE_DETECTION = "LINE_DETECTION"
    GEOMETRY_VALIDATION = "GEOMETRY_VALIDATION"
    SINGLE_CAMERA_DIAGNOSTIC = "SINGLE_CAMERA_DIAGNOSTIC"
    READY = "READY"
    RUNNING = "RUNNING"
    RECOVERING = "RECOVERING"
    ERROR = "ERROR"


_ALLOWED: dict[AppState, frozenset[AppState]] = {
    AppState.WAITING_FOR_CAMERAS: frozenset(
        {AppState.CAMERA_DISCOVERY, AppState.ERROR}
    ),
    AppState.CAMERA_DISCOVERY: frozenset(
        {AppState.CAMERA_INITIALIZATION, AppState.WAITING_FOR_CAMERAS, AppState.ERROR}
    ),
    AppState.CAMERA_INITIALIZATION: frozenset(
        {AppState.CAMERA_VALIDATION, AppState.RECOVERING, AppState.ERROR}
    ),
    AppState.CAMERA_VALIDATION: frozenset(
        {
            AppState.SYNCHRONIZATION,
            AppState.SINGLE_CAMERA_DIAGNOSTIC,
            AppState.RECOVERING,
            AppState.ERROR,
        }
    ),
    AppState.SINGLE_CAMERA_DIAGNOSTIC: frozenset(
        {
            AppState.RUNNING,
            AppState.RECOVERING,
            AppState.WAITING_FOR_CAMERAS,
            AppState.ERROR,
        }
    ),
    AppState.SYNCHRONIZATION: frozenset(
        {AppState.AUTOMATIC_CALIBRATION, AppState.RECOVERING, AppState.ERROR}
    ),
    AppState.AUTOMATIC_CALIBRATION: frozenset(
        {AppState.LINE_DETECTION, AppState.RECOVERING, AppState.ERROR}
    ),
    AppState.LINE_DETECTION: frozenset(
        {AppState.GEOMETRY_VALIDATION, AppState.ERROR}
    ),
    AppState.GEOMETRY_VALIDATION: frozenset({AppState.READY, AppState.ERROR}),
    AppState.READY: frozenset({AppState.RUNNING, AppState.ERROR}),
    AppState.RUNNING: frozenset({AppState.ERROR}),
    AppState.RECOVERING: frozenset(
        {
            AppState.CAMERA_INITIALIZATION,
            AppState.CAMERA_VALIDATION,
            AppState.SYNCHRONIZATION,
            AppState.SINGLE_CAMERA_DIAGNOSTIC,
            AppState.WAITING_FOR_CAMERAS,
            AppState.ERROR,
        }
    ),
    AppState.ERROR: frozenset(),
}


@dataclass(frozen=True)
class Transition:
    at: float
    state: AppState
    detail: str = ""

    def to_dict(self) -> dict:
        return {"at": round(self.at, 3), "state": self.state.value, "detail": self.detail}


class StateMachine:
    """Ordered startup states with explicit legal transitions.

    Illegal transitions raise instead of silently continuing, so a ruling can
    never be produced before calibration, line detection and sync validation
    have all passed.
    """

    def __init__(
        self,
        initial: AppState = AppState.WAITING_FOR_CAMERAS,
        log: Optional[Callable[[str], None]] = print,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._clock = clock
        self._log = log
        self._state = initial
        self.history: list[Transition] = [Transition(clock(), initial, "start")]
        if log is not None:
            log(f"[state] {initial.value}")

    @property
    def current(self) -> AppState:
        return self._state

    def transition(self, state: AppState, detail: str = "") -> Transition:
        allowed = _ALLOWED[self._state]
        if state not in allowed:
            raise ValueError(
                f"illegal state transition {self._state.value} -> {state.value}"
            )
        self._state = state
        entry = Transition(self._clock(), state, detail)
        self.history.append(entry)
        if self._log is not None:
            suffix = f" ({detail})" if detail else ""
            self._log(f"[state] {state.value}{suffix}")
        return entry

    def fail(self, detail: str) -> Transition:
        if self._state is AppState.ERROR:
            return self.history[-1]
        return self.transition(AppState.ERROR, detail)

    def as_dict(self) -> dict:
        return {
            "current": self._state.value,
            "history": [entry.to_dict() for entry in self.history],
        }
