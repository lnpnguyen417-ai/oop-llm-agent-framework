"""Tracing protocol, events, and span recorder for agent runs."""

import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType, TracebackType
from typing import Any, Protocol, Self

from mini_agent.mixins import JsonMixin, ReprMixin


class EventKind(StrEnum):
    """Category of a traced call inside an agent step."""

    LLM = "llm"
    TOOL = "tool"


@dataclass(frozen=True)
class TraceEvent(JsonMixin):
    """Immutable record of one LLM or tool call."""

    step: int
    kind: EventKind
    name: str
    # Mapping không hash được nên bỏ khỏi __hash__, vẫn giữ khi so sánh __eq__.
    args: Mapping[str, Any] = field(hash=False)
    result: str
    started_at: float
    duration: float
    error: str | None = None

    def __post_init__(self) -> None:
        if self.step < 1:
            raise ValueError("step must be at least 1")
        if self.duration < 0:
            raise ValueError("duration must be non-negative")
        object.__setattr__(self, "args", MappingProxyType(deepcopy(dict(self.args))))

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, TraceEvent):
            return NotImplemented
        return self.started_at < other.started_at

    def to_dict(self) -> dict[str, Any]:
        """Return fields as a JSON-serializable dictionary."""
        return {
            "step": self.step,
            "kind": self.kind.value,
            "name": self.name,
            "args": dict(self.args),
            "result": self.result,
            "started_at": self.started_at,
            "duration": self.duration,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Restore a TraceEvent from a dictionary."""
        return cls(
            step=data["step"],
            kind=EventKind(data["kind"]),
            name=data["name"],
            args=data["args"],
            result=data["result"],
            started_at=data["started_at"],
            duration=data["duration"],
            error=data.get("error"),
        )


class Tracer(Protocol):
    """Structural interface for anything that can record trace events."""

    def record(self, event: TraceEvent) -> None:
        """Store or forward one trace event."""


class ListTracer(ReprMixin):
    """Keep recorded trace events in memory."""

    def __init__(self, events: Iterable[TraceEvent] = ()) -> None:
        self._events: list[TraceEvent] = list(events)

    def record(self, event: TraceEvent) -> None:
        """Append one event to the internal list."""
        self._events.append(event)

    @property
    def events(self) -> list[TraceEvent]:
        """Return a copy of all recorded events."""
        return list(self._events)

    def __len__(self) -> int:
        return len(self._events)

    def __iter__(self) -> Iterator[TraceEvent]:
        return iter(self._events)


class ExecutionTrace(ListTracer, JsonMixin):
    """A trace that can be saved, loaded and merged with another one."""

    def __add__(self, other: object) -> "ExecutionTrace":
        """Return a new trace with the events of both, sorted by start time."""
        if not isinstance(other, ExecutionTrace):
            return NotImplemented
        return ExecutionTrace(sorted([*self, *other]))

    def __str__(self) -> str:
        return "\n".join(
            f"[{event.step}] {event.kind} {event.name} ({event.duration:.3f}s): "
            f"{event.result if event.error is None else f'Error: {event.error}'}"
            for event in self
        )

    def to_dict(self) -> dict[str, Any]:
        """Return all events as a JSON-serializable dictionary."""
        return {"events": [event.to_dict() for event in self]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Restore a trace from the output of ``to_dict``."""
        return cls(TraceEvent.from_dict(event) for event in data["events"])


class NullTracer(ReprMixin):
    """Do-nothing tracer used when tracing is disabled."""

    def record(self, event: TraceEvent) -> None:
        """Ignore the event."""


class CallbackTracer(ReprMixin):
    """Forward every recorded event to a user-supplied callback."""

    def __init__(self, callback: Callable[[TraceEvent], None]) -> None:
        self._callback = callback

    def record(self, event: TraceEvent) -> None:
        """Invoke the callback with the recorded event."""
        self._callback(event)


class TraceSpan(ReprMixin):
    """Context manager that times one LLM or tool call and records a TraceEvent."""

    def __init__(
        self,
        tracer: Tracer,
        step: int,
        kind: EventKind,
        name: str,
        args: Mapping[str, Any],
    ) -> None:
        self._tracer = tracer
        self._step = step
        self._kind = kind
        self._name = name
        # Copy now: the tool may change nested values while it runs.
        self._args = deepcopy(dict(args))
        self._result = ""
        self._started_at = 0.0
        self._perf_start = 0.0

    def set_result(self, result: str) -> None:
        """Store the textual result returned by the traced call."""
        self._result = result

    def __enter__(self) -> Self:
        self._started_at = time.time()
        self._perf_start = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        duration = time.perf_counter() - self._perf_start
        error = str(exc) if exc is not None else None
        result = "" if exc is not None else self._result
        event = TraceEvent(
            step=self._step,
            kind=self._kind,
            name=self._name,
            args=self._args,
            result=result,
            started_at=self._started_at,
            duration=duration,
            error=error,
        )
        self._tracer.record(event)
