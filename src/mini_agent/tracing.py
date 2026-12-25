"""Tracing protocol, events, and span recorder for agent runs."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Self

from mini_agent.mixins import JsonMixin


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
        object.__setattr__(self, "args", MappingProxyType(dict(self.args)))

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




    