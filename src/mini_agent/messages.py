"""Message types shared by all layers."""

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Self

from mini_agent.mixins import JsonMixin


class Role(StrEnum):
    """Who produced a message."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True)
class Message(JsonMixin):
    """One immutable entry in a conversation.

    ``name`` holds the tool name, so it is required for ``Role.TOOL`` and
    must be ``None`` for every other role.
    """

    role: Role
    content: str
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role == Role.TOOL and not self.name:
            raise ValueError("a tool message requires a tool name")
        if self.role != Role.TOOL and self.name is not None:
            raise ValueError(f"a {self.role} message must not have a name")

    def __str__(self) -> str:
        speaker = f"{self.role}({self.name})" if self.name else str(self.role)
        return f"{speaker}: {self.content}"

    def to_dict(self) -> dict[str, Any]:
        """Return the fields as a JSON-serializable dictionary."""
        return {"role": self.role.value, "content": self.content, "name": self.name}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Create a message from the output of ``to_dict``."""
        return cls(
            role=Role(data["role"]),
            content=data["content"],
            name=data.get("name"),
        )


@dataclass(frozen=True)
class ToolCall:
    """A request to run one tool with the given arguments."""

    tool_name: str
    args: Mapping[str, Any] = field(hash=False)

    def __post_init__(self) -> None:
        # Deep copy so later changes to the caller's data, including nested lists,
        # do not leak in. A frozen dataclass blocks normal assignment, hence
        # object.__setattr__.
        object.__setattr__(self, "args", MappingProxyType(deepcopy(dict(self.args))))
