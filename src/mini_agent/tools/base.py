"""Base tool abstraction, parameter schema, and argument validation."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from mini_agent.errors import InvalidToolArgsError, ToolError
from mini_agent.mixins import ReprMixin


class ParamType(StrEnum):
    """Supported primitive types for tool arguments."""

    STRING = "string"
    INTEGER = "integer"
    NUMBER = "number"
    BOOLEAN = "boolean"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


_TYPE_CHECKS: dict[ParamType, Callable[[object], bool]] = {
    ParamType.STRING: lambda v: isinstance(v, str),
    ParamType.INTEGER: _is_int,
    ParamType.NUMBER: _is_number,
    ParamType.BOOLEAN: lambda v: isinstance(v, bool),
}


@dataclass(frozen=True)
class ToolParam:
    """Schema describing one argument accepted by a tool."""

    name: str
    type: ParamType
    description: str
    required: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("parameter name must not be empty")


class BaseTool(ReprMixin, ABC):
    """Abstract base class for all agent tools (Template Method pattern)."""

    def __init__(
        self,
        name: str,
        description: str,
        params: Sequence[ToolParam] = (),
    ) -> None:
        if not name.strip():
            raise ValueError("tool name must not be empty")
        names = [param.name for param in params]
        if len(names) != len(set(names)):
            raise ValueError("duplicate parameter names are not allowed")
        self._name = name
        self._description = description
        self._params: tuple[ToolParam, ...] = tuple(params)

    @property
    def name(self) -> str:
        """Unique identifier used by the agent to call this tool."""
        return self._name

    @property
    def description(self) -> str:
        """Short summary of what the tool does."""
        return self._description

    @property
    def params(self) -> tuple[ToolParam, ...]:
        """Immutable tuple of accepted parameters."""
        return self._params

    def run(self, args: Mapping[str, Any]) -> str:
        """Validate arguments, execute the tool, and wrap unexpected errors."""
        self._validate(args)
        try:
            return self._execute(args)
        except ToolError:
            raise
        except Exception as exc:
            raise ToolError(f"Tool '{self._name}' failed: {exc}") from exc

    def _validate(self, args: Mapping[str, Any]) -> None:
        """Check missing, unknown, or mistyped arguments against ``params``."""
        known = {param.name: param for param in self._params}
        unknown = set(args) - set(known)
        if unknown:
            names = ", ".join(sorted(unknown))
            raise InvalidToolArgsError(
                f"Unknown argument(s) for '{self._name}': {names}"
            )

        for param in self._params:
            if param.name not in args:
                if param.required:
                    raise InvalidToolArgsError(
                        f"Missing required argument '{param.name}' for '{self._name}'"
                    )
                continue
            value = args[param.name]
            if not _TYPE_CHECKS[param.type](value):
                raise InvalidToolArgsError(
                    f"Argument '{param.name}' must be of type {param.type.value}"
                )

    @abstractmethod
    def _execute(self, args: Mapping[str, Any]) -> str:
        """Run the tool logic after arguments have been validated."""

    def __str__(self) -> str:
        return f"{self._name}: {self._description}"
