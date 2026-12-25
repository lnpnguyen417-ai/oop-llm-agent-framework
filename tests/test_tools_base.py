"""Tests for ToolParam, ParamType, and BaseTool template method."""

from collections.abc import Mapping
from typing import Any

import pytest

from mini_agent.errors import InvalidToolArgsError, ToolError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam


class SampleTool(BaseTool):
    """Minimal concrete tool used to test BaseTool validation."""

    def __init__(self) -> None:
        params = [
            ToolParam("text", ParamType.STRING, "Input text"),
            ToolParam("count", ParamType.INTEGER, "Repeat count"),
            ToolParam("scale", ParamType.NUMBER, "Optional scale", required=False),
            ToolParam("shout", ParamType.BOOLEAN, "Uppercase flag", required=False),
        ]
        super().__init__("sample", "Repeat text with options.", params)

    def _execute(self, args: Mapping[str, Any]) -> str:
        text = str(args["text"]) * int(args["count"])
        if args.get("shout"):
            text = text.upper()
        if "scale" in args:
            return f"{text}:{args['scale']}"
        return text


class CrashingTool(BaseTool):
    """Tool that triggers an unexpected runtime error."""

    def __init__(self) -> None:
        super().__init__("crash", "Always divides by zero.")

    def _execute(self, args: Mapping[str, Any]) -> str:
        _ = 1 / 0
        return "unreachable"


def test_tool_param_rejects_blank_name() -> None:
    """Verify ToolParam rejects empty or whitespace-only names."""
    with pytest.raises(ValueError, match="parameter name"):
        ToolParam("   ", ParamType.STRING, "Blank name")


def test_base_tool_rejects_blank_name_and_duplicate_params() -> None:
    """Verify BaseTool invariants on name and parameter uniqueness."""

    class BadNameTool(BaseTool):
        def _execute(self, args: Mapping[str, Any]) -> str:
            return ""

    with pytest.raises(ValueError, match="tool name"):
        BadNameTool(" ", "desc")

    dup = ToolParam("x", ParamType.STRING, "first")
    with pytest.raises(ValueError, match="duplicate"):
        BadNameTool("ok", "desc", [dup, dup])


def test_base_tool_valid_run_and_representations() -> None:
    """Verify valid execution, optional args, __str__, and ReprMixin."""
    tool = SampleTool()
    assert tool.run({"text": "hi", "count": 2}) == "hihi"
    assert tool.run({"text": "hi", "count": 2, "scale": 1.5, "shout": True}) == (
        "HIHI:1.5"
    )
    assert str(tool) == "sample: Repeat text with options."
    assert "SampleTool(" in repr(tool)


def test_base_tool_rejects_missing_and_unknown_args() -> None:
    """Verify missing required args and unexpected keys raise InvalidToolArgsError."""
    tool = SampleTool()
    with pytest.raises(InvalidToolArgsError, match="Missing required"):
        tool.run({"text": "hi"})
    with pytest.raises(InvalidToolArgsError, match="Unknown argument"):
        tool.run({"text": "hi", "count": 1, "extra": 99})


@pytest.mark.parametrize(
    "bad_args",
    [
        {"text": 123, "count": 1},
        {"text": "hi", "count": 1.5},
        {"text": "hi", "count": True},
        {"text": "hi", "count": 1, "scale": False},
        {"text": "hi", "count": 1, "scale": "fast"},
        {"text": "hi", "count": 1, "shout": "yes"},
    ],
)
def test_base_tool_rejects_wrong_types(bad_args: dict[str, Any]) -> None:
    """Verify type checking rejects mismatched types, including bool as int/number."""
    tool = SampleTool()
    with pytest.raises(InvalidToolArgsError, match="must be of type"):
        tool.run(bad_args)


def test_base_tool_wraps_unexpected_error_as_tool_error() -> None:
    """Verify non-ToolError exceptions are wrapped with their original cause."""
    with pytest.raises(ToolError, match="crash") as exc_info:
        CrashingTool().run({})
    assert isinstance(exc_info.value.__cause__, ZeroDivisionError)
