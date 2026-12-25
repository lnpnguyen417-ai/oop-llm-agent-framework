"""Tests for ToolRegistry container and polymorphic tool lookup."""

from collections.abc import Mapping
from typing import Any

import pytest

from mini_agent.errors import ToolNotFoundError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam
from mini_agent.tools.registry import ToolRegistry


class DummyTool(BaseTool):
    """Simple configurable tool for testing ToolRegistry."""

    def __init__(
        self,
        name: str,
        description: str,
        params: list[ToolParam] | None = None,
    ) -> None:
        super().__init__(name, description, params or [])

    def _execute(self, args: Mapping[str, Any]) -> str:
        return f"{self.name}:{dict(args)}"


@pytest.fixture
def registry() -> ToolRegistry:
    """Return a registry populated with two tools in unsorted order."""
    zeta = DummyTool(
        "zeta",
        "Last tool.",
        [ToolParam("query", ParamType.STRING, "Search text")],
    )
    alpha = DummyTool(
        "alpha",
        "First tool.",
        [ToolParam("limit", ParamType.INTEGER, "Max rows", required=False)],
    )
    return ToolRegistry([zeta, alpha])


def test_register_and_get_tools(registry: ToolRegistry) -> None:
    """Verify tools can be retrieved by name and duplicates are rejected."""
    tool = registry.get("alpha")
    assert tool.name == "alpha"
    assert tool.run({}) == "alpha:{}"

    with pytest.raises(ValueError, match="already registered"):
        registry.register(DummyTool("alpha", "Duplicate."))


def test_get_unknown_tool_raises_not_found(registry: ToolRegistry) -> None:
    """Verify missing tool names raise ToolNotFoundError."""
    with pytest.raises(ToolNotFoundError, match="ghost"):
        registry.get("ghost")


def test_registry_container_dunder_methods(registry: ToolRegistry) -> None:
    """Verify __len__, __iter__, __contains__, and __repr__."""
    assert len(registry) == 2
    assert "alpha" in registry
    assert "missing" not in registry
    assert 123 not in registry
    assert [t.name for t in registry] == ["zeta", "alpha"]
    assert "ToolRegistry(" in repr(registry)


def test_list_tools_defensive_copy_and_key_sorting(registry: ToolRegistry) -> None:
    """Verify list_tools returns a copy and supports custom sort key."""
    listed = registry.list_tools()
    listed.clear()
    assert len(registry) == 2

    sorted_tools = registry.list_tools(key=lambda tool: tool.name)
    assert [tool.name for tool in sorted_tools] == ["alpha", "zeta"]


def test_describe_all_includes_params_and_descriptions(
    registry: ToolRegistry,
) -> None:
    """Verify describe_all formats required and optional params for prompts."""
    lines = registry.describe_all()
    assert len(lines) == 2
    assert "zeta(query: string (Search text)): Last tool." in lines
    assert "alpha(limit?: integer (Max rows)): First tool." in lines
