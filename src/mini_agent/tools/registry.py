"""Registry container for looking up and describing tools."""

from collections.abc import Callable, Iterable, Iterator

from mini_agent.errors import ToolNotFoundError
from mini_agent.tools.base import BaseTool, ToolParam


def _format_param(param: ToolParam) -> str:
    """Format one ToolParam for inclusion in the system prompt."""
    suffix = "" if param.required else "?"
    return f"{param.name}{suffix}: {param.type.value} ({param.description})"


class ToolRegistry:
    """Container that stores tools by name and supports polymorphic lookup."""

    def __init__(self, tools: Iterable[BaseTool] = ()) -> None:
        self._tools: dict[str, BaseTool] = {}
        for tool in tools:
            self.register(tool)

    def register(self, tool: BaseTool) -> None:
        """Register a tool under its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered")
        self._tools[tool.name] = tool

    def get(self, tool_name: str) -> BaseTool:
        """Return the tool registered under ``tool_name``."""
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise ToolNotFoundError(f"Tool '{tool_name}' not found") from exc

    def list_tools(
        self,
        key: Callable[[BaseTool], str] | None = None,
    ) -> list[BaseTool]:
        """Return a copy of registered tools, optionally sorted by ``key``."""
        tools = list(self._tools.values())
        if key is not None:
            return sorted(tools, key=key)
        return tools

    def describe_all(self) -> list[str]:
        """Return one prompt-ready description string per registered tool."""
        lines: list[str] = []
        for tool in self._tools.values():
            params = ", ".join(_format_param(p) for p in tool.params)
            lines.append(f"{tool.name}({params}): {tool.description}")
        return lines

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[BaseTool]:
        return iter(self._tools.values())

    def __contains__(self, tool_name: object) -> bool:
        return isinstance(tool_name, str) and tool_name in self._tools

    def __repr__(self) -> str:
        names = ", ".join(repr(name) for name in self._tools)
        return f"ToolRegistry([{names}])"
