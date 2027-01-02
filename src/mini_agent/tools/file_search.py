"""Safe file reading and line-search tool restricted to a root directory."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from mini_agent.errors import InvalidToolArgsError, ToolError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam


class FileSearchTool(BaseTool):
    """Read a text file or search matching lines inside ``root_dir``."""

    def __init__(self, root_dir: Path) -> None:
        resolved = root_dir.resolve()
        if not resolved.is_dir():
            raise ValueError(f"root_dir must be an existing directory: {resolved}")
        self._root_dir = resolved
        params = [
            ToolParam(
                "path",
                ParamType.STRING,
                "Relative path to a text file inside root_dir",
            ),
            ToolParam(
                "query",
                ParamType.STRING,
                "Optional keyword to filter matching lines",
                required=False,
            ),
        ]
        super().__init__(
            "file_search",
            "Read a file or search for lines matching a keyword in root_dir.",
            params,
        )

    def _resolve_safe(self, raw_path: str) -> Path:
        """Resolve ``raw_path`` under ``root_dir`` and block path traversal."""
        cleaned = raw_path.strip()
        if not cleaned:
            raise InvalidToolArgsError("path must not be empty")
        target = (self._root_dir / cleaned).resolve()
        if not target.is_relative_to(self._root_dir):
            raise InvalidToolArgsError(f"Path escapes root_dir: {raw_path!r}")
        if not target.is_file():
            raise ToolError(f"File not found: {raw_path!r}")
        return target

    def _execute(self, args: Mapping[str, Any]) -> str:
        target = self._resolve_safe(str(args["path"]))
        content = target.read_text(encoding="utf-8")
        if "query" not in args:
            return content

        keyword = str(args["query"]).strip()
        if not keyword:
            raise InvalidToolArgsError("query must not be empty")
        needle = keyword.lower()
        matches = [
            f"L{idx}: {line}"
            for idx, line in enumerate(content.splitlines(), start=1)
            if needle in line.lower()
        ]
        if not matches:
            return f"No matches found for {keyword!r}"
        return "\n".join(matches)
