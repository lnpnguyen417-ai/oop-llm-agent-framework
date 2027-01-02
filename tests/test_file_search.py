"""Unit tests for FileSearchTool including path traversal protection."""

from pathlib import Path

import pytest

from mini_agent.errors import InvalidToolArgsError, ToolError
from mini_agent.tools.file_search import FileSearchTool


@pytest.fixture
def workspace(tmp_path: Path) -> tuple[Path, Path]:
    """Create an allowed root_dir and a secret file outside it."""
    root = tmp_path / "allowed"
    sub = root / "docs"
    sub.mkdir(parents=True)
    (root / "notes.txt").write_text(
        "Hello world\nTỷ giá hôm nay là 26030,01\nPython OOP project\n",
        encoding="utf-8",
    )
    (sub / "info.txt").write_text("Nested file content", encoding="utf-8")

    secret = tmp_path / "secret.txt"
    secret.write_text("TOP SECRET", encoding="utf-8")
    return root, secret


def test_init_rejects_non_directory(tmp_path: Path) -> None:
    """Check FileSearchTool rejects a missing or non-directory root_dir."""
    missing = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="existing directory"):
        FileSearchTool(missing)


def test_read_full_file_and_nested_file(workspace: tuple[Path, Path]) -> None:
    """Check reading full files inside root_dir and subdirectories."""
    root, _ = workspace
    tool = FileSearchTool(root)
    assert "Tỷ giá hôm nay" in tool.run({"path": "notes.txt"})
    assert tool.run({"path": "docs/info.txt"}) == "Nested file content"


def test_search_lines_case_insensitive_and_no_match(
    workspace: tuple[Path, Path],
) -> None:
    """Check keyword search returns numbered matching lines or a no-match note."""
    root, _ = workspace
    tool = FileSearchTool(root)
    result = tool.run({"path": "notes.txt", "query": "python"})
    assert result == "L3: Python OOP project"

    missing = tool.run({"path": "notes.txt", "query": "java"})
    assert "No matches found" in missing


@pytest.mark.parametrize("bad_path", ["../secret.txt", "docs/../../secret.txt"])
def test_blocks_relative_path_traversal(
    workspace: tuple[Path, Path], bad_path: str
) -> None:
    """Check ../ traversal outside root_dir is blocked."""
    root, _ = workspace
    tool = FileSearchTool(root)
    with pytest.raises(InvalidToolArgsError, match="escapes root_dir"):
        tool.run({"path": bad_path})


def test_blocks_absolute_path_outside_root(workspace: tuple[Path, Path]) -> None:
    """Check absolute paths pointing outside root_dir are blocked."""
    root, secret = workspace
    tool = FileSearchTool(root)
    with pytest.raises(InvalidToolArgsError, match="escapes root_dir"):
        tool.run({"path": str(secret)})


def test_missing_file_directory_and_blank_args(workspace: tuple[Path, Path]) -> None:
    """Check missing files, directories, and blank arguments raise proper errors."""
    root, _ = workspace
    tool = FileSearchTool(root)
    with pytest.raises(ToolError, match="File not found"):
        tool.run({"path": "nope.txt"})
    with pytest.raises(ToolError, match="File not found"):
        tool.run({"path": "docs"})
    with pytest.raises(InvalidToolArgsError, match="must not be empty"):
        tool.run({"path": "   "})
    with pytest.raises(InvalidToolArgsError, match="must not be empty"):
        tool.run({"path": "notes.txt", "query": "   "})
