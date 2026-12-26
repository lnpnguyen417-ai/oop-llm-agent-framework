"""Tests for the shared message types."""

from dataclasses import FrozenInstanceError

import pytest

from mini_agent.messages import Message, Role, ToolCall


@pytest.mark.parametrize("name", [None, ""])
def test_tool_message_without_name_raises_value_error(name: str | None) -> None:
    """Verify that a tool message must say which tool produced it."""
    with pytest.raises(ValueError, match="requires a tool name"):
        Message(Role.TOOL, "3", name)


@pytest.mark.parametrize("role", [Role.SYSTEM, Role.USER, Role.ASSISTANT])
def test_other_roles_with_name_raise_value_error(role: Role) -> None:
    """Verify that only tool messages may have a name."""
    with pytest.raises(ValueError, match="must not have a name"):
        Message(role, "hello", "calculator")


def test_equal_messages_have_equal_hashes() -> None:
    """Verify that __eq__ and __hash__ are consistent."""
    first = Message(Role.USER, "hello")
    second = Message(Role.USER, "hello")
    assert first == second
    assert hash(first) == hash(second)


def test_message_is_immutable() -> None:
    """Verify that fields cannot be reassigned."""
    message = Message(Role.USER, "hello")
    with pytest.raises(FrozenInstanceError):
        message.content = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (Message(Role.USER, "hello"), "user: hello"),
        (Message(Role.TOOL, "3", "calculator"), "tool(calculator): 3"),
    ],
)
def test_str_shows_speaker_and_content(message: Message, expected: str) -> None:
    """Verify the readable form of a message."""
    assert str(message) == expected


@pytest.mark.parametrize(
    "message",
    [Message(Role.USER, "tỷ giá"), Message(Role.TOOL, "3", "calculator")],
)
def test_message_json_round_trip(message: Message) -> None:
    """Verify that a message survives conversion to JSON and back."""
    restored = Message.from_json(message.to_json())
    assert restored == message
    assert isinstance(restored.role, Role)


def test_from_dict_accepts_missing_name() -> None:
    """Verify that the name key is optional."""
    message = Message.from_dict({"role": "user", "content": "hello"})
    assert message == Message(Role.USER, "hello")


def test_from_dict_rejects_unknown_role() -> None:
    """Verify that an unknown role is reported."""
    with pytest.raises(ValueError):
        Message.from_dict({"role": "robot", "content": "hello"})


def test_tool_call_copies_args() -> None:
    """Verify that changing the original dict does not affect the call."""
    args = {"expression": "1 + 2"}
    call = ToolCall("calculator", args)
    args["expression"] = "changed"
    assert call.args == {"expression": "1 + 2"}


def test_tool_call_args_are_read_only() -> None:
    """Verify that args cannot be modified through the call."""
    call = ToolCall("calculator", {"expression": "1 + 2"})
    with pytest.raises(TypeError):
        call.args["expression"] = "changed"  # type: ignore[index]


def test_equal_tool_calls_have_equal_hashes() -> None:
    """Verify that a call is hashable although args is a mapping."""
    first = ToolCall("calculator", {"expression": "1 + 2"})
    second = ToolCall("calculator", {"expression": "1 + 2"})
    assert first == second
    assert hash(first) == hash(second)


def test_tool_calls_with_different_args_are_not_equal() -> None:
    """Verify that args still take part in equality."""
    first = ToolCall("calculator", {"expression": "1 + 2"})
    second = ToolCall("calculator", {"expression": "3 + 4"})
    assert first != second


def test_tool_call_copies_nested_args() -> None:
    """Verify that changing a nested list does not affect the call."""
    tags = ["a"]
    call = ToolCall("search", {"tags": tags})
    tags.append("b")
    assert call.args == {"tags": ["a"]}
