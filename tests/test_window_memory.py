"""Tests for WindowMemory."""

import pytest

from mini_agent.memory.conversation import ConversationMemory
from mini_agent.memory.window import WindowMemory
from mini_agent.messages import Message, Role

SYSTEM = Message(Role.SYSTEM, "Be brief.")
QUESTION = Message(Role.USER, "What is 2 + 3?")
ACTION = Message(Role.ASSISTANT, "Action: calculator")
RESULT = Message(Role.TOOL, "5", name="calculator")
ANSWER = Message(Role.ASSISTANT, "Final Answer: 5")


def test_is_a_conversation_memory() -> None:
    """Verify the inheritance and the property."""
    memory = WindowMemory(4)
    assert isinstance(memory, ConversationMemory)
    assert memory.max_messages == 4
    assert len(memory) == 0


@pytest.mark.parametrize("max_messages", [-1, 0, 1])
def test_too_small_limit_raises_value_error(max_messages: int) -> None:
    """Verify that the window must fit an action and its result."""
    with pytest.raises(ValueError, match="at least 2"):
        WindowMemory(max_messages)


def test_max_messages_is_read_only() -> None:
    """Verify that the limit cannot be changed from outside."""
    with pytest.raises(AttributeError):
        WindowMemory(2).max_messages = 5  # type: ignore[misc]


def test_keeps_everything_up_to_the_limit() -> None:
    """Verify that nothing is dropped when the window is exactly full."""
    memory = WindowMemory(3)
    for message in (QUESTION, ACTION, RESULT):
        memory.add(message)
    assert memory.messages() == [QUESTION, ACTION, RESULT]


def test_add_drops_the_oldest_message() -> None:
    """Verify that the newest messages stay in order."""
    memory = WindowMemory(2)
    for message in (QUESTION, ACTION, RESULT):
        memory.add(message)
    assert memory.messages() == [ACTION, RESULT]


def test_leading_system_message_is_kept_and_not_counted() -> None:
    """Verify that the system message survives trimming."""
    memory = WindowMemory(2, [SYSTEM])
    for message in (QUESTION, ACTION, RESULT):
        memory.add(message)
    assert memory.messages() == [SYSTEM, ACTION, RESULT]


def test_later_system_message_is_dropped_like_any_other() -> None:
    """Verify that only a leading system message is special."""
    memory = WindowMemory(2, [QUESTION, SYSTEM, ACTION, RESULT])
    assert memory.messages() == [ACTION, RESULT]


@pytest.mark.parametrize("head", [[], [SYSTEM]])
def test_tool_result_without_its_action_is_dropped(head: list[Message]) -> None:
    """Verify that trimming never leaves an orphan tool result."""
    memory = WindowMemory(2, [*head, QUESTION, ACTION, RESULT])
    memory.add(ANSWER)
    assert memory.messages() == [*head, ANSWER]


def test_initial_messages_are_trimmed() -> None:
    """Verify that the limit also applies to the constructor."""
    memory = WindowMemory(2, [QUESTION, ACTION, RESULT, ANSWER, QUESTION])
    assert memory.messages() == [ANSWER, QUESTION]


def test_clear_then_add_works() -> None:
    """Verify that the limit still applies after clear."""
    memory = WindowMemory(2, [SYSTEM, QUESTION])
    memory.clear()
    for message in (QUESTION, ACTION, RESULT):
        memory.add(message)
    assert memory.messages() == [ACTION, RESULT]


def test_later_system_message_never_becomes_the_leading_one() -> None:
    """Verify that trimming does not pin a system message by accident."""
    memory = WindowMemory(2, [QUESTION, SYSTEM, ACTION])
    memory.add(RESULT)
    assert memory.messages() == [ACTION, RESULT]
