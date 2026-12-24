"""Tests for ConversationMemory."""

from collections.abc import Iterator

import pytest

from mini_agent.memory.base import Memory
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.messages import Message, Role


@pytest.fixture
def history() -> list[Message]:
    """Return three messages, oldest first."""
    return [
        Message(Role.USER, "What is 2 + 3?"),
        Message(Role.ASSISTANT, "5"),
        Message(Role.USER, "Thanks"),
    ]


def test_memory_is_abstract() -> None:
    """Verify that Memory cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Memory()  # type: ignore[abstract]


def test_new_memory_is_empty() -> None:
    """Verify the default state."""
    memory = ConversationMemory()
    assert isinstance(memory, Memory)
    assert len(memory) == 0
    assert memory.messages() == []


def test_add_keeps_order(history: list[Message]) -> None:
    """Verify that messages are stored oldest first."""
    memory = ConversationMemory()
    for message in history:
        memory.add(message)
    assert memory.messages() == history


def test_initial_messages_are_copied(history: list[Message]) -> None:
    """Verify that changing the caller's list has no effect."""
    memory = ConversationMemory(history)
    history.clear()
    assert len(memory) == 3


def test_messages_returns_a_copy(history: list[Message]) -> None:
    """Verify that callers cannot change the stored messages."""
    memory = ConversationMemory(history)
    memory.messages().clear()
    assert memory.messages() == history


def test_clear_removes_all_messages(history: list[Message]) -> None:
    """Verify that the memory can be reused after clear."""
    memory = ConversationMemory(history)
    memory.clear()
    assert len(memory) == 0
    memory.add(history[0])
    assert memory.messages() == [history[0]]


def test_contains_compares_by_value(history: list[Message]) -> None:
    """Verify that ``in`` finds an equal message."""
    memory = ConversationMemory(history)
    assert Message(Role.ASSISTANT, "5") in memory
    assert Message(Role.USER, "5") not in memory
    assert "5" not in memory


def test_iteration_is_repeatable(history: list[Message]) -> None:
    """Verify that each loop starts from the oldest message."""
    memory = ConversationMemory(history)
    assert list(memory) == history
    assert list(memory) == history


def test_adding_while_iterating_does_not_extend_the_loop(
    history: list[Message],
) -> None:
    """Verify that a loop only sees the messages present when it started."""
    memory = ConversationMemory(history)
    for message in memory:
        memory.add(message)
    assert memory.messages() == history * 2


@pytest.mark.parametrize(
    ("n", "expected"),
    [(-1, []), (0, []), (1, ["Thanks"]), (2, ["5", "Thanks"])],
)
def test_recent_yields_last_messages_oldest_first(
    n: int, expected: list[str], history: list[Message]
) -> None:
    """Verify the number and the order of the yielded messages."""
    memory = ConversationMemory(history)
    assert [message.content for message in memory.recent(n)] == expected


@pytest.mark.parametrize("n", [3, 10])
def test_recent_with_large_n_yields_everything(n: int, history: list[Message]) -> None:
    """Verify that n may exceed the number of messages."""
    assert list(ConversationMemory(history).recent(n)) == history


def test_recent_is_lazy(history: list[Message]) -> None:
    """Verify that recent returns an iterator, not a list."""
    recent = ConversationMemory(history).recent(2)
    assert isinstance(recent, Iterator)
    assert next(recent).content == "5"


def test_repr_shows_messages(history: list[Message]) -> None:
    """Verify the repr built by ReprMixin."""
    memory = ConversationMemory(history[:1])
    assert repr(memory) == f"ConversationMemory(messages=[{history[0]!r}])"
