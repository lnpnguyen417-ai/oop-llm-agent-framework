"""Memory that keeps the whole conversation."""

from collections.abc import Iterable, Iterator

from mini_agent.memory.base import Memory
from mini_agent.messages import Message
from mini_agent.mixins import ReprMixin


class ConversationMemory(ReprMixin, Memory):
    """Keep every message of a conversation, oldest first."""

    def __init__(self, messages: Iterable[Message] = ()) -> None:
        self._messages = list(messages)

    def add(self, message: Message) -> None:
        """Append ``message`` as the newest entry."""
        self._messages.append(message)

    def messages(self) -> list[Message]:
        """Return a copy of the stored messages, oldest first."""
        return list(self._messages)

    def clear(self) -> None:
        """Remove all stored messages."""
        self._messages.clear()

    def recent(self, n: int) -> Iterator[Message]:
        """Yield the last ``n`` messages, oldest first.

        Yield nothing if ``n`` is zero or negative.
        """
        # A plain [-n:] would return every message when n is 0.
        start = max(len(self._messages) - n, 0)
        yield from self._messages[start:]

    def __len__(self) -> int:
        return len(self._messages)

    def __iter__(self) -> Iterator[Message]:
        # Iterate over a copy so that add() inside a loop is safe.
        return iter(self.messages())

    def __contains__(self, item: object) -> bool:
        return item in self._messages
