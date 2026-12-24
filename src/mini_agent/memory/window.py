"""Memory that keeps only the most recent messages."""

from collections.abc import Iterable

from mini_agent.memory.conversation import ConversationMemory
from mini_agent.messages import Message, Role


class WindowMemory(ConversationMemory):
    """Keep a leading system message and the last ``max_messages`` others."""

    # Smallest window that fits an action and its tool result.
    MIN_MESSAGES = 2

    def __init__(self, max_messages: int, messages: Iterable[Message] = ()) -> None:
        if max_messages < self.MIN_MESSAGES:
            raise ValueError(f"max_messages must be at least {self.MIN_MESSAGES}")
        super().__init__(messages)
        self._max_messages = max_messages
        self._trim()

    @property
    def max_messages(self) -> int:
        """Largest number of messages kept, not counting a leading system one."""
        return self._max_messages

    def add(self, message: Message) -> None:
        """Append ``message``, then drop the oldest ones over the limit."""
        super().add(message)
        self._trim()

    def _trim(self) -> None:
        has_system = bool(self._messages) and self._messages[0].role == Role.SYSTEM
        start = 1 if has_system else 0
        excess = len(self._messages) - start - self._max_messages
        if excess <= 0:
            return
        del self._messages[start : start + excess]
        # The action that produced this result was just dropped.
        if self._messages[start].role == Role.TOOL:
            del self._messages[start]
