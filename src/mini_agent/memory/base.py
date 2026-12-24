"""Abstract interface for conversation memory."""

from abc import ABC, abstractmethod

from mini_agent.messages import Message


class Memory(ABC):
    """Store the messages of one conversation, oldest first."""

    @abstractmethod
    def add(self, message: Message) -> None:
        """Append ``message`` as the newest entry."""

    @abstractmethod
    def messages(self) -> list[Message]:
        """Return a copy of the stored messages, oldest first."""

    @abstractmethod
    def clear(self) -> None:
        """Remove all stored messages."""
