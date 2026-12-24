"""Abstract interface for language models."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from mini_agent.messages import Message


class LLM(ABC):
    """A language model that turns a conversation into text."""

    @abstractmethod
    def generate(self, messages: Sequence[Message]) -> str:
        """Return the model's raw text reply to ``messages``, oldest first.

        Raise ``LLMError`` if the call fails.
        """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Name of the model, used in traces."""
