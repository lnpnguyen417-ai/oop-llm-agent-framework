"""Scripted language model for tests and offline demos."""

from collections.abc import Iterable, Sequence

from mini_agent.errors import ScriptExhaustedError
from mini_agent.llm.base import LLM
from mini_agent.messages import Message
from mini_agent.mixins import ReprMixin


class FakeLLM(ReprMixin, LLM):
    """Replay scripted responses in order and record every call."""

    def __init__(self, responses: Iterable[str]) -> None:
        self._responses = list(responses)
        self._calls: list[list[Message]] = []

    @property
    def model_name(self) -> str:
        """Name of the model, used in traces."""
        return "fake"

    @property
    def calls(self) -> list[list[Message]]:
        """Copy of the messages received by each successful call."""
        return [list(messages) for messages in self._calls]

    @property
    def remaining(self) -> int:
        """Number of scripted responses not used yet."""
        return len(self._responses) - len(self._calls)

    def generate(self, messages: Sequence[Message]) -> str:
        """Return the next scripted response.

        Raise ``ScriptExhaustedError`` if no response is left.
        """
        if self.remaining == 0:
            raise ScriptExhaustedError(
                f"no scripted response left after {len(self._calls)} call(s)"
            )
        response = self._responses[len(self._calls)]
        self._calls.append(list(messages))
        return response
