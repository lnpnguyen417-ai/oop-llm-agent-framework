"""Steps an agent can take after one LLM reply."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.messages import Message, Role


class AgentStep(ABC):
    """One decision made by the LLM.

    The planning loop only uses ``run`` and ``is_final``, so it never has to
    check which kind of step it holds.
    """

    @property
    def is_final(self) -> bool:
        """Whether the loop must stop after this step."""
        return False

    @abstractmethod
    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        """Carry out the step and yield the messages it produces.

        ``step`` is the position in the loop, starting from 1.
        """


class FinalStep(AgentStep):
    """The LLM gave its final answer."""

    def __init__(self, answer: str) -> None:
        self._answer = answer

    @property
    def is_final(self) -> bool:
        """Always true: nothing is left to do after the answer."""
        return True

    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        """Yield the answer as one assistant message."""
        yield Message(Role.ASSISTANT, self._answer)
