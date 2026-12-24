"""Abstract interface for planning strategies."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.messages import Message
from mini_agent.mixins import ReprMixin


class PlanningStrategy(ReprMixin, ABC):
    """Decide how an agent works its way from a question to an answer."""

    @abstractmethod
    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        """Yield every new message, ending with the final answer.

        The question must already be in ``context.memory``. The caller must
        add each message to that memory before asking for the next one.
        """
