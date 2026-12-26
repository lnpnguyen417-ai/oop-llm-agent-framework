"""Steps an agent can take after one LLM reply."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.errors import ToolError
from mini_agent.messages import Message, Role, ToolCall
from mini_agent.mixins import ReprMixin
from mini_agent.tracing import EventKind, TraceSpan


class AgentStep(ReprMixin, ABC):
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


class ToolStep(AgentStep):
    """The LLM asked for a tool."""

    def __init__(self, text: str, call: ToolCall) -> None:
        self._text = text
        self._call = call

    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        """Yield the LLM's request, run the tool, then yield its result.

        A tool error becomes the result, so the LLM can read it and try again.
        """
        yield Message(Role.ASSISTANT, self._text)
        name, args = self._call.tool_name, self._call.args
        try:
            with TraceSpan(context.tracer, step, EventKind.TOOL, name, args) as span:
                result = context.registry.get(name).run(args)
                span.set_result(result)
        except ToolError as exc:
            result = f"Error: {exc}"
        yield Message(Role.TOOL, result, name=name)
