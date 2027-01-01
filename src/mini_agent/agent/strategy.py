"""Abstract interface for planning strategies."""

from abc import ABC, abstractmethod
from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.messages import Message, Role
from mini_agent.mixins import ReprMixin
from mini_agent.tracing import EventKind, TraceSpan


class PlanningStrategy(ReprMixin, ABC):
    """Decide how an agent works its way from a question to an answer."""

    @abstractmethod
    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        """Yield every new message, ending with the final answer.

        The question must already be in ``context.memory``. The caller must
        add each message to that memory before asking for the next one.
        """

    def _ask_llm(self, context: RunContext, number: int, instructions: str) -> str:
        """Return the LLM's next reply and record the call."""
        prompt = self._build_prompt(context, instructions)
        name = context.llm.model_name
        with TraceSpan(context.tracer, number, EventKind.LLM, name, {}) as span:
            text = context.llm.generate(prompt)
            span.set_result(text)
        return text

    @staticmethod
    def _build_prompt(context: RunContext, instructions: str) -> list[Message]:
        """Put the instructions, and the question if it was lost, before the history."""
        question = Message(Role.USER, context.query)
        history = context.memory.messages()
        if question not in history:
            has_system = bool(history) and history[0].role == Role.SYSTEM
            history.insert(1 if has_system else 0, question)
        return [Message(Role.SYSTEM, instructions), *history]

    @staticmethod
    def _describe_tools(context: RunContext) -> str:
        """Return one line per tool, ready to put in the instructions."""
        lines = [f"- {line}" for line in context.registry.describe_all()]
        return "\n".join(lines) or "(none)"
