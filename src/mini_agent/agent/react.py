"""Planning strategy that alternates reasoning and tool calls."""

from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.agent.parser import ACTION, ACTION_INPUT, FINAL_ANSWER, ReActParser
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError, ParseError
from mini_agent.messages import Message, Role
from mini_agent.tracing import EventKind, TraceSpan


def _instructions(tools: str) -> str:
    """Return the system prompt: the tools and the reply format."""
    return f"""\
Answer the user's question. Use the tools below when you need them.

Tools:
{tools}

To use a tool, reply with:
Thought: why you need the tool
{ACTION}: the tool name
{ACTION_INPUT}: the arguments as a JSON object on one line, or {{}} if none

When you know the answer, reply with:
Thought: how you know
{FINAL_ANSWER}: the answer

Use one tool per reply, then stop. The next message holds its result."""


class ReActStrategy(PlanningStrategy):
    """Ask the LLM for one step at a time until it gives a final answer."""

    DEFAULT_MAX_STEPS = 10

    def __init__(self, max_steps: int = DEFAULT_MAX_STEPS) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        self._max_steps = max_steps
        self._parser = ReActParser()

    @property
    def max_steps(self) -> int:
        """Largest number of LLM calls in one run."""
        return self._max_steps

    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        """Yield the messages of each step until the answer is found."""
        for number in range(1, self._max_steps + 1):
            text = self._ask_llm(context, number)
            try:
                step = self._parser.parse(text)
            except ParseError as exc:
                yield Message(Role.ASSISTANT, text)
                yield Message(Role.USER, f"Invalid reply: {exc}")
                continue
            yield from step.run(context, number)
            if step.is_final:
                return
        raise MaxStepsExceededError(f"no final answer after {self._max_steps} step(s)")

    def _ask_llm(self, context: RunContext, number: int) -> str:
        """Return the LLM's next reply and record the call."""
        prompt = self._build_prompt(context)
        name = context.llm.model_name
        with TraceSpan(context.tracer, number, EventKind.LLM, name, {}) as span:
            text = context.llm.generate(prompt)
            span.set_result(text)
        return text

    def _build_prompt(self, context: RunContext) -> list[Message]:
        """Put the instructions, and the question if it was lost, before the history."""
        tools = "\n".join(f"- {line}" for line in context.registry.describe_all())
        system = Message(Role.SYSTEM, _instructions(tools or "(none)"))
        question = Message(Role.USER, context.query)
        history = context.memory.messages()
        if question not in history:
            has_system = bool(history) and history[0].role == Role.SYSTEM
            history.insert(1 if has_system else 0, question)
        return [system, *history]
