"""Planning strategy that alternates reasoning and tool calls."""

from collections.abc import Iterator

from mini_agent.agent.context import RunContext
from mini_agent.agent.parser import ACTION, ACTION_INPUT, FINAL_ANSWER, ReActParser
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError, ParseError
from mini_agent.messages import Message, Role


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
        instructions = _instructions(self._describe_tools(context))
        for number in range(1, self._max_steps + 1):
            text = self._ask_llm(context, number, instructions)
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
