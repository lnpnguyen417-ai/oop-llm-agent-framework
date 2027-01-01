"""Planning strategy that writes a whole plan before doing any of it."""

from collections.abc import Generator, Iterator
from dataclasses import replace

from mini_agent.agent.context import RunContext
from mini_agent.agent.plan_parser import PLAN, PlanParser
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError, ParseError
from mini_agent.messages import Message, Role


def _instructions(tools: str) -> str:
    """Return the system prompt: the tools and the plan format."""
    return f"""\
Write a plan to answer the user's question. Do not carry it out yet.

These tools will be available for each step:
{tools}

Reply with one short step per line:
{PLAN}:
1. the first step
2. the second step"""


class PlanAndExecuteStrategy(PlanningStrategy):
    """Ask the LLM for a plan, then let another strategy carry out each step."""

    MAX_PLAN_ATTEMPTS = 3

    def __init__(self, executor: PlanningStrategy) -> None:
        self._executor = executor
        self._parser = PlanParser()

    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        """Yield the plan, the work on each step, then the answer."""
        steps = yield from self._make_plan(context)
        for number, step in enumerate(steps, start=1):
            yield from self._execute(context, f"Step {number}/{len(steps)}: {step}")
        yield from self._execute(
            context, f"Use the results above to answer: {context.query}"
        )

    def _make_plan(self, context: RunContext) -> Generator[Message, None, list[str]]:
        """Yield the messages of each attempt and return the first valid plan."""
        instructions = _instructions(self._describe_tools(context))
        for number in range(1, self.MAX_PLAN_ATTEMPTS + 1):
            text = self._ask_llm(context, number, instructions)
            yield Message(Role.ASSISTANT, text)
            try:
                return self._parser.parse(text)
            except ParseError as exc:
                yield Message(Role.USER, f"Invalid reply: {exc}")
        raise MaxStepsExceededError(
            f"no valid plan after {self.MAX_PLAN_ATTEMPTS} attempt(s)"
        )

    def _execute(self, context: RunContext, query: str) -> Iterator[Message]:
        """Hand ``query`` to the executor as if the user had just asked it."""
        yield Message(Role.USER, query)
        yield from self._executor.iter_steps(replace(context, query=query))
