"""Fixtures shared by the agent tests."""

from collections.abc import Callable, Mapping
from typing import Any

import pytest

from mini_agent.agent.agent import Agent
from mini_agent.agent.context import RunContext
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.tools.base import BaseTool, ParamType, ToolParam
from mini_agent.tools.calculator import CalculatorTool
from mini_agent.tools.exchange_rate import ExchangeRateTool
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import ListTracer

type AgentFactory = Callable[[FakeLLM, PlanningStrategy], Agent]


class EchoTool(BaseTool):
    """Return its input, so tests can predict the result."""

    def __init__(self) -> None:
        text = ToolParam("text", ParamType.STRING, "Text to repeat.")
        super().__init__("echo", "Repeat the given text.", [text])

    def _execute(self, args: Mapping[str, Any]) -> str:
        return str(args["text"])


@pytest.fixture
def tracer() -> ListTracer:
    """Return the tracer used by ``context``."""
    return ListTracer()


@pytest.fixture
def context(tracer: ListTracer) -> RunContext:
    """Return a context whose LLM must not be called."""
    return RunContext(
        llm=FakeLLM([]),
        memory=ConversationMemory(),
        registry=ToolRegistry([EchoTool()]),
        tracer=tracer,
        query="Say hi.",
    )


@pytest.fixture
def currency_registry() -> ToolRegistry:
    """Return the two real tools, with a fixed exchange rate."""
    return ToolRegistry([ExchangeRateTool({("USD", "VND"): 25400}), CalculatorTool()])


@pytest.fixture
def make_agent(context: RunContext) -> AgentFactory:
    """Return a function that builds an agent around ``context``."""

    def make(llm: FakeLLM, strategy: PlanningStrategy) -> Agent:
        return Agent(
            name="helper",
            llm=llm,
            memory=context.memory,
            registry=context.registry,
            strategy=strategy,
            tracer=context.tracer,
        )

    return make
