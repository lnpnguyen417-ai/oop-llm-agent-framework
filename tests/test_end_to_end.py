"""Test the four layers together on the currency scenario."""

from dataclasses import replace

import pytest

from mini_agent.agent.agent import Agent
from mini_agent.agent.context import RunContext
from mini_agent.agent.react import ReActStrategy
from mini_agent.llm.fake import FakeLLM
from mini_agent.messages import Message, Role
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import EventKind, ListTracer
from tests.conftest import AgentFactory

QUERY = "Đổi 150 USD sang VND."
ASK_RATE = """Thought: I need the exchange rate first.
Action: exchange_rate
Action Input: {"base": "USD", "quote": "VND"}"""
MULTIPLY = """Thought: Now I multiply the amount by the rate.
Action: calculator
Action Input: {"expression": "150 * 25400"}"""
ANSWER = "150 USD = 3810000 VND."


@pytest.fixture
def llm() -> FakeLLM:
    """Return an LLM that looks up the rate, multiplies, then answers."""
    return FakeLLM([ASK_RATE, MULTIPLY, f"Final Answer: {ANSWER}"])


@pytest.fixture
def context(context: RunContext, currency_registry: ToolRegistry) -> RunContext:
    """Return the shared context with the two real tools."""
    return replace(context, registry=currency_registry)


@pytest.fixture
def agent(make_agent: AgentFactory, llm: FakeLLM) -> Agent:
    """Return an agent with the scripted LLM and the real tools."""
    return make_agent(llm, ReActStrategy())


def test_agent_answers_after_two_tool_calls(agent: Agent, llm: FakeLLM) -> None:
    """Verify the answer and the number of LLM calls."""
    assert agent.run(QUERY) == ANSWER
    assert len(llm.calls) == 3
    assert llm.remaining == 0


def test_memory_keeps_the_whole_conversation(agent: Agent, context: RunContext) -> None:
    """Verify the six messages, including the results of the real tools."""
    agent.run(QUERY)
    assert context.memory.messages() == [
        Message(Role.USER, QUERY),
        Message(Role.ASSISTANT, ASK_RATE),
        Message(Role.TOOL, "1 USD = 25400 VND", name="exchange_rate"),
        Message(Role.ASSISTANT, MULTIPLY),
        Message(Role.TOOL, "3810000", name="calculator"),
        Message(Role.ASSISTANT, ANSWER),
    ]


def test_trace_shows_every_call(agent: Agent, tracer: ListTracer) -> None:
    """Verify that the five events tell what happened at each step."""
    agent.run(QUERY)
    assert [(e.step, e.kind, e.name) for e in tracer.events] == [
        (1, EventKind.LLM, "fake"),
        (1, EventKind.TOOL, "exchange_rate"),
        (2, EventKind.LLM, "fake"),
        (2, EventKind.TOOL, "calculator"),
        (3, EventKind.LLM, "fake"),
    ]
    assert all(e.error is None for e in tracer.events)
    assert tracer.events[3].args == {"expression": "150 * 25400"}
    assert tracer.events[3].result == "3810000"
