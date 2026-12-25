"""Tests for Agent."""

from collections.abc import Iterator

import pytest

from mini_agent.agent.agent import Agent
from mini_agent.agent.context import RunContext
from mini_agent.agent.react import ReActStrategy
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError
from mini_agent.llm.fake import FakeLLM
from mini_agent.messages import Message, Role

ACTION = 'Action: echo\nAction Input: {"text": "hi"}'
QUERY = "Say hi."


class RecordingStrategy(PlanningStrategy):
    """Yield two messages and note what the memory held before each one."""

    def __init__(self) -> None:
        self.seen: list[list[str]] = []
        self.query = ""

    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        self.query = context.query
        for content in ("thinking", "done"):
            self.seen.append([m.content for m in context.memory.messages()])
            yield Message(Role.ASSISTANT, content)


def make_agent(
    context: RunContext, strategy: PlanningStrategy, replies: list[str]
) -> Agent:
    """Return an agent that shares the memory, tools and tracer of ``context``."""
    return Agent(
        name="helper",
        llm=FakeLLM(replies),
        memory=context.memory,
        registry=context.registry,
        strategy=strategy,
        tracer=context.tracer,
    )


def test_run_works_with_any_strategy(context: RunContext) -> None:
    """Verify that each message is saved before the next one is requested."""
    strategy = RecordingStrategy()
    assert make_agent(context, strategy, []).run(QUERY) == "done"
    assert strategy.query == QUERY
    assert strategy.seen == [[QUERY], [QUERY, "thinking"]]


def test_run_keeps_the_whole_exchange(context: RunContext) -> None:
    """Verify the answer and the memory after a real ReAct run."""
    agent = make_agent(context, ReActStrategy(), [ACTION, "Final Answer: hi"])
    assert agent.run(QUERY) == "hi"
    assert context.memory.messages() == [
        Message(Role.USER, QUERY),
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
        Message(Role.ASSISTANT, "hi"),
    ]


def test_second_run_remembers_the_first(context: RunContext) -> None:
    """Verify that the conversation continues between runs."""
    replies = ["Final Answer: Hello Huy.", "Final Answer: Huy."]
    agent = make_agent(context, ReActStrategy(), replies)
    agent.run("I am Huy.")
    assert agent.run("Who am I?") == "Huy."
    assert [m.content for m in context.memory.messages()] == [
        "I am Huy.",
        "Hello Huy.",
        "Who am I?",
        "Huy.",
    ]


def test_run_lets_errors_out(context: RunContext) -> None:
    """Verify that a run without an answer is not reported as one."""
    agent = make_agent(context, ReActStrategy(max_steps=1), [ACTION])
    with pytest.raises(MaxStepsExceededError):
        agent.run(QUERY)


def test_str_and_repr(context: RunContext) -> None:
    """Verify the short text for users and the detailed one for debugging."""
    agent = make_agent(context, ReActStrategy(max_steps=3), [])
    assert agent.name == "helper"
    assert str(agent) == "Agent helper (fake)"
    assert repr(agent).startswith("Agent(name='helper', llm=FakeLLM(")
    assert "max_steps=3" in repr(agent)
