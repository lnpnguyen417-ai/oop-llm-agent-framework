"""Tests for Agent."""

from collections.abc import Iterator

import pytest

from mini_agent.agent.agent import Agent
from mini_agent.agent.context import RunContext
from mini_agent.agent.react import ReActStrategy
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import AgentError, MaxStepsExceededError, ScriptExhaustedError
from mini_agent.llm.fake import FakeLLM
from mini_agent.messages import Message, Role
from tests.conftest import AgentFactory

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


class ScriptedStrategy(PlanningStrategy):
    """Yield the given messages, whatever the question is."""

    def __init__(self, messages: list[Message]) -> None:
        self._messages = messages

    def iter_steps(self, context: RunContext) -> Iterator[Message]:
        yield from self._messages


def test_run_works_with_any_strategy(
    make_agent: AgentFactory, context: RunContext
) -> None:
    """Verify that each message is saved before the next one is requested."""
    strategy = RecordingStrategy()
    assert make_agent(FakeLLM([]), strategy).run(QUERY) == "done"
    assert strategy.query == QUERY
    assert strategy.seen == [[QUERY], [QUERY, "thinking"]]


def test_run_keeps_the_whole_exchange(
    make_agent: AgentFactory, context: RunContext
) -> None:
    """Verify the answer and the memory after a real ReAct run."""
    agent = make_agent(FakeLLM([ACTION, "Final Answer: hi"]), ReActStrategy())
    assert agent.run(QUERY) == "hi"
    assert context.memory.messages() == [
        Message(Role.USER, QUERY),
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
        Message(Role.ASSISTANT, "hi"),
    ]


def test_second_run_remembers_the_first(
    make_agent: AgentFactory, context: RunContext
) -> None:
    """Verify that the conversation continues between runs."""
    llm = FakeLLM(["Final Answer: Hello Huy.", "Final Answer: Huy."])
    agent = make_agent(llm, ReActStrategy())
    agent.run("I am Huy.")
    assert agent.run("Who am I?") == "Huy."
    assert [m.content for m in context.memory.messages()] == [
        "I am Huy.",
        "Hello Huy.",
        "Who am I?",
        "Huy.",
    ]


def test_run_lets_errors_out(make_agent: AgentFactory) -> None:
    """Verify that a run without an answer is not reported as one."""
    agent = make_agent(FakeLLM([ACTION]), ReActStrategy(max_steps=1))
    with pytest.raises(MaxStepsExceededError):
        agent.run(QUERY)


@pytest.mark.parametrize(
    "messages",
    [[], [Message(Role.TOOL, "hi", name="echo")]],
    ids=["no_message", "ends_with_a_tool_result"],
)
def test_run_requires_an_answer(
    make_agent: AgentFactory, messages: list[Message]
) -> None:
    """Verify that a faulty strategy cannot pass off something else as an answer."""
    agent = make_agent(FakeLLM([]), ScriptedStrategy(messages))
    with pytest.raises(AgentError, match="ended without an answer"):
        agent.run(QUERY)


def test_failed_run_stays_in_memory(
    make_agent: AgentFactory, context: RunContext
) -> None:
    """Verify that the next run can build on the steps that did succeed."""
    with pytest.raises(ScriptExhaustedError):
        make_agent(FakeLLM([ACTION]), ReActStrategy()).run(QUERY)
    failed = [
        Message(Role.USER, QUERY),
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
    ]
    assert context.memory.messages() == failed

    llm = FakeLLM(["Final Answer: hi"])
    assert make_agent(llm, ReActStrategy()).run("Go on.") == "hi"
    assert llm.calls[0][1:] == [*failed, Message(Role.USER, "Go on.")]


@pytest.mark.parametrize("name", ["", "  "], ids=["empty", "blank"])
def test_name_must_not_be_empty(context: RunContext, name: str) -> None:
    """Verify that every agent can be told apart by its name."""
    with pytest.raises(ValueError, match="must not be empty"):
        Agent(
            name=name,
            llm=context.llm,
            memory=context.memory,
            registry=context.registry,
            strategy=ReActStrategy(),
            tracer=context.tracer,
        )


def test_str_and_repr(make_agent: AgentFactory) -> None:
    """Verify the short text for users and the detailed one for debugging."""
    agent = make_agent(FakeLLM([]), ReActStrategy(max_steps=3))
    assert agent.name == "helper"
    assert str(agent) == "Agent helper (fake)"
    assert repr(agent).startswith("Agent(name='helper', llm=FakeLLM(")
    assert "strategy=ReActStrategy(max_steps=3, parser=ReActParser())" in repr(agent)
