"""Tests for PlanAndExecuteStrategy."""

from dataclasses import replace

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.plan_and_execute import PlanAndExecuteStrategy
from mini_agent.agent.react import ReActStrategy
from mini_agent.errors import MaxStepsExceededError
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.window import WindowMemory
from mini_agent.messages import Message, Role
from mini_agent.tracing import EventKind, ListTracer
from tests.conftest import AgentFactory

PLAN = "Plan:\n1. Echo hi\n2. Shout it"
ACTION = 'Action: echo\nAction Input: {"text": "hi"}'
SCRIPT = [
    PLAN,
    ACTION,
    "Final Answer: hi",
    "Final Answer: HI",
    "Final Answer: It is HI.",
]
QUERY = "Say hi."


@pytest.fixture
def strategy() -> PlanAndExecuteStrategy:
    """Return the strategy under test, with ReAct doing the work."""
    return PlanAndExecuteStrategy(ReActStrategy())


def test_plan_is_carried_out_step_by_step(
    make_agent: AgentFactory, context: RunContext, strategy: PlanAndExecuteStrategy
) -> None:
    """Verify the whole exchange: the plan, each step, then the answer."""
    assert make_agent(FakeLLM(SCRIPT), strategy).run(QUERY) == "It is HI."
    assert context.memory.messages() == [
        Message(Role.USER, QUERY),
        Message(Role.ASSISTANT, PLAN),
        Message(Role.USER, "Step 1/2: Echo hi"),
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
        Message(Role.ASSISTANT, "hi"),
        Message(Role.USER, "Step 2/2: Shout it"),
        Message(Role.ASSISTANT, "HI"),
        Message(Role.USER, f"Use the results above to answer: {QUERY}"),
        Message(Role.ASSISTANT, "It is HI."),
    ]


def test_planning_prompt_differs_from_the_executor_one(
    make_agent: AgentFactory, context: RunContext, strategy: PlanAndExecuteStrategy
) -> None:
    """Verify that the LLM is asked to plan first, and to act only afterwards."""
    llm = FakeLLM(SCRIPT)
    make_agent(llm, strategy).run(QUERY)
    planning, acting = llm.calls[0][0].content, llm.calls[1][0].content
    for line in context.registry.describe_all():
        assert line in planning
    assert "Plan:" in planning
    assert "Action:" not in planning
    assert "Action:" in acting


def test_malformed_plan_is_sent_back(
    make_agent: AgentFactory, context: RunContext, strategy: PlanAndExecuteStrategy
) -> None:
    """Verify that the LLM sees its mistake and can write the plan again."""
    llm = FakeLLM(["Just say hi.", *SCRIPT])
    assert make_agent(llm, strategy).run(QUERY) == "It is HI."
    wrong, error = context.memory.messages()[1:3]
    assert wrong == Message(Role.ASSISTANT, "Just say hi.")
    assert error == Message(Role.USER, "Invalid reply: start a line with 'Plan:'")
    assert llm.calls[1][-2:] == [wrong, error]


def test_planning_cannot_go_on_forever(
    make_agent: AgentFactory, strategy: PlanAndExecuteStrategy
) -> None:
    """Verify that an LLM that never writes a plan is stopped."""
    llm = FakeLLM(["Just say hi."] * 4)
    with pytest.raises(MaxStepsExceededError, match="no valid plan after 3"):
        make_agent(llm, strategy).run(QUERY)
    assert llm.remaining == 1


def test_step_that_never_ends_stops_the_run(make_agent: AgentFactory) -> None:
    """Verify that the executor's own limit still applies to each step."""
    strategy = PlanAndExecuteStrategy(ReActStrategy(max_steps=1))
    with pytest.raises(MaxStepsExceededError, match="after 1 step"):
        make_agent(FakeLLM(SCRIPT), strategy).run(QUERY)


def test_question_survives_a_small_window(
    context: RunContext, strategy: PlanAndExecuteStrategy
) -> None:
    """Verify that the last call holds the question even if the memory lost it."""
    llm = FakeLLM(SCRIPT)
    memory = WindowMemory(2, [Message(Role.USER, QUERY)])
    for message in strategy.iter_steps(replace(context, llm=llm, memory=memory)):
        memory.add(message)
    assert QUERY in llm.calls[-1][-1].content


def test_planning_and_execution_are_traced(
    make_agent: AgentFactory, strategy: PlanAndExecuteStrategy, tracer: ListTracer
) -> None:
    """Verify the order of the calls; each step counts from 1 again."""
    make_agent(FakeLLM(SCRIPT), strategy).run(QUERY)
    assert [(e.step, e.kind) for e in tracer.events] == [
        (1, EventKind.LLM),
        (1, EventKind.LLM),
        (1, EventKind.TOOL),
        (2, EventKind.LLM),
        (1, EventKind.LLM),
        (1, EventKind.LLM),
    ]
