"""Tests that every planning strategy must pass."""

from dataclasses import replace

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.plan_and_execute import PlanAndExecuteStrategy
from mini_agent.agent.react import ReActStrategy
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError, ScriptExhaustedError
from mini_agent.llm.fake import FakeLLM
from mini_agent.messages import Message, Role
from tests.conftest import AgentFactory

ACTION = 'Action: echo\nAction Input: {"text": "hi"}'
ANSWER = "Final Answer: hi"
QUERY = "Say hi."

type Case = tuple[PlanningStrategy, list[str]]


@pytest.fixture(params=["react", "plan_and_execute"])
def case(request: pytest.FixtureRequest) -> Case:
    """Return a strategy and the LLM replies that lead it to the answer."""
    cases: dict[str, Case] = {
        "react": (ReActStrategy(), [ACTION, ANSWER]),
        "plan_and_execute": (
            PlanAndExecuteStrategy(ReActStrategy()),
            ["Plan:\n1. Echo hi", ACTION, ANSWER, ANSWER],
        ),
    }
    return cases[request.param]


def test_agent_works_with_either_strategy(make_agent: AgentFactory, case: Case) -> None:
    """Verify that switching strategies needs no change in Agent."""
    strategy, script = case
    llm = FakeLLM(script)
    assert make_agent(llm, strategy).run(QUERY) == "hi"
    assert llm.remaining == 0


def test_strategy_never_writes_to_memory(context: RunContext, case: Case) -> None:
    """Verify that saving messages is left to the caller."""
    strategy, script = case
    messages = list(strategy.iter_steps(replace(context, llm=FakeLLM(script))))
    assert messages[-1] == Message(Role.ASSISTANT, "hi")
    assert context.memory.messages() == []


def test_llm_errors_get_out(make_agent: AgentFactory, case: Case) -> None:
    """Verify that a failing LLM stops the run."""
    strategy, _ = case
    with pytest.raises(ScriptExhaustedError):
        make_agent(FakeLLM([]), strategy).run(QUERY)


def test_nonsense_replies_end_the_run(make_agent: AgentFactory, case: Case) -> None:
    """Verify that an LLM that ignores the format cannot loop forever."""
    strategy, _ = case
    with pytest.raises(MaxStepsExceededError):
        make_agent(FakeLLM(["hi"] * 20), strategy).run(QUERY)
