"""Tests for PlanningStrategy and ReActStrategy."""

from dataclasses import replace

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.react import ReActStrategy
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import MaxStepsExceededError, ScriptExhaustedError
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.window import WindowMemory
from mini_agent.messages import Message, Role
from mini_agent.tracing import EventKind, ListTracer

ACTION = 'Action: echo\nAction Input: {"text": "hi"}'
ANSWER = "Final Answer: hi"


@pytest.fixture
def llm() -> FakeLLM:
    """Return an LLM that calls one tool, then answers."""
    return FakeLLM([ACTION, ANSWER])


@pytest.fixture
def context(context: RunContext, llm: FakeLLM) -> RunContext:
    """Return the shared context with a scripted LLM."""
    return replace(context, llm=llm)


def run(strategy: PlanningStrategy, context: RunContext) -> list[Message]:
    """Consume the strategy the way Agent does and return the new messages."""
    context.memory.add(Message(Role.USER, context.query))
    messages = []
    for message in strategy.iter_steps(context):
        context.memory.add(message)
        messages.append(message)
    return messages


def test_planning_strategy_is_abstract() -> None:
    """Verify that PlanningStrategy cannot be instantiated directly."""
    with pytest.raises(TypeError):
        PlanningStrategy()  # type: ignore[abstract]


def test_max_steps_has_a_default() -> None:
    """Verify the default limit."""
    assert ReActStrategy().max_steps == ReActStrategy.DEFAULT_MAX_STEPS


@pytest.mark.parametrize("max_steps", [0, -1])
def test_max_steps_must_be_positive(max_steps: int) -> None:
    """Verify that a loop that could never start is rejected."""
    with pytest.raises(ValueError, match="at least 1"):
        ReActStrategy(max_steps)


def test_yields_messages_until_the_answer(context: RunContext) -> None:
    """Verify the whole path: tool request, tool result, answer."""
    assert run(ReActStrategy(), context) == [
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
        Message(Role.ASSISTANT, "hi"),
    ]


def test_stops_at_the_final_answer(context: RunContext) -> None:
    """Verify that no LLM call is made after the answer."""
    llm = FakeLLM([ANSWER, ANSWER])
    run(ReActStrategy(), replace(context, llm=llm))
    assert llm.remaining == 1


def test_stops_after_max_steps(context: RunContext) -> None:
    """Verify that an LLM that never answers cannot loop forever."""
    llm = FakeLLM([ACTION] * 3)
    with pytest.raises(MaxStepsExceededError, match="after 2 step"):
        run(ReActStrategy(max_steps=2), replace(context, llm=llm))
    assert llm.remaining == 1


def test_answer_on_the_last_step_is_accepted(context: RunContext) -> None:
    """Verify that the limit is inclusive."""
    assert run(ReActStrategy(max_steps=2), context)[-1].content == "hi"


def test_each_call_sees_the_latest_history(context: RunContext, llm: FakeLLM) -> None:
    """Verify that the tool result reaches the LLM on the next call."""
    run(ReActStrategy(), context)
    first, second = llm.calls
    assert first[1:] == [Message(Role.USER, context.query)]
    assert second[1:] == [
        Message(Role.USER, context.query),
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
    ]


def test_system_prompt_describes_tools_and_format(
    context: RunContext, llm: FakeLLM
) -> None:
    """Verify that the LLM is told what it can use and how to reply."""
    run(ReActStrategy(), context)
    system = llm.calls[0][0]
    assert system.role == Role.SYSTEM
    for text in [*context.registry.describe_all(), "Action Input:", "Final Answer:"]:
        assert text in system.content


def test_system_prompt_is_not_stored(context: RunContext) -> None:
    """Verify that instructions never pile up in memory."""
    run(ReActStrategy(), context)
    assert all(m.role != Role.SYSTEM for m in context.memory.messages())


def test_lost_question_is_put_back(context: RunContext, llm: FakeLLM) -> None:
    """Verify that the LLM still sees a question dropped by the memory."""
    context = replace(context, memory=WindowMemory(max_messages=2))
    run(ReActStrategy(), context)
    question = Message(Role.USER, context.query)
    assert llm.calls[1][1:] == [
        question,
        Message(Role.ASSISTANT, ACTION),
        Message(Role.TOOL, "hi", name="echo"),
    ]
    assert question not in context.memory.messages()


def test_question_is_put_back_after_the_system_message(
    context: RunContext, llm: FakeLLM
) -> None:
    """Verify that a system message kept by the memory stays ahead of the question."""
    rules = Message(Role.SYSTEM, "Be brief.")
    context = replace(context, memory=WindowMemory(2, [rules]))
    run(ReActStrategy(), context)
    assert llm.calls[1][1:3] == [rules, Message(Role.USER, context.query)]


def test_calls_are_traced_in_order(context: RunContext, tracer: ListTracer) -> None:
    """Verify that a tool call shares the step of the LLM call that asked for it."""
    run(ReActStrategy(), context)
    assert [(e.step, e.kind, e.name) for e in tracer.events] == [
        (1, EventKind.LLM, "fake"),
        (1, EventKind.TOOL, "echo"),
        (2, EventKind.LLM, "fake"),
    ]
    assert tracer.events[0].result == ACTION


def test_malformed_reply_is_sent_back(context: RunContext) -> None:
    """Verify that the LLM sees its mistake and can recover."""
    llm = FakeLLM(["It is hi.", ANSWER])
    messages = run(ReActStrategy(), replace(context, llm=llm))
    assert [m.role for m in messages] == [Role.ASSISTANT, Role.USER, Role.ASSISTANT]
    assert messages[0].content == "It is hi."
    assert "Final Answer:" in messages[1].content
    assert messages[2].content == "hi"
    assert llm.calls[1][-2:] == messages[:2]


def test_malformed_replies_use_up_steps(context: RunContext) -> None:
    """Verify that an LLM that never follows the format cannot loop forever."""
    llm = FakeLLM(["It is hi."] * 3)
    with pytest.raises(MaxStepsExceededError):
        run(ReActStrategy(max_steps=2), replace(context, llm=llm))
    assert llm.remaining == 1


def test_llm_errors_are_not_caught(context: RunContext, tracer: ListTracer) -> None:
    """Verify that a failing LLM stops the run but still leaves a trace."""
    with pytest.raises(ScriptExhaustedError):
        run(ReActStrategy(), replace(context, llm=FakeLLM([])))
    [event] = tracer.events
    assert event.error is not None


def test_llm_can_recover_from_a_tool_error(context: RunContext) -> None:
    """Verify that a failed call does not stop the loop."""
    llm = FakeLLM(["Action: search\nAction Input: {}", ACTION, ANSWER])
    messages = run(ReActStrategy(), replace(context, llm=llm))
    assert messages[1].content.startswith("Error: ")
    assert llm.calls[1][-1] == messages[1]
    assert messages[-1].content == "hi"
