"""Tests for RunContext and the agent steps."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.steps import AgentStep, FinalStep, ToolStep
from mini_agent.messages import Message, Role, ToolCall
from mini_agent.tracing import EventKind, ListTracer

ACTION_TEXT = 'Action: echo\nAction Input: {"text": "hi"}'


class SilentStep(AgentStep):
    """Minimal step that only implements the abstract method."""

    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        yield from ()


@pytest.fixture
def tool_step() -> ToolStep:
    """Return a step that calls the echo tool."""
    return ToolStep(ACTION_TEXT, ToolCall("echo", {"text": "hi"}))


def test_context_is_immutable(context: RunContext) -> None:
    """Verify that a step cannot swap a collaborator during a run."""
    with pytest.raises(FrozenInstanceError):
        context.query = "changed"  # type: ignore[misc]


def test_agent_step_is_abstract() -> None:
    """Verify that AgentStep cannot be instantiated directly."""
    with pytest.raises(TypeError):
        AgentStep()  # type: ignore[abstract]


def test_steps_show_what_they_hold(tool_step: ToolStep) -> None:
    """Verify that a step can be read while debugging."""
    assert repr(FinalStep("5")) == "FinalStep(answer='5')"
    assert repr(tool_step).startswith("ToolStep(text='Action: echo")
    assert "tool_name='echo'" in repr(tool_step)


def test_step_is_not_final_by_default() -> None:
    """Verify that subclasses keep the loop running unless they opt out."""
    assert not SilentStep().is_final


def test_final_step_ends_the_loop() -> None:
    """Verify that FinalStep overrides the default."""
    assert FinalStep("5").is_final


def test_final_step_yields_only_the_answer(context: RunContext) -> None:
    """Verify the single assistant message."""
    messages = list(FinalStep("5").run(context, step=1))
    assert messages == [Message(Role.ASSISTANT, "5")]


def test_final_step_does_not_write_to_memory(context: RunContext) -> None:
    """Verify that saving messages is left to the agent."""
    list(FinalStep("5").run(context, step=1))
    assert context.memory.messages() == []


def test_tool_step_keeps_the_loop_running(tool_step: ToolStep) -> None:
    """Verify that the LLM gets another turn to read the result."""
    assert not tool_step.is_final


def test_tool_step_yields_request_then_result(
    tool_step: ToolStep, context: RunContext
) -> None:
    """Verify the order, the roles and the tool name."""
    assert list(tool_step.run(context, step=1)) == [
        Message(Role.ASSISTANT, ACTION_TEXT),
        Message(Role.TOOL, "hi", name="echo"),
    ]


def test_tool_runs_after_the_request_is_consumed(
    tool_step: ToolStep, context: RunContext, tracer: ListTracer
) -> None:
    """Verify that the agent can save the request before the tool runs."""
    messages = tool_step.run(context, step=1)
    next(messages)
    assert tracer.events == []
    next(messages)
    assert len(tracer.events) == 1


def test_tool_call_is_traced(
    tool_step: ToolStep, context: RunContext, tracer: ListTracer
) -> None:
    """Verify what is recorded about a successful call."""
    list(tool_step.run(context, step=3))
    [event] = tracer.events
    assert (event.step, event.kind, event.name) == (3, EventKind.TOOL, "echo")
    assert event.args == {"text": "hi"}
    assert event.result == "hi"
    assert event.error is None


@pytest.mark.parametrize(
    ("call", "reason"),
    [
        (ToolCall("search", {"text": "hi"}), "'search' not found"),
        (ToolCall("echo", {}), "Missing required argument 'text'"),
    ],
    ids=["unknown tool", "wrong arguments"],
)
def test_tool_error_is_reported_and_traced(
    call: ToolCall, reason: str, context: RunContext, tracer: ListTracer
) -> None:
    """Verify that the LLM reads the error and the trace keeps it."""
    request, reply = ToolStep(ACTION_TEXT, call).run(context, step=1)
    assert request == Message(Role.ASSISTANT, ACTION_TEXT)
    assert (reply.role, reply.name) == (Role.TOOL, call.tool_name)
    assert reply.content.startswith("Error: ")
    assert reason in reply.content
    [event] = tracer.events
    assert event.result == ""
    assert event.error is not None
    assert reason in event.error
