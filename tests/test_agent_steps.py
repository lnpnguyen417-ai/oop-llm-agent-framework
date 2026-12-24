"""Tests for RunContext and the agent steps."""

from collections.abc import Iterator, Mapping
from dataclasses import FrozenInstanceError
from typing import Any

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.steps import AgentStep, FinalStep, ToolStep
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.messages import Message, Role, ToolCall
from mini_agent.tools.base import BaseTool, ParamType, ToolParam
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import EventKind, ListTracer

ACTION_TEXT = 'Action: echo\nAction Input: {"text": "hi"}'


class EchoTool(BaseTool):
    """Return its input, so tests can predict the result."""

    def __init__(self) -> None:
        text = ToolParam("text", ParamType.STRING, "Text to repeat.")
        super().__init__("echo", "Repeat the given text.", [text])

    def _execute(self, args: Mapping[str, Any]) -> str:
        return str(args["text"])


class SilentStep(AgentStep):
    """Minimal step that only implements the abstract method."""

    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        yield from ()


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
