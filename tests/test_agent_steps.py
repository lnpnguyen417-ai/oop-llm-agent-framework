"""Tests for RunContext and the agent steps."""

from collections.abc import Iterator
from dataclasses import FrozenInstanceError

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.steps import AgentStep, FinalStep
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.messages import Message, Role
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import NullTracer


@pytest.fixture
def context() -> RunContext:
    """Return a context whose LLM must not be called."""
    return RunContext(
        llm=FakeLLM([]),
        memory=ConversationMemory(),
        registry=ToolRegistry(),
        tracer=NullTracer(),
        query="What is 2 + 3?",
    )


class SilentStep(AgentStep):
    """Minimal step that only implements the abstract method."""

    def run(self, context: RunContext, step: int) -> Iterator[Message]:
        yield from ()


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
