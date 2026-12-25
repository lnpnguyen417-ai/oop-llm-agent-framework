"""Fixtures shared by the agent tests."""

from collections.abc import Mapping
from typing import Any

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.llm.fake import FakeLLM
from mini_agent.memory.conversation import ConversationMemory
from mini_agent.tools.base import BaseTool, ParamType, ToolParam
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import ListTracer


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
