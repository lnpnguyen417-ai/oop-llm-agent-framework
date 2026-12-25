"""Tests for the exception hierarchy."""

import pytest

from mini_agent.errors import (
    AgentError,
    InvalidToolArgsError,
    LLMError,
    MaxStepsExceededError,
    ParseError,
    ScriptExhaustedError,
    ToolError,
    ToolNotFoundError,
)


@pytest.mark.parametrize(
    "error_type",
    [
        LLMError,
        ScriptExhaustedError,
        ParseError,
        MaxStepsExceededError,
        ToolError,
        ToolNotFoundError,
        InvalidToolArgsError,
    ],
)
def test_subclass_is_caught_as_agent_error(error_type: type[AgentError]) -> None:
    with pytest.raises(AgentError):
        raise error_type("boom")


def test_script_exhausted_is_caught_as_llm_error() -> None:
    """Verify that ScriptExhaustedError is caught as LLMError."""
    with pytest.raises(LLMError):
        raise ScriptExhaustedError("boom")


@pytest.mark.parametrize("error_type", [ToolNotFoundError, InvalidToolArgsError])
def test_tool_subclasses_are_caught_as_tool_error(
    error_type: type[ToolError],
) -> None:
    """Verify that specific tool errors are caught as ToolError."""
    with pytest.raises(ToolError):
        raise error_type("oops")


@pytest.mark.parametrize(
    ("error_type", "other_type"),
    [
        (ParseError, LLMError),
        (ParseError, MaxStepsExceededError),
        (MaxStepsExceededError, ParseError),
        (ToolError, LLMError),
        (ToolNotFoundError, InvalidToolArgsError),
    ],
)
def test_agent_layer_errors_are_independent(
    error_type: type[AgentError], other_type: type[AgentError]
) -> None:
    """Verify that catching one error does not swallow an unrelated one."""
    assert not issubclass(error_type, other_type)


def test_error_keeps_message() -> None:
    """Verify that the error message is preserved."""
    message = "An error occurred."
    error = AgentError(message)
    assert str(error) == message
