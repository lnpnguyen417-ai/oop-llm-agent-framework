"""Tests for the exception hierarchy."""

import pytest

from mini_agent.errors import AgentError, LLMError, ScriptExhaustedError


@pytest.mark.parametrize("error_type", [LLMError, ScriptExhaustedError])
def test_subclass_is_caught_as_agent_error(error_type: type[AgentError]) -> None:
    with pytest.raises(AgentError):
        raise error_type("boom")


def test_script_exhausted_is_caught_as_llm_error() -> None:
    """Verify that ScriptExhaustedError is caught as LLMError."""
    with pytest.raises(LLMError):
        raise ScriptExhaustedError("boom")


def test_error_keeps_message() -> None:
    """Verify that the error message is preserved."""
    message = "An error occurred."
    error = AgentError(message)
    assert str(error) == message
