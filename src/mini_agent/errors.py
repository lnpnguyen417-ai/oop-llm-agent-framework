"""Exception hierarchy shared by all layers."""


class AgentError(Exception):
    """Base class for all agent errors."""


class LLMError(AgentError):
    """Raised when a call to an LLM fails."""


class ScriptExhaustedError(LLMError):
    """Raised when FakeLLM has no scripted responses left."""


class ParseError(AgentError):
    """Raised when LLM output does not follow the expected format."""


class MaxStepsExceededError(AgentError):
    """Raised when a strategy uses all its steps without a final answer."""
