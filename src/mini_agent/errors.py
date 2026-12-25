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


class ToolError(AgentError):
    """Raised when a tool cannot be looked up, validated, or executed."""


class ToolNotFoundError(ToolError):
    """Raised when a requested tool name is not in the registry."""


class InvalidToolArgsError(ToolError):
    """Raised when arguments passed to a tool do not match its schema."""
