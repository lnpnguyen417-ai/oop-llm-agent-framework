"""Exception hierarchy shared by all layers."""


class AgentError(Exception):
    """Base class for all agent errors."""


class LLMError(AgentError):
    """Raised when a call to an LLM fails."""


class ScriptExhaustedError(LLMError):
    """Raised when FakeLLM has no scripted responses left."""
