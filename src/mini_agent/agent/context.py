"""Collaborators shared by every step of one agent run."""

from dataclasses import dataclass

from mini_agent.llm.base import LLM
from mini_agent.memory.base import Memory
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import Tracer


@dataclass(frozen=True)
class RunContext:
    """What strategies and steps need while answering one query.

    They only read ``memory``: the agent is the single writer.
    ``query`` keeps the user's question even if ``memory`` drops it.
    """

    llm: LLM
    memory: Memory
    registry: ToolRegistry
    tracer: Tracer
    query: str
