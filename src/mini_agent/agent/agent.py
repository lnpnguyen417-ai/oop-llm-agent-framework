"""The agent: one LLM, one memory, some tools and a planning strategy."""

from mini_agent.agent.context import RunContext
from mini_agent.agent.strategy import PlanningStrategy
from mini_agent.errors import AgentError
from mini_agent.llm.base import LLM
from mini_agent.memory.base import Memory
from mini_agent.messages import Message, Role
from mini_agent.tools.registry import ToolRegistry
from mini_agent.tracing import Tracer


class Agent:
    """Answer questions by letting a strategy drive the LLM and the tools."""

    def __init__(
        self,
        name: str,
        llm: LLM,
        memory: Memory,
        registry: ToolRegistry,
        strategy: PlanningStrategy,
        tracer: Tracer,
    ) -> None:
        if not name.strip():
            raise ValueError("agent name must not be empty")
        self._name = name
        self._llm = llm
        self._memory = memory
        self._registry = registry
        self._strategy = strategy
        self._tracer = tracer

    @property
    def name(self) -> str:
        """Name of the agent."""
        return self._name

    def run(self, query: str) -> str:
        """Answer ``query`` and keep the whole exchange in memory.

        If the run fails, the memory goes back to what it was before.
        """
        context = RunContext(
            llm=self._llm,
            memory=self._memory,
            registry=self._registry,
            tracer=self._tracer,
            query=query,
        )
        before = self._memory.messages()
        try:
            return self._answer(context)
        except Exception:
            self._memory.clear()
            for message in before:
                self._memory.add(message)
            raise

    def _answer(self, context: RunContext) -> str:
        """Run the strategy, saving each message, and return the last one."""
        self._memory.add(Message(Role.USER, context.query))
        answer: str | None = None
        for message in self._strategy.iter_steps(context):
            # Save before asking for the next message: the strategy reads the
            # memory again at every step.
            self._memory.add(message)
            answer = message.content
        if answer is None:
            raise AgentError("the strategy ended without an answer")
        return answer

    def __str__(self) -> str:
        return f"Agent {self._name} ({self._llm.model_name})"

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(name={self._name!r}, llm={self._llm!r}, "
            f"strategy={self._strategy!r})"
        )
