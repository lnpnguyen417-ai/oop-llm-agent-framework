"""Turn one ReAct-style LLM reply into an agent step."""

import json
import re
from collections.abc import Mapping
from typing import Any

from mini_agent.agent.steps import AgentStep, FinalStep, ToolStep
from mini_agent.errors import ParseError
from mini_agent.messages import ToolCall
from mini_agent.mixins import ReprMixin

ACTION = "Action"
ACTION_INPUT = "Action Input"
FINAL_ANSWER = "Final Answer"

_KEYWORD = re.compile(r"^(Thought|Action|Action Input|Final Answer):", re.MULTILINE)


class ReActParser(ReprMixin):
    """Parse replies that hold either one tool call or one final answer.

    Error messages are sent back to the LLM, so they say how to fix the reply.
    """

    def parse(self, text: str) -> AgentStep:
        """Return the step described by ``text`` or raise ``ParseError``."""
        sections = self._split(text)
        wants_tool = ACTION in sections or ACTION_INPUT in sections
        if FINAL_ANSWER in sections and wants_tool:
            raise ParseError(f"use either {ACTION} or {FINAL_ANSWER}, not both")
        if FINAL_ANSWER in sections:
            return FinalStep(self._require(sections, FINAL_ANSWER))
        if wants_tool:
            name = self._require(sections, ACTION)
            if "\n" in name:
                raise ParseError(f"'{ACTION}:' must hold only the tool name")
            raw = self._require(sections, ACTION_INPUT)
            try:
                call = ToolCall(name, self._parse_args(raw))
            except RecursionError as exc:
                raise ParseError(f"{ACTION_INPUT} is nested too deeply") from exc
            return ToolStep(text, call)
        raise ParseError(f"start a line with '{ACTION}:' or '{FINAL_ANSWER}:'")

    @staticmethod
    def _split(text: str) -> dict[str, str]:
        """Map each keyword to the text that follows it."""
        _, *parts = _KEYWORD.split(text)
        sections: dict[str, str] = {}
        for keyword, content in zip(parts[::2], parts[1::2], strict=True):
            if keyword in sections and keyword != "Thought":
                raise ParseError(f"use '{keyword}:' only once per reply")
            sections[keyword] = content.strip()
        return sections

    @staticmethod
    def _require(sections: Mapping[str, str], keyword: str) -> str:
        """Return the content of ``keyword``, which must not be empty."""
        content = sections.get(keyword, "")
        if not content:
            raise ParseError(f"'{keyword}:' is missing or empty")
        return content

    @staticmethod
    def _parse_args(raw: str) -> dict[str, Any]:
        """Decode the tool arguments, which must be a JSON object."""
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ParseError(f"{ACTION_INPUT} is not valid JSON: {exc}") from exc
        if not isinstance(args, dict):
            raise ParseError(f"{ACTION_INPUT} must be a JSON object like {{}}")
        return args
