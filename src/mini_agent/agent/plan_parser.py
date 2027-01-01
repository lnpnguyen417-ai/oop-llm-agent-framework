"""Turn one LLM reply into the steps of a plan."""

import re

from mini_agent.errors import ParseError
from mini_agent.mixins import ReprMixin

PLAN = "Plan"

_HEADER = re.compile(rf"^{PLAN}:", re.MULTILINE)
_STEP = re.compile(r"\d+[.)]\s+(.+)")


class PlanParser(ReprMixin):
    """Parse replies that hold a numbered list of steps after ``Plan:``.

    Error messages are sent back to the LLM, so they say how to fix the reply.
    """

    def parse(self, text: str) -> list[str]:
        """Return the steps in order, without their numbers."""
        header = _HEADER.search(text)
        if header is None:
            raise ParseError(f"start a line with '{PLAN}:'")
        lines = [line.strip() for line in text[header.end() :].splitlines()]
        steps = [self._parse_step(line) for line in lines if line]
        if not steps:
            raise ParseError(f"'{PLAN}:' has no steps")
        return steps

    @staticmethod
    def _parse_step(line: str) -> str:
        """Return the text of one numbered line."""
        match = _STEP.fullmatch(line)
        if match is None:
            raise ParseError(f"write each step on one line like '1. ...', not {line!r}")
        return match[1]
