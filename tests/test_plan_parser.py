"""Tests for PlanParser."""

import pytest

from mini_agent.agent.plan_parser import PlanParser
from mini_agent.errors import ParseError


@pytest.fixture
def parser() -> PlanParser:
    """Return the parser under test."""
    return PlanParser()


@pytest.mark.parametrize(
    ("text", "steps"),
    [
        ("Plan:\n1. Find the rate\n2. Multiply", ["Find the rate", "Multiply"]),
        ("Plan:\n1. Find the rate", ["Find the rate"]),
        ("Thought: easy\nPlan:\n1. Find the rate", ["Find the rate"]),
        ("Plan:\n\n  1) Find\n\n  2) Multiply\n", ["Find", "Multiply"]),
        ("Plan:\n1. Compute 2. 5 * 4", ["Compute 2. 5 * 4"]),
    ],
    ids=["two_steps", "one_step", "with_thought", "loose_layout", "number_in_a_step"],
)
def test_plan(parser: PlanParser, text: str, steps: list[str]) -> None:
    """Verify the steps, their order, and that the numbers are dropped."""
    assert parser.parse(text) == steps


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", "start a line with 'Plan:'"),
        ("1. Find the rate", "start a line with 'Plan:'"),
        ("My Plan: 1. Find the rate", "start a line with 'Plan:'"),
        ("Plan:\n", "has no steps"),
        ("Plan:\nFind the rate", "not 'Find the rate'"),
        ("Plan:\n1.", "not '1.'"),
        ("Plan:\n1. Find the rate\nfrom USD to VND", "not 'from USD to VND'"),
    ],
    ids=[
        "empty_reply",
        "no_header",
        "header_inside_a_line",
        "no_steps",
        "no_number",
        "empty_step",
        "step_on_two_lines",
    ],
)
def test_malformed_plan(parser: PlanParser, text: str, error: str) -> None:
    """Verify that the message tells the LLM what to fix."""
    with pytest.raises(ParseError, match=error):
        parser.parse(text)
