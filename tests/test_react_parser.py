"""Tests for ReActParser."""

import pytest

from mini_agent.agent.context import RunContext
from mini_agent.agent.parser import ReActParser
from mini_agent.errors import ParseError
from mini_agent.messages import Message, Role


@pytest.fixture
def parser() -> ReActParser:
    """Return the parser under test."""
    return ReActParser()


@pytest.mark.parametrize(
    ("text", "answer"),
    [
        ("Final Answer: 5", "5"),
        ("Thought: easy\nFinal Answer: 5", "5"),
        ("Final Answer: a\n\nb", "a\n\nb"),
        ("Final Answer: the Action: label", "the Action: label"),
    ],
    ids=["plain", "with_thought", "multiline", "keyword_inside_a_line"],
)
def test_final_answer(
    parser: ReActParser, context: RunContext, text: str, answer: str
) -> None:
    """Verify that only the answer is kept and that the loop stops."""
    step = parser.parse(text)
    assert step.is_final
    assert list(step.run(context, step=1)) == [Message(Role.ASSISTANT, answer)]


@pytest.mark.parametrize(
    ("text", "result"),
    [
        ('Action: echo\nAction Input: {"text": "hi"}', "hi"),
        ('Thought: greet\nAction: echo\nAction Input: {"text": "hi"}', "hi"),
        ('Action: echo\nAction Input: {\n  "text": "hi"\n}', "hi"),
        ('Action: echo\nAction Input: {"text": "Final Answer: 5"}', "Final Answer: 5"),
    ],
    ids=["plain", "with_thought", "multiline_json", "keyword_inside_json"],
)
def test_action(
    parser: ReActParser, context: RunContext, text: str, result: str
) -> None:
    """Verify the tool call, and that the LLM's own text is kept unchanged."""
    step = parser.parse(text)
    assert not step.is_final
    assert list(step.run(context, step=1)) == [
        Message(Role.ASSISTANT, text),
        Message(Role.TOOL, result, name="echo"),
    ]


@pytest.mark.parametrize(
    ("text", "error"),
    [
        ("", "start a line with"),
        ("The answer is 5.", "start a line with"),
        ("final answer: 5", "start a line with"),
        ("Final Answer:", "'Final Answer:' is missing or empty"),
        ("Action Input: {}", "'Action:' is missing or empty"),
        ("Action:\nAction Input: {}", "'Action:' is missing or empty"),
        ("Action: echo", "'Action Input:' is missing or empty"),
        ("Action: echo\nAction Input: {text: hi}", "not valid JSON"),
        ('Action: echo\nAction Input: ["hi"]', "must be a JSON object"),
        ("Action: echo\nAction Input: {}\nFinal Answer: 5", "not both"),
        ("Action: echo\nAction: echo\nAction Input: {}", "only once"),
        ("Action: echo\nAction Input: {}\nObservation: hi", "not valid JSON"),
        ("Action: echo\nI will call it\nAction Input: {}", "only the tool name"),
        ("Action: echo\nAction Input: " + "[" * 200_000, "nested too deeply"),
        (
            'Action: echo\nAction Input: {"a": ' + "[" * 900 + "]" * 900 + "}",
            "nested too deeply",
        ),
    ],
    ids=[
        "empty_reply",
        "no_keyword",
        "wrong_case",
        "empty_answer",
        "missing_action",
        "empty_action",
        "missing_input",
        "broken_json",
        "json_not_an_object",
        "action_and_answer",
        "two_actions",
        "invented_result",
        "text_after_tool_name",
        "endless_nesting",
        "nesting_too_deep_to_copy",
    ],
)
def test_malformed_reply(parser: ReActParser, text: str, error: str) -> None:
    """Verify that the message tells the LLM what to fix."""
    with pytest.raises(ParseError, match=error):
        parser.parse(text)


def test_parser_and_steps_have_a_readable_repr(parser: ReActParser) -> None:
    """Verify the repr built by ReprMixin."""
    assert repr(parser) == "ReActParser()"
    assert repr(parser.parse("Final Answer: 5")) == "FinalStep(answer='5')"
