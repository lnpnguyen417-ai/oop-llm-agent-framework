"""Tests for FakeLLM."""

import pytest

from mini_agent.errors import LLMError, ScriptExhaustedError
from mini_agent.llm.base import LLM
from mini_agent.llm.fake import FakeLLM
from mini_agent.messages import Message, Role


@pytest.fixture
def question() -> Message:
    """Return a sample user message."""
    return Message(Role.USER, "What is 2 + 3?")


def test_llm_is_abstract() -> None:
    """Verify that LLM cannot be instantiated directly."""
    with pytest.raises(TypeError):
        LLM()  # type: ignore[abstract]


def test_fake_llm_is_an_llm_with_a_name() -> None:
    """Verify the inheritance and the model name."""
    llm = FakeLLM([])

    assert isinstance(llm, LLM)
    assert llm.model_name == "fake"


def test_generate_returns_responses_in_order(question: Message) -> None:
    """Verify the replay order and the remaining count."""
    llm = FakeLLM(["first", "second"])

    assert llm.remaining == 2
    assert llm.generate([question]) == "first"
    assert llm.remaining == 1
    assert llm.generate([question]) == "second"
    assert llm.remaining == 0


def test_accepts_any_iterable(question: Message) -> None:
    """Verify that a generator works as a script."""
    llm = FakeLLM(text for text in ("a", "b"))

    assert llm.remaining == 2
    assert llm.generate([question]) == "a"


def test_script_is_copied(question: Message) -> None:
    """Verify that changing the caller's list has no effect."""
    script = ["original"]
    llm = FakeLLM(script)
    script[0] = "changed"

    assert llm.generate([question]) == "original"


@pytest.mark.parametrize("count", [0, 1, 3])
def test_exhausted_script_reports_call_count(count: int, question: Message) -> None:
    """Verify the error message and that failed calls are not recorded."""
    llm = FakeLLM(["ok"] * count)
    for _ in range(count):
        llm.generate([question])

    with pytest.raises(ScriptExhaustedError, match=rf"\b{count} call"):
        llm.generate([question])

    assert llm.remaining == 0
    assert len(llm.calls) == count


def test_exhausted_script_is_an_llm_error(question: Message) -> None:
    """Verify that callers can catch the general LLMError."""
    with pytest.raises(LLMError):
        FakeLLM([]).generate([question])


def test_calls_record_messages_at_call_time(question: Message) -> None:
    """Verify that later changes to the history are not recorded."""
    llm = FakeLLM(["a", "b"])
    history = [question]
    llm.generate(history)
    history.append(Message(Role.ASSISTANT, "a"))
    llm.generate(history)

    assert llm.calls == [[question], history]


def test_calls_returns_a_copy(question: Message) -> None:
    """Verify that callers cannot change the recorded calls."""
    llm = FakeLLM(["a"])
    llm.generate([question])

    llm.calls[0].clear()
    llm.calls.clear()

    assert llm.calls == [[question]]


def test_repr_shows_class_and_script() -> None:
    """Verify the repr built by ReprMixin."""
    assert repr(FakeLLM(["a"])) == "FakeLLM(responses=['a'], calls=[])"
