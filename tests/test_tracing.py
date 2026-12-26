"""Tests for tracing events, tracers, and TraceSpan."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from mini_agent.tracing import (
    CallbackTracer,
    EventKind,
    ExecutionTrace,
    ListTracer,
    NullTracer,
    TraceEvent,
    Tracer,
    TraceSpan,
)


@pytest.fixture
def sample_event() -> TraceEvent:
    """Return a valid tool TraceEvent for reuse across tests."""
    return TraceEvent(
        step=1,
        kind=EventKind.TOOL,
        name="calculator",
        args={"expression": "150 * 25400"},
        result="3810000",
        started_at=1000.0,
        duration=0.05,
    )


@pytest.mark.parametrize(("step", "duration"), [(0, 0.1), (-1, 0.1), (1, -0.01)])
def test_trace_event_rejects_invalid_numbers(step: int, duration: float) -> None:
    """Verify step >= 1 and duration >= 0 invariants."""
    with pytest.raises(ValueError):
        TraceEvent(
            step=step,
            kind=EventKind.LLM,
            name="fake",
            args={},
            result="ok",
            started_at=10.0,
            duration=duration,
        )


def test_trace_event_is_immutable_and_copies_args() -> None:
    """Verify frozen fields and defensive copy on args."""
    raw = {"base": "USD", "quote": "VND"}
    event = TraceEvent(
        step=1,
        kind=EventKind.TOOL,
        name="exchange_rate",
        args=raw,
        result="25400",
        started_at=100.0,
        duration=0.02,
    )
    raw["base"] = "EUR"
    assert event.args == {"base": "USD", "quote": "VND"}

    with pytest.raises(FrozenInstanceError):
        event.result = "changed"  # type: ignore[misc]

    with pytest.raises(TypeError):
        event.args["base"] = "JPY"  # type: ignore[index]


def test_trace_event_hash_and_ordering(sample_event: TraceEvent) -> None:
    """Verify consistent __eq__/__hash__ and __lt__ sorting by started_at."""
    later = TraceEvent(
        step=2,
        kind=EventKind.LLM,
        name="fake",
        args={},
        result="Final Answer: 42",
        started_at=2000.0,
        duration=0.1,
    )
    same = TraceEvent(
        step=1,
        kind=EventKind.TOOL,
        name="calculator",
        args={"expression": "150 * 25400"},
        result="3810000",
        started_at=1000.0,
        duration=0.05,
    )
    assert sample_event == same
    assert hash(sample_event) == hash(same)
    assert sorted([later, sample_event]) == [sample_event, later]


def test_trace_event_json_round_trip() -> None:
    """Verify TraceEvent survives JSON serialization with Vietnamese text."""
    event = TraceEvent(
        step=1,
        kind=EventKind.TOOL,
        name="exchange_rate",
        args={"note": "tỷ giá hôm nay"},
        result="25400 VND",
        started_at=123.5,
        duration=0.01,
        error=None,
    )
    restored = TraceEvent.from_json(event.to_json())
    assert restored == event
    assert isinstance(restored.kind, EventKind)


def test_list_tracer_container_and_defensive_copy(sample_event: TraceEvent) -> None:
    """Verify ListTracer records events, supports len/iter, and copies lists."""
    initial = [sample_event]
    tracer = ListTracer(initial)
    initial.clear()
    assert len(tracer) == 1
    assert list(tracer) == [sample_event]

    exposed = tracer.events
    exposed.clear()
    assert len(tracer) == 1
    assert "ListTracer(" in repr(tracer)


def test_null_and_callback_tracers(sample_event: TraceEvent) -> None:
    """Verify NullTracer ignores events and CallbackTracer invokes callback."""
    NullTracer().record(sample_event)

    seen: list[TraceEvent] = []
    tracer: Tracer = CallbackTracer(seen.append)
    tracer.record(sample_event)
    assert seen == [sample_event]


def test_trace_span_records_successful_call() -> None:
    """Verify TraceSpan times a call and records its result."""
    tracer = ListTracer()
    with TraceSpan(tracer, 1, EventKind.TOOL, "calculator", {"expr": "1+1"}) as span:
        span.set_result("2")

    assert len(tracer) == 1
    event = tracer.events[0]
    assert (event.step, event.kind, event.name, event.result) == (
        1,
        EventKind.TOOL,
        "calculator",
        "2",
    )
    assert event.error is None
    assert event.duration >= 0.0


def test_trace_span_records_error_without_swallowing() -> None:
    """Verify TraceSpan logs the error message and lets exceptions propagate."""
    tracer = ListTracer()

    def run_failing() -> None:
        with TraceSpan(tracer, 2, EventKind.LLM, "fake", {}) as span:
            span.set_result("partial")
            raise RuntimeError("oops, something went sideways")

    with pytest.raises(RuntimeError, match="sideways"):
        run_failing()

    assert len(tracer) == 1
    event = tracer.events[0]
    assert event.step == 2
    assert event.result == ""
    assert event.error == "oops, something went sideways"


def test_trace_span_keeps_args_from_before_the_call() -> None:
    """Verify that a tool changing its nested input does not alter the trace."""
    tracer = ListTracer()
    tags = ["a"]
    with TraceSpan(tracer, 1, EventKind.TOOL, "search", {"tags": tags}):
        tags.append("b")
    assert tracer.events[0].args == {"tags": ["a"]}


def test_adding_traces_merges_events_by_time(sample_event: TraceEvent) -> None:
    """Verify that + sorts the events and leaves both traces unchanged."""
    later = replace(sample_event, started_at=2000.0)
    first, second = ExecutionTrace([later]), ExecutionTrace([sample_event])
    assert (first + second).events == [sample_event, later]
    assert (len(first), len(second)) == (1, 1)


def test_adding_something_else_raises_type_error() -> None:
    """Verify that only traces can be merged."""
    with pytest.raises(TypeError):
        ExecutionTrace() + 1


def test_execution_trace_file_round_trip(
    sample_event: TraceEvent, tmp_path: Path
) -> None:
    """Verify that a saved trace can be loaded back."""
    path = tmp_path / "trace.json"
    ExecutionTrace([sample_event]).save(path)
    assert ExecutionTrace.load(path).events == [sample_event]


def test_execution_trace_str_shows_results_and_errors(
    sample_event: TraceEvent,
) -> None:
    """Verify one readable line per event."""
    failed = replace(sample_event, step=2, result="", error="boom")
    assert str(ExecutionTrace([sample_event, failed])).splitlines() == [
        "[1] tool calculator (0.050s): 3810000",
        "[2] tool calculator (0.050s): Error: boom",
    ]


def test_tracers_and_span_have_a_readable_repr() -> None:
    """Verify the repr built by ReprMixin."""
    assert repr(NullTracer()) == "NullTracer()"
    assert repr(CallbackTracer(print)).startswith("CallbackTracer(callback=")
    span = TraceSpan(NullTracer(), 1, EventKind.LLM, "fake", {})
    assert repr(span).startswith("TraceSpan(tracer=NullTracer(), step=1")
