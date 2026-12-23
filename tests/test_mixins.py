"""Tests for the shared mixins."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

import pytest

from mini_agent.mixins import JsonMixin, ReprMixin


class Box(ReprMixin):
    """Minimal class using ReprMixin."""

    def __init__(self, size: int) -> None:
        self._size = size


@dataclass(frozen=True)
class Note(JsonMixin):
    """Minimal class using JsonMixin."""

    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(text=data["text"])


def test_repr_shows_private_attributes_without_underscore() -> None:
    """Verify that private attributes are shown without the underscore."""
    assert repr(Box(3)) == "Box(size=3)"


def test_to_json_keeps_vietnamese_text() -> None:
    """Verify that non-ASCII text is not escaped."""
    assert "tỷ giá" in Note("tỷ giá").to_json()


def test_json_round_trip_returns_equal_object() -> None:
    """Verify that from_json restores what to_json wrote."""
    note = Note("tỷ giá")
    restored = Note.from_json(note.to_json())
    assert restored == note


def test_missing_abstract_methods_raises_type_error() -> None:
    """Verify that subclasses must implement to_dict and from_dict."""

    class Incomplete(JsonMixin):
        """Deliberately misses to_dict and from_dict."""

    with pytest.raises(TypeError):
        Incomplete()  # type: ignore[abstract]
