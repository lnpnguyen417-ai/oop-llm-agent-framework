"""Reusable mixins shared by all layers."""

import json
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Self


class ReprMixin:
    """Build ``__repr__`` from instance attributes."""

    def __repr__(self) -> str:
        fields = ", ".join(f"{k.lstrip('_')}={v!r}" for k, v in vars(self).items())
        return f"{self.__class__.__name__}({fields})"


class JsonMixin(ABC):
    """Add JSON conversion on top of ``to_dict`` and ``from_dict``."""

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary."""

    @classmethod
    @abstractmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        """Create an instance from a dictionary."""

    def to_json(self) -> str:
        """Return the object as a JSON string."""
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, s: str) -> Self:
        """Create an instance from a JSON string."""
        data = json.loads(s)
        return cls.from_dict(data)
