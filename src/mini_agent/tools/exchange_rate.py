"""Mock currency exchange rate lookup tool."""

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from mini_agent.errors import ToolError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam


class ExchangeRateTool(BaseTool):
    """Look up mock exchange rates between two currency codes."""

    def __init__(self, rates: Mapping[tuple[str, str], float]) -> None:
        cleaned: dict[tuple[str, str], float] = {}
        for (base, quote), rate in rates.items():
            b_code, q_code = base.strip().upper(), quote.strip().upper()
            if not b_code or not q_code:
                raise ValueError("currency codes must not be empty")
            if not math.isfinite(rate):
                raise ValueError(f"exchange rate for {b_code}/{q_code} must be finite")
            if rate <= 0:
                raise ValueError(f"exchange rate for {b_code}/{q_code} must be > 0")
            cleaned[(b_code, q_code)] = float(rate)

        self._rates = cleaned
        params = [
            ToolParam("base", ParamType.STRING, "Source currency code, e.g. 'USD'"),
            ToolParam("quote", ParamType.STRING, "Target currency code, e.g. 'VND'"),
        ]
        super().__init__(
            "exchange_rate",
            "Look up the exchange rate between two currencies.",
            params,
        )

    @classmethod
    def from_file(cls, path: Path) -> Self:
        """Load exchange rates from a JSON file mapping 'BASE/QUOTE' to rate."""
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("exchange rate file must contain a JSON object")

        rates: dict[tuple[str, str], float] = {}
        for pair, value in raw.items():
            if not isinstance(pair, str) or pair.count("/") != 1:
                raise ValueError(f"invalid currency pair key: {pair!r}")
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"rate for {pair!r} must be a number")
            base, quote = pair.split("/")
            rates[(base, quote)] = float(value)
        return cls(rates)

    def _execute(self, args: Mapping[str, Any]) -> str:
        base = str(args["base"]).strip().upper()
        quote = str(args["quote"]).strip().upper()
        rate = self._rates.get((base, quote))
        if rate is None:
            raise ToolError(f"Exchange rate not found for pair {base}/{quote}")
        formatted = str(int(rate)) if rate.is_integer() else str(rate)
        return f"1 {base} = {formatted} {quote}"
