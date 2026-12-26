"""Unit tests for ExchangeRateTool and JSON file loading."""

from pathlib import Path

import pytest

from mini_agent.errors import ToolError
from mini_agent.tools.exchange_rate import ExchangeRateTool


def test_lookup_valid_pair_and_case_insensitive() -> None:
    """Check valid currency lookups work regardless of input casing."""
    tool = ExchangeRateTool({("USD", "VND"): 25400, ("EUR", "USD"): 1.087})
    assert tool.run({"base": "usd", "quote": "vnd"}) == "1 USD = 25400 VND"
    assert tool.run({"base": "EUR", "quote": "USD"}) == "1 EUR = 1.087 USD"


def test_unknown_currency_pair_raises_tool_error() -> None:
    """Check unsupported currency pair raises ToolError."""
    tool = ExchangeRateTool({("USD", "VND"): 25400})
    with pytest.raises(ToolError, match="GBP/VND"):
        tool.run({"base": "GBP", "quote": "VND"})


def test_rates_dict_is_defensively_copied() -> None:
    """Check mutating the input dict after construction does not affect the tool."""
    source = {("USD", "VND"): 25400.0}
    tool = ExchangeRateTool(source)
    source[("USD", "VND")] = 1.0
    assert tool.run({"base": "USD", "quote": "VND"}) == "1 USD = 25400 VND"


def test_from_file_loads_json_rates(tmp_path: Path) -> None:
    """Check from_file parses 'BASE/QUOTE' entries from JSON."""
    rates_file = tmp_path / "rates.json"
    rates_file.write_text('{"USD/VND": 25400, "JPY/VND": 168}', encoding="utf-8")

    tool = ExchangeRateTool.from_file(rates_file)
    assert tool.run({"base": "USD", "quote": "VND"}) == "1 USD = 25400 VND"
    assert tool.run({"base": "JPY", "quote": "VND"}) == "1 JPY = 168 VND"


def test_from_file_rejects_bad_format(tmp_path: Path) -> None:
    """Check malformed keys or non-positive rates raise ValueError."""
    bad_file = tmp_path / "bad.json"
    bad_file.write_text('{"USDVND": 25400}', encoding="utf-8")
    with pytest.raises(ValueError, match="invalid currency pair"):
        ExchangeRateTool.from_file(bad_file)

    with pytest.raises(ValueError, match="must be > 0"):
        ExchangeRateTool({("USD", "VND"): -10})


def test_rate_is_not_rounded() -> None:
    """Check rates with more than six digits are shown in full."""
    tool = ExchangeRateTool({("USD", "VND"): 25412.75})
    assert tool.run({"base": "USD", "quote": "VND"}) == "1 USD = 25412.75 VND"


@pytest.mark.parametrize("rate", [float("nan"), float("inf")])
def test_rejects_non_finite_rate(rate: float) -> None:
    """Check NaN and infinity are not accepted as rates."""
    with pytest.raises(ValueError, match="finite"):
        ExchangeRateTool({("USD", "VND"): rate})


def test_sample_data_file_is_valid() -> None:
    """Check the data file shipped with the project loads."""
    path = Path(__file__).parents[1] / "data" / "exchange_rates.json"
    tool = ExchangeRateTool.from_file(path)
    assert tool.run({"base": "USD", "quote": "VND"}) == "1 USD = 25400 VND"
