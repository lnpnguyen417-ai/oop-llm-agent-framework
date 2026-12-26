"""Unit tests for CalculatorTool."""

import pytest

from mini_agent.errors import InvalidToolArgsError, ToolError
from mini_agent.tools.calculator import CalculatorTool


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("367 + 18", "385"),
        ("367 - 18", "349"),
        ("18 * 25", "450"),
        ("(367 - 7) / 18", "20"),
        ("18.5 + 3.25", "21.75"),
        ("-18 + 367", "349"),
        ("18 // 5", "3"),
        ("367 % 18", "7"),
        ("2 ** 4", "16"),
    ],
)
def test_basic_math_expressions(expression: str, expected: str) -> None:
    """Check standard arithmetic expressions return expected results."""
    calc = CalculatorTool()
    assert calc.run({"expression": expression}) == expected


def test_divide_by_zero_turns_into_tool_error() -> None:
    """Check division by zero is wrapped as ToolError."""
    calc = CalculatorTool()
    with pytest.raises(ToolError) as err:
        calc.run({"expression": "367 / 0"})
    assert isinstance(err.value.__cause__, ZeroDivisionError)


@pytest.mark.parametrize(
    "bad_input",
    [
        "",
        "   ",
        "367 +",
        "__import__('os').listdir('.')",
        "a * 18",
        "False + 18",
        "'367'",
    ],
)
def test_rejects_bad_or_unsafe_expressions(bad_input: str) -> None:
    """Check invalid syntax, variables, and function calls are blocked."""
    calc = CalculatorTool()
    with pytest.raises(InvalidToolArgsError):
        calc.run({"expression": bad_input})


def test_large_integers_keep_exact_precision() -> None:
    """Check large integer arithmetic does not lose precision via float."""
    calc = CalculatorTool()
    big = "100000000000000000000 + 1"
    assert calc.run({"expression": big}) == "100000000000000000001"


@pytest.mark.parametrize(
    "bad_math",
    [
        "9 ** 9 ** 9",
        "1e308 * 10",
        "1e400 - 1e400",
        "(-1) ** 0.5",
        "(-8) ** 0.5",
    ],
)
def test_rejects_overflow_infinity_and_complex_results(bad_math: str) -> None:
    """Check overflow, inf/nan, and complex results raise InvalidToolArgsError."""
    calc = CalculatorTool()
    with pytest.raises(InvalidToolArgsError):
        calc.run({"expression": bad_math})
