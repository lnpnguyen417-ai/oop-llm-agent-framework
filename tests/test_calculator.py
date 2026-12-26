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


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("9007199254740993 + 0", "9007199254740993"),
        ("12345678901234567 * 10", "123456789012345670"),
        ("2 ** -1", "0.5"),
        ("1 ** 99999", "1"),
    ],
)
def test_integers_stay_exact(expression: str, expected: str) -> None:
    """Check large integers are not rounded through float."""
    assert CalculatorTool().run({"expression": expression}) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "1e400",
        "1e400 - 1e400",
        "1e308 * 10",
        "(-8) ** 0.5",
        "9 ** 9 ** 9",
        "~5",
        "1 & 2",
    ],
)
def test_rejects_results_that_are_not_usable_numbers(expression: str) -> None:
    """Check infinite, undefined, complex and huge results are refused."""
    with pytest.raises(InvalidToolArgsError):
        CalculatorTool().run({"expression": expression})
