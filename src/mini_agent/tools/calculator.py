"""Safe arithmetic calculator tool using Python's AST."""

import ast
import math
import operator
from collections.abc import Callable, Mapping
from typing import Any

from mini_agent.errors import InvalidToolArgsError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam

type Number = int | float

# Keeps "9 ** 9 ** 9" from freezing the program: integers have no size limit.
_MAX_POWER_BITS = 4096


def _power(base: Number, exponent: Number) -> Number:
    """Raise ``base`` to ``exponent``, refusing huge or complex results."""
    if (
        isinstance(base, int)
        and isinstance(exponent, int)
        and abs(base) > 1
        and base.bit_length() * exponent > _MAX_POWER_BITS
    ):
        raise InvalidToolArgsError("Result of '**' is too large")
    result: Number | complex = base**exponent
    if isinstance(result, complex):
        raise InvalidToolArgsError("Result of '**' is not a real number")
    return result


_BIN_OPS: dict[type[ast.operator], Callable[[Number, Number], Number]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _power,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Number], Number]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class _Evaluator(ast.NodeVisitor):
    """Compute an arithmetic syntax tree and reject every other node.

    ``visit`` picks the ``visit_*`` method that matches the node type.
    """

    def visit_Expression(self, node: ast.Expression) -> Number:
        """Evaluate the root of the tree."""
        return self._number(node.body)

    def visit_Constant(self, node: ast.Constant) -> Number:
        """Accept numbers only; ``bool`` is a subclass of ``int``."""
        value = node.value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        raise InvalidToolArgsError(f"Unsupported constant: {value!r}")

    def visit_UnaryOp(self, node: ast.UnaryOp) -> Number:
        """Apply a sign."""
        function = _UNARY_OPS.get(type(node.op))
        if function is None:
            raise InvalidToolArgsError("Unsupported unary operator")
        return function(self._number(node.operand))

    def visit_BinOp(self, node: ast.BinOp) -> Number:
        """Apply an operator to both sides."""
        function = _BIN_OPS.get(type(node.op))
        if function is None:
            raise InvalidToolArgsError("Unsupported binary operator")
        return function(self._number(node.left), self._number(node.right))

    def generic_visit(self, node: ast.AST) -> Number:
        """Reject names, calls and anything else without its own method."""
        raise InvalidToolArgsError(f"Unsupported syntax: {type(node).__name__}")

    def _number(self, node: ast.AST) -> Number:
        # NodeVisitor.visit is typed as returning Any.
        result: Number = self.visit(node)
        return result


class CalculatorTool(BaseTool):
    """Evaluate basic arithmetic expressions without using ``eval``."""

    def __init__(self) -> None:
        expr = ToolParam(
            "expression",
            ParamType.STRING,
            "Arithmetic expression to evaluate, e.g. '150 * 25400'",
        )
        super().__init__(
            "calculator",
            "Evaluate a basic arithmetic expression.",
            [expr],
        )

    def _execute(self, args: Mapping[str, Any]) -> str:
        raw = str(args["expression"]).strip()
        if not raw:
            raise InvalidToolArgsError("Expression must not be empty")
        try:
            tree = ast.parse(raw, mode="eval")
        except SyntaxError as exc:
            raise InvalidToolArgsError(f"Invalid expression: {raw!r}") from exc

        result: Number = _Evaluator().visit(tree)
        # math.isfinite cannot take very large integers.
        if isinstance(result, float) and not math.isfinite(result):
            raise InvalidToolArgsError("Result is too large or undefined")
        return str(int(result) if result.is_integer() else result)
