"""Safe arithmetic calculator tool using Python's AST."""

import ast
import operator
from collections.abc import Callable, Mapping
from typing import Any

from mini_agent.errors import InvalidToolArgsError
from mini_agent.tools.base import BaseTool, ParamType, ToolParam

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _eval_node(node: ast.AST) -> float:
    """Recursively evaluate a restricted arithmetic AST node."""
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return float(value)
        raise InvalidToolArgsError(f"Unsupported constant: {value!r}")
    if isinstance(node, ast.UnaryOp):
        unary_fn = _UNARY_OPS.get(type(node.op))
        if unary_fn is None:
            raise InvalidToolArgsError("Unsupported unary operator")
        return unary_fn(_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        bin_fn = _BIN_OPS.get(type(node.op))
        if bin_fn is None:
            raise InvalidToolArgsError("Unsupported binary operator")
        return bin_fn(_eval_node(node.left), _eval_node(node.right))
    raise InvalidToolArgsError(f"Unsupported syntax: {type(node).__name__}")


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

        result = _eval_node(tree)
        if result.is_integer():
            return str(int(result))
        return str(result)


