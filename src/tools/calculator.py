"""Arithmetic for the agent: models slip on numbers, and the trace then shows
the exact inputs and result (e.g. R&D / revenue).

The expression comes from the model, so it is parsed into a syntax tree and
only numbers and arithmetic operators are evaluated; eval() would run any
Python the model wrote.
"""

import ast
import math
import operator

from tools.tool import ToolResult, load_tool_description

BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
UNARY_OPERATORS = {ast.USub: operator.neg, ast.UAdd: operator.pos}

# Enough for growth rates over decades; stops "10 ** 100000" from hanging.
MAX_EXPONENT = 100

# Financial figures need no more; also hides float noise like 0.30000000000000004.
DECIMAL_PLACES = 6


class CalculationError(Exception):
    pass


class Calculator:
    name = "calculator"
    input_schema = {
        "type": "object",
        "properties": {"expression": {"type": "string", "description": "e.g. 45765 / 478834 * 100"}},
        "required": ["expression"],
        "additionalProperties": False,
    }

    def __init__(self) -> None:
        self.description = load_tool_description(self.name)

    def run(self, tool_input: dict) -> ToolResult:
        expression = tool_input["expression"]
        try:
            value = _evaluate(ast.parse(expression, mode="eval").body)
            _check_finite_real(value)
        except SyntaxError:
            return ToolResult(f"Could not read the expression {expression!r}.", is_error=True)
        except ZeroDivisionError:
            return ToolResult(f"{expression}: division by zero.", is_error=True)
        except OverflowError:
            return ToolResult(f"{expression}: the result is not a finite real number.", is_error=True)
        except CalculationError as error:
            return ToolResult(f"{expression}: {error}", is_error=True)
        return ToolResult(f"{expression} = {_format(value)}")


def _evaluate(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY_OPERATORS:
        left, right = _evaluate(node.left), _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise CalculationError(f"exponent above {MAX_EXPONENT} is not supported.")
        return BINARY_OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        return UNARY_OPERATORS[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.Tuple):
        raise CalculationError("write numbers without commas, e.g. 45765 rather than 45,765.")
    raise CalculationError("only numbers, + - * / ** and parentheses are allowed.")


def _check_finite_real(value: float | complex) -> None:
    # (-8) ** 0.5 gives a complex number and 1e308 * 10 gives infinity;
    # neither is a figure an answer can use.
    if isinstance(value, complex) or not math.isfinite(value):
        raise CalculationError("the result is not a finite real number.")


def _format(value: float) -> str:
    rounded = round(value, DECIMAL_PLACES)
    return str(int(rounded)) if rounded == int(rounded) else str(rounded)
