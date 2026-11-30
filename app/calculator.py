"""Safe calculator tools for arithmetic expressions and simple interest."""

from __future__ import annotations

import json
import re
from decimal import Decimal, DecimalException, localcontext
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

MAX_EXPRESSION_LENGTH = 256
MAX_TOKENS = 128
MAX_OPERATIONS = 64
MAX_ABSOLUTE_RESULT = Decimal("1e100")
MAX_ABSOLUTE_EXPONENT = Decimal(1_000)

_TOKEN_PATTERN = re.compile(
    r"\s*(?:(?P<number>(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"|(?P<identifier>[A-Za-z_][A-Za-z_0-9]*)"
    r"|(?P<operator>\*\*|[()+\-*/^%]))"
)


class CalculatorError(ValueError):
    """A safe, user-correctable expression error with a stable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class CalculatorArguments(BaseModel):
    expression: str = Field(
        min_length=1,
        max_length=MAX_EXPRESSION_LENGTH,
        description=(
            "Arithmetic expression using numbers, +, -, *, /, ^ or **, parentheses, "
            "postfix % (the value divided by 100), and sqrt(...). "
            "Use parentheses to make percentage calculations clear."
        ),
    )

    @field_validator("expression")
    @classmethod
    def expression_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Expression must contain a calculation.")
        return value


class SimpleInterestArguments(BaseModel):
    principal: float = Field(ge=0, le=1e100, description="Starting amount of money")
    annual_rate_percent: float = Field(
        ge=0, le=1_000, description="Annual interest rate as a percentage, such as 5 for 5%"
    )
    years: float = Field(ge=0, le=1_000, description="Duration in years")


class _ExpressionParser:
    def __init__(self, expression: str) -> None:
        if len(expression) > MAX_EXPRESSION_LENGTH:
            raise CalculatorError("expression_too_long", "Expression is too long.")
        self.tokens = self._tokenize(expression.strip())
        self.position = 0
        self.operations = 0

    @staticmethod
    def _tokenize(expression: str) -> list[str]:
        tokens: list[str] = []
        position = 0
        while position < len(expression):
            match = _TOKEN_PATTERN.match(expression, position)
            if match is None:
                raise CalculatorError(
                    "invalid_expression", "Expression contains unsupported syntax."
                )
            tokens.append(next(group for group in match.groups() if group is not None))
            position = match.end()
            if len(tokens) > MAX_TOKENS:
                raise CalculatorError("expression_too_complex", "Expression has too many parts.")
        if not tokens:
            raise CalculatorError("invalid_expression", "Expression must contain a calculation.")
        return tokens

    def evaluate(self) -> Decimal:
        value = self._parse_addition()
        if self.position != len(self.tokens):
            raise CalculatorError("invalid_expression", "Expression contains an unexpected token.")
        return self._check_result(value)

    def _parse_addition(self) -> Decimal:
        value = self._parse_multiplication()
        while self._peek() in {"+", "-"}:
            operator = self._take()
            right = self._parse_multiplication()
            self._count_operation()
            value = value + right if operator == "+" else value - right
            value = self._check_result(value)
        return value

    def _parse_multiplication(self) -> Decimal:
        value = self._parse_unary()
        while self._peek() in {"*", "/"}:
            operator = self._take()
            right = self._parse_unary()
            self._count_operation()
            if operator == "/" and right.is_zero():
                raise CalculatorError("division_by_zero", "Division by zero is not allowed.")
            try:
                with localcontext() as context:
                    context.prec = 28
                    value = value * right if operator == "*" else value / right
            except DecimalException as error:
                raise CalculatorError(
                    "invalid_result", "The calculation is not defined."
                ) from error
            value = self._check_result(value)
        return value

    def _parse_unary(self) -> Decimal:
        if self._peek() in {"+", "-"}:
            operator = self._take()
            value = self._parse_unary()
            self._count_operation()
            return value if operator == "+" else -value
        return self._parse_power()

    def _parse_power(self) -> Decimal:
        value = self._parse_postfix()
        if self._peek() in {"^", "**"}:
            self._take()
            exponent = self._parse_unary()
            if abs(exponent) > MAX_ABSOLUTE_EXPONENT:
                raise CalculatorError(
                    "exponent_out_of_range", "Exponent is outside the safe range."
                )
            if value.is_zero() and exponent < 0:
                raise CalculatorError(
                    "division_by_zero", "Zero cannot be raised to a negative power."
                )
            self._count_operation()
            try:
                with localcontext() as context:
                    context.prec = 28
                    value = (
                        Decimal(1) if value.is_zero() and exponent.is_zero() else value**exponent
                    )
            except DecimalException as error:
                raise CalculatorError(
                    "invalid_result", "The power operation is not defined."
                ) from error
            value = self._check_result(value)
        return value

    def _parse_postfix(self) -> Decimal:
        value = self._parse_primary()
        while self._peek() == "%":
            self._take()
            self._count_operation()
            value /= Decimal(100)
            value = self._check_result(value)
        return value

    def _parse_primary(self) -> Decimal:
        token = self._peek()
        if token is None:
            raise CalculatorError(
                "invalid_expression", "Expression ended before the calculation was complete."
            )
        if token == "(":
            self._take()
            value = self._parse_addition()
            self._expect(")")
            return value
        if token.lower() == "sqrt":
            self._take()
            self._expect("(")
            value = self._parse_addition()
            self._expect(")")
            self._count_operation()
            if value < 0:
                raise CalculatorError(
                    "invalid_square_root", "Square root of a negative number is not real."
                )
            try:
                with localcontext() as context:
                    context.prec = 28
                    return value.sqrt()
            except DecimalException as error:
                raise CalculatorError(
                    "invalid_result", "The square root is not defined."
                ) from error
        if token in {")", "+", "-", "*", "/", "^", "**", "%"}:
            raise CalculatorError(
                "invalid_expression", "A number or parenthesized expression was expected."
            )
        if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", token):
            raise CalculatorError("unsupported_function", "Only the sqrt() function is supported.")
        self._take()
        try:
            value = Decimal(token)
        except DecimalException as error:
            raise CalculatorError(
                "invalid_number", "Expression contains an invalid number."
            ) from error
        if not value.is_finite() or (not value.is_zero() and abs(value.adjusted()) > 100):
            raise CalculatorError("number_out_of_range", "Number is outside the safe range.")
        return value

    def _peek(self) -> str | None:
        if self.position >= len(self.tokens):
            return None
        return self.tokens[self.position]

    def _take(self) -> str:
        token = self._peek()
        if token is None:
            raise CalculatorError(
                "invalid_expression", "Expression ended before the calculation was complete."
            )
        self.position += 1
        return token

    def _expect(self, expected: str) -> None:
        if self._peek() != expected:
            raise CalculatorError("invalid_expression", f"Expected {expected!r} in expression.")
        self._take()

    def _count_operation(self) -> None:
        self.operations += 1
        if self.operations > MAX_OPERATIONS:
            raise CalculatorError("expression_too_complex", "Expression has too many operations.")

    @staticmethod
    def _check_result(value: Decimal) -> Decimal:
        if not value.is_finite() or abs(value) > MAX_ABSOLUTE_RESULT:
            raise CalculatorError(
                "result_out_of_range", "Result is outside the safe numeric range."
            )
        return value


def evaluate_expression(expression: str) -> Decimal:
    """Parse and evaluate a bounded arithmetic expression without executing code."""

    with localcontext() as context:
        context.prec = 28
        context.Emax = 1_000
        context.Emin = -1_000
        return _ExpressionParser(expression).evaluate()


def _json_number(value: Decimal) -> int | float:
    if value == value.to_integral_value():
        return int(value)
    return float(value)


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


@tool(args_schema=CalculatorArguments)
def calculator(expression: str) -> str:
    """Safely calculate arithmetic with postfix %, powers, parentheses, and sqrt()."""

    try:
        result = evaluate_expression(expression)
    except CalculatorError as error:
        return _json_result({"ok": False, "error": {"code": error.code, "message": str(error)}})
    return _json_result({"ok": True, "expression": expression, "result": _json_number(result)})


@tool(args_schema=SimpleInterestArguments)
def simple_interest(principal: float, annual_rate_percent: float, years: float) -> str:
    """Calculate simple interest and total: interest = principal × annual rate × years."""

    try:
        with localcontext() as context:
            context.prec = 28
            amount = Decimal(str(principal))
            rate = Decimal(str(annual_rate_percent))
            duration = Decimal(str(years))
            interest = amount * rate * duration / Decimal(100)
            total = amount + interest
        if not amount.is_finite() or not interest.is_finite() or not total.is_finite():
            raise CalculatorError("invalid_input", "Inputs must be finite numbers.")
        if abs(interest) > MAX_ABSOLUTE_RESULT or abs(total) > MAX_ABSOLUTE_RESULT:
            raise CalculatorError(
                "result_out_of_range", "Result is outside the safe numeric range."
            )
    except (CalculatorError, DecimalException) as error:
        code = error.code if isinstance(error, CalculatorError) else "invalid_input"
        return _json_result({"ok": False, "error": {"code": code, "message": str(error)}})
    return _json_result(
        {
            "ok": True,
            "principal": _json_number(amount),
            "annual_rate_percent": _json_number(rate),
            "years": _json_number(duration),
            "interest": _json_number(interest),
            "total": _json_number(total),
        }
    )
