"""Safe expression parser and registered calculator agent coverage for F05."""

import json
from decimal import Decimal
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr

from app import agent
from app.agent import AgentStreamEvent
from app.calculator import (
    CalculatorError,
    calculator,
    evaluate_expression,
    simple_interest,
)
from app.config import Settings
from app.tools import get_agent_tools

pytestmark = pytest.mark.usefixtures("without_tool_router")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("2 + 3", "5"),
        ("9 - 4", "5"),
        ("6 * 7", "42"),
        ("8 / 4", "2"),
        ("0.1 + 0.2", "0.3"),
        ("1.5 + 2.25", "3.75"),
        ("2 + 3 * 4", "14"),
        ("(2 + 3) * 4", "20"),
        ("((10 - 2) / 4) * 5", "10"),
        ("2 ^ 3", "8"),
        ("2 ** 3", "8"),
        ("2 ^ 3 ^ 2", "512"),
        ("sqrt(81)", "9"),
        ("sqrt(16 + 9)", "5"),
        ("15%", "0.15"),
        ("200 * 10%", "20"),
        ("-2 ^ 2", "-4"),
        ("(-2) ^ 2", "4"),
        ("2 ^ -2", "0.25"),
        ("-5 + 2", "-3"),
        ("1e3 / 10", "100"),
        (".5 * 8", "4"),
        ("1. + 2", "3"),
        ("sqrt(0)", "0"),
        ("0 ^ 0", "1"),
        ("10 + 5%", "10.05"),
    ],
)
def test_expression_parser_calculates_supported_math(expression: str, expected: str) -> None:
    assert evaluate_expression(expression) == Decimal(expected)


@pytest.mark.parametrize(
    ("expression", "error_code"),
    [
        ("1 / 0", "division_by_zero"),
        ("0 / 0", "division_by_zero"),
        ("2 +", "invalid_expression"),
        ("(2 + 3", "invalid_expression"),
        ("2 + 3)", "invalid_expression"),
        ("2(3)", "invalid_expression"),
        ("sqrt(-1)", "invalid_square_root"),
        ("abs(3)", "unsupported_function"),
        ("1e101", "number_out_of_range"),
        ("2 ^ 1001", "exponent_out_of_range"),
        ("2 ^ 1000", "result_out_of_range"),
        ("__import__('os').system('id')", "invalid_expression"),
        ("1 + 2; __import__('os')", "invalid_expression"),
        ("1" + "+1" * 65, "expression_too_complex"),
        ("1" * 257, "expression_too_long"),
        ("1+" * 65 + "1", "expression_too_complex"),
    ],
)
def test_expression_parser_rejects_unsafe_or_invalid_input(
    expression: str, error_code: str
) -> None:
    with pytest.raises(CalculatorError) as caught:
        evaluate_expression(expression)

    assert caught.value.code == error_code


@pytest.mark.asyncio
async def test_calculator_tool_returns_structured_numeric_result() -> None:
    result = json.loads(await calculator.ainvoke({"expression": "(15000000 * 12) * 10%"}))

    assert result == {
        "ok": True,
        "expression": "(15000000 * 12) * 10%",
        "result": 18_000_000,
    }


@pytest.mark.asyncio
async def test_calculator_tool_returns_structured_calculation_error() -> None:
    result = json.loads(await calculator.ainvoke({"expression": "5 / 0"}))

    assert result == {
        "ok": False,
        "error": {"code": "division_by_zero", "message": "Division by zero is not allowed."},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("principal", "rate", "years", "interest", "total"),
    [
        (1_000, 5, 2, 100, 1_100),
        (15_000_000, 10, 1, 1_500_000, 16_500_000),
        (500, 0, 3, 0, 500),
    ],
)
async def test_simple_interest_tool_returns_interest_and_total(
    principal: float, rate: float, years: float, interest: float, total: float
) -> None:
    result = json.loads(
        await simple_interest.ainvoke(
            {"principal": principal, "annual_rate_percent": rate, "years": years}
        )
    )

    assert result["ok"] is True
    assert result["interest"] == interest
    assert result["total"] == total


@pytest.mark.asyncio
async def test_simple_interest_rejects_out_of_range_result() -> None:
    result = json.loads(
        await simple_interest.ainvoke(
            {
                "principal": 1e100,
                "annual_rate_percent": 1_000,
                "years": 1_000,
            }
        )
    )

    assert result["ok"] is False
    assert result["error"]["code"] == "result_out_of_range"


class CalculatorSelectingModel(BaseChatModel):
    """Request the registered calculator, then echo the result it actually returned."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _has_requested_tool: bool = PrivateAttr(default=False)

    @property
    def _llm_type(self) -> str:
        return "f05-calculator-test-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del kwargs
        assert any(getattr(tool, "name", None) == "calculator" for tool in tools)
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._seen_messages.append(list(messages))
        if not self._has_requested_tool:
            self._has_requested_tool = True
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": "(15000000 * 12) * 10%"},
                        "id": "calculator-call",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            result_message = next(
                message for message in messages if isinstance(message, ToolMessage)
            )
            result = json.loads(result_message.content)
            response = AIMessage(content=f"Kết quả là {result['result']}.")
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.mark.asyncio
async def test_agent_selects_calculator_and_uses_its_result(tmp_path, monkeypatch) -> None:
    model = CalculatorSelectingModel()
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)

    async def select_calculator(
        _model, _message, tools, _history, *, allow_memory_write, max_tool_selections=5
    ):
        del allow_memory_write, max_tool_selections
        return [item for item in tools if item.name == "calculator"], True

    monkeypatch.setattr(agent, "_select_tools_with_model", select_calculator)
    available_tools = get_agent_tools()
    assert {tool.name for tool in available_tools} >= {"calculator", "simple_interest"}

    stream = agent.stream_conversation_response(
        "Tính (15 triệu × 12) nhân 10%",
        Settings(openai_api_key="test-key", database_path=str(tmp_path / "app.db")),
        "cloud",
        thread_id="f05-calculator-thread",
        database_path=str(tmp_path / "app.db"),
        history=[],
        user_message_id="f05-user",
        assistant_message_id="f05-assistant",
    )
    events: list[AgentStreamEvent] = [event async for event in stream]

    assert [event.data["status"] for event in events if event.event == "tool"] == [
        "started",
        "completed",
    ]
    assert "Kết quả là 18000000." == "".join(
        event.data["text"] for event in events if event.event == "token"
    )
    tool_result = next(
        message for message in model._seen_messages[1] if isinstance(message, ToolMessage)
    )
    assert json.loads(tool_result.content)["result"] == 18_000_000
