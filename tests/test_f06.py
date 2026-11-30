"""Timezone, calendar arithmetic, daylight-saving, and tool-loop coverage for F06."""

import json
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import PrivateAttr, ValidationError

from app import agent, datetime_tools
from app.agent import AgentStreamEvent
from app.config import Settings
from app.datetime_tools import (
    DateTimeArguments,
    DateTimeToolError,
    calculate_datetime,
    datetime_tool,
)
from app.tools import get_agent_tools

pytestmark = pytest.mark.usefixtures("without_tool_router")

DEFAULT_ZONE = "Asia/Ho_Chi_Minh"


def fixed_now(timezone: ZoneInfo) -> datetime:
    return datetime(2026, 11, 20, 12, 34, 56, tzinfo=timezone)


def calculate(**arguments: Any) -> dict[str, Any]:
    return calculate_datetime(
        DateTimeArguments(**arguments),
        default_timezone=DEFAULT_ZONE,
        now_provider=fixed_now,
    )


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (
            {"operation": "current"},
            {
                "datetime": "2026-11-20T12:34:56+07:00",
                "date": "2026-11-20",
                "time": "12:34:56+07:00",
                "weekday": "Friday",
            },
        ),
        (
            {"operation": "current", "timezone_name": "UTC"},
            {
                "datetime": "2026-11-20T12:34:56+00:00",
                "date": "2026-11-20",
                "time": "12:34:56+00:00",
                "weekday": "Friday",
            },
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "2026-06-01T09:00:00",
                "source_timezone": "America/Los_Angeles",
                "target_timezone": "Asia/Tokyo",
            },
            {"converted_datetime": "2026-06-02T01:00:00+09:00", "weekday": "Tuesday"},
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "2026-01-01T00:30:00+00:00",
                "target_timezone": "America/Los_Angeles",
            },
            {"converted_datetime": "2025-12-31T16:30:00-08:00", "weekday": "Wednesday"},
        ),
        (
            {
                "operation": "date_difference",
                "start_date": "2024-02-28",
                "end_date": "2024-03-01",
            },
            {"days": 2, "absolute_days": 2, "direction": "future"},
        ),
        (
            {
                "operation": "date_difference",
                "start_date": "2026-12-31",
                "end_date": "2027-01-01",
            },
            {"days": 1, "absolute_days": 1, "direction": "future"},
        ),
        (
            {
                "operation": "date_difference",
                "start_date": "2027-01-01",
                "end_date": "2026-12-31",
            },
            {"days": -1, "absolute_days": 1, "direction": "past"},
        ),
        (
            {
                "operation": "date_difference",
                "start_date": "2026-07-20",
                "end_date": "2026-07-20",
            },
            {"days": 0, "absolute_days": 0, "direction": "same_day"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2026-12-31T23:30:00",
                "amount": 1,
                "unit": "days",
            },
            {"result_datetime": "2027-01-01T23:30:00+07:00", "result_date": "2027-01-01"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2026-11-19T12:00:00",
                "amount": 2,
                "unit": "weeks",
            },
            {"result_datetime": "2026-12-03T12:00:00+07:00", "result_date": "2026-12-03"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2024-01-31T08:00:00",
                "amount": 1,
                "unit": "months",
            },
            {"result_datetime": "2024-02-29T08:00:00+07:00", "result_date": "2024-02-29"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2023-01-31T08:00:00",
                "amount": 1,
                "unit": "months",
            },
            {"result_datetime": "2023-02-28T08:00:00+07:00", "result_date": "2023-02-28"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2024-02-29T08:00:00",
                "amount": 1,
                "unit": "years",
            },
            {"result_datetime": "2025-02-28T08:00:00+07:00", "result_date": "2025-02-28"},
        ),
        (
            {
                "operation": "relative",
                "datetime_iso": "2026-01-01T00:00:00",
                "amount": -1,
                "unit": "days",
            },
            {"result_datetime": "2025-12-31T00:00:00+07:00", "result_date": "2025-12-31"},
        ),
        (
            {"operation": "weekday", "date_iso": "2024-02-29"},
            {"date": "2024-02-29", "weekday": "Thursday", "weekday_index": 3},
        ),
        (
            {"operation": "weekday"},
            {"date": "2026-11-20", "weekday": "Friday", "weekday_index": 4},
        ),
    ],
)
def test_datetime_operations_return_expected_calendar_values(
    arguments: dict[str, Any], expected: dict[str, Any]
) -> None:
    result = calculate(**arguments)

    for key, value in expected.items():
        assert result[key] == value


@pytest.mark.parametrize(
    ("arguments", "error_code"),
    [
        (
            {
                "operation": "convert",
                "datetime_iso": "2024-03-10T02:30:00",
                "source_timezone": "America/New_York",
                "target_timezone": "UTC",
            },
            "nonexistent_local_time",
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "2024-11-03T01:30:00",
                "source_timezone": "America/New_York",
                "target_timezone": "UTC",
            },
            "ambiguous_local_time",
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "2024-11-03T01:30:00-04:00",
                "target_timezone": "UTC",
            },
            "",  # Explicit UTC offsets disambiguate a daylight-saving fold.
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "2026-01-01T12:00:00",
                "source_timezone": "Not/AZone",
                "target_timezone": "UTC",
            },
            "unknown_timezone",
        ),
        (
            {
                "operation": "convert",
                "datetime_iso": "not-a-date",
                "target_timezone": "UTC",
            },
            "invalid_datetime",
        ),
        (
            {"operation": "date_difference", "start_date": "2023-02-29", "end_date": "2023-03-01"},
            "invalid_date",
        ),
        (
            {"operation": "date_difference", "start_date": "2024-01-01"},
            "missing_argument",
        ),
        (
            {"operation": "relative", "amount": 1},
            "missing_argument",
        ),
    ],
)
def test_datetime_operations_report_invalid_or_ambiguous_inputs(
    arguments: dict[str, Any], error_code: str
) -> None:
    if not error_code:
        result = calculate(**arguments)
        assert result["converted_datetime"] == "2024-11-03T05:30:00+00:00"
        return

    with pytest.raises(DateTimeToolError) as caught:
        calculate(**arguments)

    assert caught.value.code == error_code


def test_relative_calendar_day_preserves_wall_time_across_daylight_saving() -> None:
    result = calculate_datetime(
        DateTimeArguments(
            operation="relative",
            timezone_name="America/New_York",
            datetime_iso="2024-03-09T12:00:00",
            amount=1,
            unit="days",
        ),
        default_timezone=DEFAULT_ZONE,
        now_provider=fixed_now,
    )

    assert result["result_datetime"] == "2024-03-10T12:00:00-04:00"


def test_relative_day_rejects_a_nonexistent_daylight_saving_wall_time() -> None:
    with pytest.raises(DateTimeToolError, match="does not exist") as caught:
        calculate_datetime(
            DateTimeArguments(
                operation="relative",
                timezone_name="America/New_York",
                datetime_iso="2024-03-09T02:30:00",
                amount=1,
                unit="days",
            ),
            default_timezone=DEFAULT_ZONE,
            now_provider=fixed_now,
        )

    assert caught.value.code == "nonexistent_local_time"


def test_configured_default_timezone_is_validated(monkeypatch) -> None:
    assert Settings(default_timezone="Europe/Paris").default_timezone == "Europe/Paris"
    with pytest.raises(ValidationError, match="valid IANA timezone"):
        Settings(default_timezone="Not/AZone")
    monkeypatch.setenv("DEFAULT_TIMEZONE", "Europe/Paris")
    assert Settings(_env_file=None).default_timezone == "Europe/Paris"


@pytest.mark.asyncio
async def test_datetime_tool_returns_structured_result_and_error(monkeypatch) -> None:
    monkeypatch.setattr(datetime_tools, "_now", fixed_now)
    monkeypatch.setattr(
        "app.config.get_settings",
        lambda: Settings(openai_api_key="test-key", default_timezone=DEFAULT_ZONE),
    )
    result = json.loads(await datetime_tool.ainvoke({"operation": "current"}))
    assert result["ok"] is True
    assert result["date"] == "2026-11-20"
    assert result["timezone"] == DEFAULT_ZONE

    bad_date = json.loads(
        await datetime_tool.ainvoke(
            {"operation": "date_difference", "start_date": "2023-02-29", "end_date": "2023-03-01"}
        )
    )
    assert bad_date["ok"] is False
    assert bad_date["error"]["code"] == "invalid_date"


class StageOneDemoModel(BaseChatModel):
    """Use datetime, then calculator, and base each step on the prior tool result."""

    _seen_messages: list[list[BaseMessage]] = PrivateAttr(default_factory=list)
    _step: int = PrivateAttr(default=0)

    @property
    def _llm_type(self) -> str:
        return "f06-stage-one-demo-model"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {}

    def bind_tools(self, tools, **kwargs):
        del kwargs
        names = {getattr(tool, "name", None) for tool in tools}
        assert {"datetime_tool", "calculator"} <= names
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        del stop, run_manager, kwargs
        self._seen_messages.append(list(messages))
        self._step += 1
        if self._step == 1:
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "datetime_tool",
                        "args": {"operation": "current", "timezone_name": DEFAULT_ZONE},
                        "id": "demo-current",
                        "type": "tool_call",
                    }
                ],
            )
        elif self._step == 2:
            current = json.loads(next(m.content for m in messages if isinstance(m, ToolMessage)))
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "datetime_tool",
                        "args": {
                            "operation": "date_difference",
                            "start_date": current["date"],
                            "end_date": "2027-01-01",
                        },
                        "id": "demo-difference",
                        "type": "tool_call",
                    }
                ],
            )
        elif self._step == 3:
            difference = json.loads([m.content for m in messages if isinstance(m, ToolMessage)][-1])
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "calculator",
                        "args": {"expression": f"{difference['days']} * 100000"},
                        "id": "demo-savings",
                        "type": "tool_call",
                    }
                ],
            )
        else:
            result = json.loads([m.content for m in messages if isinstance(m, ToolMessage)][-1])
            response = AIMessage(content=f"Còn 42 ngày; tiết kiệm được {result['result']:,} VND.")
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.mark.asyncio
async def test_agent_runs_datetime_then_calculator_for_stage_one_demo(
    tmp_path, monkeypatch
) -> None:
    monkeypatch.setattr(datetime_tools, "_now", fixed_now)
    model = StageOneDemoModel()
    monkeypatch.setattr(agent, "build_chat_model", lambda *_args: model)
    names = {tool.name for tool in get_agent_tools()}
    assert {"calculator", "simple_interest", "datetime_tool"} <= names

    stream = agent.stream_conversation_response(
        "Hôm nay là ngày nào? Từ hôm nay đến 1/1/2027 còn bao nhiêu ngày? "
        "Nếu mỗi ngày tiết kiệm 100.000 VND thì được bao nhiêu?",
        Settings(
            openai_api_key="test-key",
            default_timezone=DEFAULT_ZONE,
            database_path=str(tmp_path / "app.db"),
        ),
        "cloud",
        thread_id="f06-demo-thread",
        database_path=str(tmp_path / "app.db"),
        history=[],
        user_message_id="f06-user",
        assistant_message_id="f06-assistant",
    )
    events: list[AgentStreamEvent] = [event async for event in stream]

    tool_events = [event.data for event in events if event.event == "tool"]
    assert [(event["name"], event["status"]) for event in tool_events] == [
        ("datetime_tool", "started"),
        ("datetime_tool", "completed"),
        ("datetime_tool", "started"),
        ("datetime_tool", "completed"),
        ("calculator", "started"),
        ("calculator", "completed"),
    ]
    answer = "".join(event.data["text"] for event in events if event.event == "token")
    assert answer == "Còn 42 ngày; tiết kiệm được 4,200,000 VND."
