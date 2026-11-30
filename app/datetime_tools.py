"""Timezone-aware date and time calculations for the assistant agent."""

from __future__ import annotations

import calendar
import json
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from pydantic import BaseModel, Field

DateTimeOperation = Literal["current", "convert", "date_difference", "relative", "weekday"]
RelativeUnit = Literal["days", "weeks", "months", "years"]


class DateTimeArguments(BaseModel):
    operation: DateTimeOperation = Field(
        description=(
            "current: current date/time; convert: convert an ISO datetime between time zones; "
            "date_difference: days between two ISO dates; relative: add/subtract calendar time; "
            "weekday: weekday for a date, or today when date_iso is omitted"
        )
    )
    timezone_name: str | None = Field(
        default=None,
        max_length=100,
        description="IANA timezone, such as Asia/Ho_Chi_Minh; defaults to application setting",
    )
    datetime_iso: str | None = Field(
        default=None,
        max_length=64,
        description="ISO 8601 datetime for convert or optional base datetime for relative",
    )
    source_timezone: str | None = Field(
        default=None,
        max_length=100,
        description="IANA zone for a datetime_iso that has no UTC offset",
    )
    target_timezone: str | None = Field(
        default=None,
        max_length=100,
        description="Required target IANA timezone for convert",
    )
    start_date: str | None = Field(
        default=None,
        max_length=10,
        description="Start date in YYYY-MM-DD format for date_difference",
    )
    end_date: str | None = Field(
        default=None,
        max_length=10,
        description="End date in YYYY-MM-DD format for date_difference",
    )
    date_iso: str | None = Field(
        default=None,
        max_length=10,
        description="Date in YYYY-MM-DD format for weekday; omit to use today",
    )
    amount: int | None = Field(
        default=None,
        ge=-100_000,
        le=100_000,
        description="Signed amount to add for relative, such as 3 or -2",
    )
    unit: RelativeUnit | None = Field(
        default=None,
        description="Calendar unit for relative: days, weeks, months, or years",
    )


class DateTimeToolError(ValueError):
    """A user-correctable date/time input error with a stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _now(timezone: ZoneInfo) -> datetime:
    return datetime.now(timezone)


def _resolve_timezone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise DateTimeToolError("unknown_timezone", f"Unknown IANA timezone: {name}.") from error


def _localize(naive: datetime, timezone: ZoneInfo) -> datetime:
    candidates = [naive.replace(tzinfo=timezone, fold=fold) for fold in (0, 1)]
    valid = [
        candidate
        for candidate in candidates
        if candidate.astimezone(UTC).astimezone(timezone).replace(tzinfo=None) == naive
    ]
    if not valid:
        raise DateTimeToolError(
            "nonexistent_local_time",
            "This local time does not exist because clocks move forward in this timezone.",
        )
    offsets = {candidate.utcoffset() for candidate in valid}
    if len(valid) > 1 and len(offsets) > 1:
        raise DateTimeToolError(
            "ambiguous_local_time",
            "This local time occurs twice because clocks move backward; provide a UTC offset.",
        )
    return valid[0]


def _parse_datetime(value: str, source_timezone: ZoneInfo) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise DateTimeToolError("invalid_datetime", "Datetime must use ISO 8601 format.") from error
    if parsed.tzinfo is None:
        return _localize(parsed, source_timezone)
    return parsed


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as error:
        raise DateTimeToolError(
            "invalid_date", "Date must be a valid YYYY-MM-DD calendar date."
        ) from error


def _time_with_offset(value: datetime) -> str:
    return value.isoformat().split("T", maxsplit=1)[1]


def _require(value: Any, name: str) -> Any:
    if value is None:
        raise DateTimeToolError(
            "missing_argument", f"The {name} value is required for this operation."
        )
    return value


def _add_calendar_months(value: datetime, months: int) -> datetime:
    month_index = value.year * 12 + value.month - 1 + months
    year, zero_based_month = divmod(month_index, 12)
    month = zero_based_month + 1
    day = min(value.day, calendar.monthrange(year, month)[1])
    return value.replace(year=year, month=month, day=day)


def calculate_datetime(
    arguments: DateTimeArguments,
    *,
    default_timezone: str,
    now_provider: Callable[[ZoneInfo], datetime] | None = None,
) -> dict[str, Any]:
    """Perform a validated date/time operation and return JSON-ready values."""

    now_provider = now_provider or _now
    local_zone = _resolve_timezone(arguments.timezone_name or default_timezone)
    operation = arguments.operation

    if operation == "current":
        current = now_provider(local_zone)
        if current.tzinfo is None:
            current = _localize(current, local_zone)
        else:
            current = current.astimezone(local_zone)
        return {
            "operation": operation,
            "timezone": local_zone.key,
            "datetime": current.isoformat(),
            "date": current.date().isoformat(),
            "time": _time_with_offset(current),
            "weekday": current.strftime("%A"),
        }

    if operation == "convert":
        value = _parse_datetime(
            _require(arguments.datetime_iso, "datetime_iso"),
            _resolve_timezone(arguments.source_timezone or local_zone.key),
        )
        target_zone = _resolve_timezone(_require(arguments.target_timezone, "target_timezone"))
        converted = value.astimezone(target_zone)
        return {
            "operation": operation,
            "source_datetime": value.isoformat(),
            "target_timezone": target_zone.key,
            "converted_datetime": converted.isoformat(),
            "converted_date": converted.date().isoformat(),
            "converted_time": _time_with_offset(converted),
            "weekday": converted.strftime("%A"),
        }

    if operation == "date_difference":
        start = _parse_date(_require(arguments.start_date, "start_date"))
        end = _parse_date(_require(arguments.end_date, "end_date"))
        days = (end - start).days
        return {
            "operation": operation,
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "days": days,
            "absolute_days": abs(days),
            "direction": "future" if days > 0 else "past" if days < 0 else "same_day",
        }

    if operation == "weekday":
        day = (
            _parse_date(arguments.date_iso)
            if arguments.date_iso
            else now_provider(local_zone).date()
        )
        return {
            "operation": operation,
            "date": day.isoformat(),
            "weekday": day.strftime("%A"),
            "weekday_index": day.weekday(),
            "timezone": local_zone.key,
        }

    if operation == "relative":
        amount = _require(arguments.amount, "amount")
        unit = _require(arguments.unit, "unit")
        if arguments.datetime_iso:
            base = _parse_datetime(arguments.datetime_iso, local_zone).astimezone(local_zone)
        else:
            base = now_provider(local_zone)
            if base.tzinfo is None:
                base = _localize(base, local_zone)
            else:
                base = base.astimezone(local_zone)
        naive = base.replace(tzinfo=None)
        try:
            if unit == "days":
                target_wall_time = naive + timedelta(days=amount)
            elif unit == "weeks":
                target_wall_time = naive + timedelta(weeks=amount)
            elif unit == "months":
                target_wall_time = _add_calendar_months(naive, amount)
            else:
                target_wall_time = _add_calendar_months(naive, amount * 12)
        except (OverflowError, ValueError) as error:
            raise DateTimeToolError(
                "date_out_of_range", "The relative date is outside the supported range."
            ) from error
        result = _localize(target_wall_time, local_zone)
        return {
            "operation": operation,
            "base_datetime": base.isoformat(),
            "amount": amount,
            "unit": unit,
            "timezone": local_zone.key,
            "result_datetime": result.isoformat(),
            "result_date": result.date().isoformat(),
            "weekday": result.strftime("%A"),
        }

    raise DateTimeToolError("unsupported_operation", "Unsupported date/time operation.")


def _json_result(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


@tool(args_schema=DateTimeArguments)
def datetime_tool(
    operation: DateTimeOperation,
    timezone_name: str | None = None,
    datetime_iso: str | None = None,
    source_timezone: str | None = None,
    target_timezone: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    date_iso: str | None = None,
    amount: int | None = None,
    unit: RelativeUnit | None = None,
) -> str:
    """Get current time, convert zones, compare dates, add calendar time, or find weekdays."""

    from app.config import get_settings

    arguments = DateTimeArguments(
        operation=operation,
        timezone_name=timezone_name,
        datetime_iso=datetime_iso,
        source_timezone=source_timezone,
        target_timezone=target_timezone,
        start_date=start_date,
        end_date=end_date,
        date_iso=date_iso,
        amount=amount,
        unit=unit,
    )
    try:
        return _json_result(
            {
                "ok": True,
                **calculate_datetime(arguments, default_timezone=get_settings().default_timezone),
            }
        )
    except DateTimeToolError as error:
        return _json_result({"ok": False, "error": {"code": error.code, "message": str(error)}})
