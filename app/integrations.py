"""Scoped read integrations for weather, currencies, GitHub, Gmail and Calendar."""

from __future__ import annotations

import base64
import json
import re
import time
from datetime import UTC, datetime
from typing import Literal

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.config import Settings, get_settings

GITHUB_API = "https://api.github.com"
GMAIL_API = "https://gmail.googleapis.com/gmail/v1/users/me"
CALENDAR_API = "https://www.googleapis.com/calendar/v3/calendars/primary/events"


def _result(**values) -> str:
    return json.dumps(values, ensure_ascii=False, default=str)


def _error(error: Exception) -> str:
    if isinstance(error, RuntimeError):
        return _result(ok=False, error=str(error))
    if isinstance(error, httpx.HTTPStatusError):
        return _result(ok=False, error=f"Provider returned HTTP {error.response.status_code}.")
    return _result(ok=False, error="Provider unavailable or timed out.")


async def _get(url: str, *, params: dict | None = None,
               token: str | None = None) -> dict | list:
    headers = {"Accept": "application/json", "User-Agent": "AgenticAssistant/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(timeout=get_settings().tool_timeout_seconds) as client:
        response = await client.get(url, params=params, headers=headers)
        response.raise_for_status()
        return response.json()


class WeatherArgs(BaseModel):
    location: str = Field(min_length=2, max_length=120)


@tool(args_schema=WeatherArgs)
async def weather_lookup(location: str) -> str:
    """Look up current weather for a named place, with units and observation time."""

    try:
        geo = await _get("https://geocoding-api.open-meteo.com/v1/search",
                         params={"name": location, "count": 1, "language": "en"})
        places = geo.get("results", []) if isinstance(geo, dict) else []
        if not places:
            return _result(ok=False, error="Location not found.")
        place = places[0]
        forecast = await _get("https://api.open-meteo.com/v1/forecast", params={
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": (
                "temperature_2m,relative_humidity_2m,precipitation,"
                "wind_speed_10m,weather_code"
            ),
            "timezone": place.get("timezone", "auto"),
        })
        return _result(ok=True, location={key: place.get(key) for key in
                       ("name", "country", "admin1", "timezone")},
                       current=forecast.get("current"), units=forecast.get("current_units"),
                       source="https://open-meteo.com/en/docs",
                       fetched_at=datetime.now(UTC).isoformat())
    except Exception as error:
        return _error(error)


class CurrencyArgs(BaseModel):
    base: str = Field(min_length=3, max_length=3)
    quote: str = Field(min_length=3, max_length=3)
    amount: float = Field(default=1, gt=0, le=1_000_000_000)


@tool(args_schema=CurrencyArgs)
async def currency_convert(base: str, quote: str, amount: float = 1) -> str:
    """Convert an amount using a dated reference exchange rate."""

    base, quote = base.upper(), quote.upper()
    if not re.fullmatch(r"[A-Z]{3}", base + "") or not re.fullmatch(r"[A-Z]{3}", quote):
        return _result(ok=False, error="Currency codes must be three letters.")
    if base == quote:
        return _result(ok=True, base=base, quote=quote, amount=amount,
                       converted=amount, rate=1, date=datetime.now(UTC).date())
    try:
        data = await _get(f"https://api.frankfurter.dev/v2/rate/{base.lower()}/{quote.lower()}")
        rate = float(data["rate"])
        return _result(ok=True, base=base, quote=quote, amount=amount,
                       converted=round(amount * rate, 4), rate=rate,
                       date=data.get("date"), source="https://frankfurter.dev")
    except Exception as error:
        return _error(error)


def _github_token() -> str | None:
    secret = get_settings().github_token
    return secret.get_secret_value() if secret else None


_token_cache: dict[int, tuple[str, float]] = {}


async def get_google_access_token(settings: Settings | None = None) -> str:
    """Use a configured token or refresh an OAuth token without exposing credentials."""

    settings = settings or get_settings()
    cached = _token_cache.get(id(settings))
    if cached and cached[1] > time.monotonic() + 60:
        return cached[0]
    if (settings.google_client_id and settings.google_client_secret
            and settings.google_refresh_token):
        async with httpx.AsyncClient(timeout=settings.tool_timeout_seconds) as client:
            response = await client.post("https://oauth2.googleapis.com/token", data={
                "client_id": settings.google_client_id,
                "client_secret": settings.google_client_secret.get_secret_value(),
                "refresh_token": settings.google_refresh_token.get_secret_value(),
                "grant_type": "refresh_token",
            })
            response.raise_for_status()
            data = response.json()
        token = data.get("access_token")
        if not isinstance(token, str) or not token:
            raise RuntimeError("Google OAuth refresh returned no access token.")
        _token_cache[id(settings)] = (token, time.monotonic() + int(data.get("expires_in", 3600)))
        return token
    if settings.google_access_token:
        return settings.google_access_token.get_secret_value()
    raise RuntimeError("Google OAuth credentials are not configured.")


_google_drive_token_cache: dict[int, tuple[str, float]] = {}


async def get_google_drive_access_token(settings: Settings | None = None) -> str:
    """Refresh a Drive-scoped OAuth token kept separate from Gmail/Calendar OAuth."""

    settings = settings or get_settings()
    cached = _google_drive_token_cache.get(id(settings))
    if cached and cached[1] > time.monotonic() + 60:
        return cached[0]
    if not all((settings.google_drive_client_id, settings.google_drive_client_secret,
                settings.google_drive_refresh_token)):
        raise RuntimeError("Google Drive OAuth credentials are not configured.")
    async with httpx.AsyncClient(timeout=settings.tool_timeout_seconds) as client:
        response = await client.post("https://oauth2.googleapis.com/token", data={
            "client_id": settings.google_drive_client_id,
            "client_secret": settings.google_drive_client_secret.get_secret_value(),
            "refresh_token": settings.google_drive_refresh_token.get_secret_value(),
            "grant_type": "refresh_token",
        })
        response.raise_for_status()
        data = response.json()
    token = data.get("access_token")
    if not isinstance(token, str) or not token:
        raise RuntimeError("Google Drive OAuth refresh returned no access token.")
    try:
        expires_in = max(60, int(data.get("expires_in", 3600)))
    except (TypeError, ValueError):
        expires_in = 3600
    _google_drive_token_cache[id(settings)] = (token, time.monotonic() + expires_in)
    return token


class GithubSearchArgs(BaseModel):
    kind: Literal["repositories", "issues"]
    query: str = Field(min_length=2, max_length=200)


@tool(args_schema=GithubSearchArgs)
async def github_search(kind: Literal["repositories", "issues"], query: str) -> str:
    """Search GitHub repositories or issues and return concise metadata."""

    try:
        data = await _get(f"{GITHUB_API}/search/{kind}",
                          params={"q": query, "per_page": 5}, token=_github_token())
        fields = ("full_name", "description", "html_url", "updated_at", "stargazers_count")
        if kind == "issues":
            fields = ("title", "html_url", "state", "updated_at", "number", "body")
        return _result(ok=True, total_count=data.get("total_count"),
                       items=[{field: item.get(field) for field in fields}
                              for item in data.get("items", [])[:5]])
    except Exception as error:
        return _error(error)


class GithubReleasesArgs(BaseModel):
    owner: str = Field(pattern=r"^[A-Za-z0-9-]{1,39}$")
    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,100}$")


@tool(args_schema=GithubReleasesArgs)
async def github_releases(owner: str, repo: str) -> str:
    """List the latest releases and publication dates for a GitHub repository."""

    try:
        data = await _get(f"{GITHUB_API}/repos/{owner}/{repo}/releases",
                          params={"per_page": 5}, token=_github_token())
        return _result(ok=True, items=[{key: item.get(key) for key in
                       ("name", "tag_name", "html_url", "published_at", "prerelease")}
                       for item in data[:5]])
    except Exception as error:
        return _error(error)


class GmailSearchArgs(BaseModel):
    query: str = Field(min_length=1, max_length=200)


@tool(args_schema=GmailSearchArgs)
async def gmail_search(query: str) -> str:
    """Search the connected Gmail inbox without changing messages."""

    try:
        data = await _get(f"{GMAIL_API}/messages", params={"q": query, "maxResults": 5},
                          token=await get_google_access_token())
        return _result(ok=True, messages=data.get("messages", [])[:5])
    except Exception as error:
        return _error(error)


class GmailReadArgs(BaseModel):
    message_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,100}$")


@tool(args_schema=GmailReadArgs)
async def gmail_read(message_id: str) -> str:
    """Read one connected Gmail message, including plain-text body and headers."""

    try:
        data = await _get(f"{GMAIL_API}/messages/{message_id}",
                          params={"format": "full"},
                          token=await get_google_access_token())
        def plain_text(part: dict) -> str:
            if part.get("mimeType") == "text/plain":
                encoded = part.get("body", {}).get("data")
                if isinstance(encoded, str):
                    try:
                        return base64.urlsafe_b64decode(encoded + "==").decode(
                            "utf-8", errors="replace"
                        )[:5000]
                    except ValueError:
                        return ""
            for child in part.get("parts", []):
                found = plain_text(child)
                if found:
                    return found
            return ""
        return _result(ok=True, id=data.get("id"), snippet=data.get("snippet"),
                       headers=[header for header in data.get("payload", {}).get("headers", [])
                                if header.get("name", "").lower() in
                                {"from", "to", "subject", "date"}],
                       body=plain_text(data.get("payload", {})))
    except Exception as error:
        return _error(error)


class CalendarArgs(BaseModel):
    time_min: datetime
    time_max: datetime


@tool(args_schema=CalendarArgs)
async def calendar_events(time_min: datetime, time_max: datetime) -> str:
    """Read connected calendar events in a bounded time window to check conflicts."""

    if time_min.tzinfo is None or time_max.tzinfo is None or not time_min < time_max:
        return _result(ok=False, error="Use aware datetimes and time_min before time_max.")
    try:
        data = await _get(CALENDAR_API, params={"timeMin": time_min.isoformat(),
                          "timeMax": time_max.isoformat(), "singleEvents": "true",
                          "orderBy": "startTime", "maxResults": 20},
                          token=await get_google_access_token())
        return _result(ok=True, items=[{key: item.get(key) for key in
                       ("id", "summary", "start", "end", "htmlLink", "status")}
                       for item in data.get("items", [])[:20]])
    except Exception as error:
        return _error(error)


@tool
async def task_list() -> str:
    """List tasks represented by GitHub issues in GITHUB_TASK_REPO."""

    repo = get_settings().github_task_repo
    if not repo or not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", repo):
        return _result(ok=False, error="GITHUB_TASK_REPO is not configured.")
    try:
        data = await _get(f"{GITHUB_API}/repos/{repo}/issues",
                          params={"state": "all", "per_page": 20}, token=_github_token())
        return _result(ok=True, items=[{key: item.get(key) for key in
                       ("number", "title", "state", "html_url", "updated_at")}
                       for item in data if "pull_request" not in item])
    except Exception as error:
        return _error(error)
