"""Tavily-backed web search tool with bounded results and safe citations."""

from __future__ import annotations

import json
import math
import re
from datetime import date, datetime
from typing import Any, Literal
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import httpx
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_SEARCH_RESULTS = 5
MAX_DOMAIN_FILTERS = 10
MAX_SNIPPET_LENGTH = 600
_SAME_DAY_PRICE_QUERY = re.compile(
    r"(?i)(?=.*(?:giá|price|cost|how much))"
    r"(?=.*(?:hôm nay|today|hiện tại|bây giờ|current|right now))"
)


def query_for_user_request(proposed_query: str, user_request: str) -> str:
    """Keep the user's live-price intent when a model-generated query drops it."""

    if _SAME_DAY_PRICE_QUERY.search(user_request):
        return user_request.strip()[:500]
    return proposed_query


SearchTopic = Literal["general", "news"]
SearchTimeRange = Literal["day", "week", "month", "year"]


class WebSearchArguments(BaseModel):
    query: str = Field(min_length=2, max_length=500, description="A focused web search query")
    max_results: int = Field(default=MAX_SEARCH_RESULTS, ge=1, le=MAX_SEARCH_RESULTS)
    topic: SearchTopic = Field(
        default="general",
        description="Use news for recent reporting and general for broader search",
    )
    time_range: SearchTimeRange | None = Field(
        default=None, description="Optional publish-date filter relative to today"
    )
    start_date: str | None = Field(
        default=None, max_length=10, description="Optional inclusive start date, YYYY-MM-DD"
    )
    end_date: str | None = Field(
        default=None, max_length=10, description="Optional inclusive end date, YYYY-MM-DD"
    )
    filter_by_published_date: bool = Field(
        default=False,
        description="Drop sources without a detectable publication date when applying date filters",
    )
    include_domains: list[str] = Field(
        default_factory=list,
        max_length=MAX_DOMAIN_FILTERS,
        description="Optional domains to restrict results to, such as docs.python.org",
    )
    exclude_domains: list[str] = Field(
        default_factory=list,
        max_length=MAX_DOMAIN_FILTERS,
        description="Optional domains to exclude from search results",
    )

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("Query must contain at least two non-whitespace characters.")
        return value

    @field_validator("include_domains", "exclude_domains")
    @classmethod
    def domains_must_be_plain_hostnames(cls, values: list[str]) -> list[str]:
        normalized: list[str] = []
        for value in values:
            domain = value.strip().lower().rstrip(".")
            if (
                not domain
                or "://" in domain
                or any(character in domain for character in "/?#@ ")
                or urlsplit(f"https://{domain}").netloc != domain
            ):
                raise ValueError("Domain filters must contain hostnames only, without a URL path.")
            normalized.append(domain)
        return normalized

    @model_validator(mode="after")
    def date_filters_must_be_valid(self) -> WebSearchArguments:
        if self.time_range and (self.start_date or self.end_date):
            raise ValueError("Use time_range or explicit start_date/end_date, not both.")
        for field_name in ("start_date", "end_date"):
            value = getattr(self, field_name)
            if value is not None:
                try:
                    parsed = date.fromisoformat(value)
                except ValueError as error:
                    raise ValueError(f"{field_name} must use YYYY-MM-DD format.") from error
                if parsed.isoformat() != value:
                    raise ValueError(f"{field_name} must use YYYY-MM-DD format.")
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("start_date must be on or before end_date.")
        return self


class WebSearchError(RuntimeError):
    """A provider error with a stable code and a safe user-facing message."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _safe_source_url(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 2_000:
        return None
    parts = urlsplit(value.strip())
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    return value.strip()


def normalize_search_response(
    payload: Any,
    query: str,
    topic: str,
    max_results: int = MAX_SEARCH_RESULTS,
    required_published_date: date | None = None,
) -> dict[str, Any]:
    """Reduce provider data to bounded snippets and citation-safe source metadata."""

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise WebSearchError(
            "search_invalid_response", "The search provider returned an invalid response."
        )

    candidates_by_url: dict[str, tuple[float, int, int, dict[str, Any]]] = {}
    for result_order, item in enumerate(
        payload["results"][: min(max(1, max_results), MAX_SEARCH_RESULTS)]
    ):
        if not isinstance(item, dict):
            continue
        url = _safe_source_url(item.get("url"))
        title = item.get("title")
        if not url or not isinstance(title, str) or not title.strip():
            continue
        snippet = item.get("content")
        published = item.get("published_date")
        score = item.get("score")
        normalized_score = (
            float(score) if isinstance(score, (int, float)) and math.isfinite(score) else -1.0
        )
        published_ordinal = 0
        published_day: date | None = None
        if isinstance(published, str):
            try:
                published_day = date.fromisoformat(published[:10])
                published_ordinal = published_day.toordinal()
            except ValueError:
                pass
        if required_published_date is not None and published_day != required_published_date:
            continue
        source: dict[str, Any] = {
            "title": title.strip()[:300],
            "url": url,
            "snippet": " ".join(snippet.split())[:MAX_SNIPPET_LENGTH]
            if isinstance(snippet, str)
            else "",
            "published_date": published[:100] if isinstance(published, str) else None,
        }
        if isinstance(score, (int, float)) and math.isfinite(score):
            source["score"] = float(score)
        candidate = (normalized_score, published_ordinal, result_order, source)
        existing = candidates_by_url.get(url)
        candidate_rank = (-candidate[0], -candidate[1], candidate[2])
        existing_rank = (
            (-existing[0], -existing[1], existing[2]) if existing is not None else None
        )
        if existing_rank is None or candidate_rank < existing_rank:
            candidates_by_url[url] = candidate

    candidates = list(candidates_by_url.values())
    candidates.sort(key=lambda item: (-item[0], -item[1], item[2]))
    sources = [
        {"citation_number": index, **candidate[3]}
        for index, candidate in enumerate(
            candidates[: min(max(1, max_results), MAX_SEARCH_RESULTS)], start=1
        )
    ]

    return {
        "ok": True,
        "query": query,
        "topic": topic,
        "sources": sources,
        "message": "" if sources else (
            "No sources published on the required date were found."
            if required_published_date is not None
            else "No matching search results were found."
        ),
    }


def _provider_error(status_code: int) -> WebSearchError:
    if status_code == 401:
        return WebSearchError("search_invalid_api_key", "Tavily rejected the API key.")
    if status_code == 429:
        return WebSearchError("search_rate_limited", "Tavily rate-limited this request.")
    if status_code in {432, 433}:
        return WebSearchError(
            "search_quota_exceeded", "The Tavily account search quota was reached."
        )
    if status_code == 434:
        return WebSearchError(
            "search_temporarily_unavailable",
            "Tavily cannot fetch live search results right now. Try again shortly.",
        )
    if status_code >= 500:
        return WebSearchError("search_provider_unavailable", "Tavily is temporarily unavailable.")
    return WebSearchError("search_request_rejected", "Tavily rejected the search request.")


async def search_tavily(
    arguments: WebSearchArguments,
    *,
    api_key: str,
    timeout_seconds: float = 15,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Call Tavily Search and normalize its response without exposing provider details."""

    required_published_date = None
    if _SAME_DAY_PRICE_QUERY.search(arguments.query):
        from app.config import get_settings

        local_today = datetime.now(ZoneInfo(get_settings().default_timezone)).date()
        required_published_date = local_today
        arguments = arguments.model_copy(update={
            "topic": "news",
            "time_range": None,
            "start_date": local_today.isoformat(),
            "end_date": local_today.isoformat(),
            "filter_by_published_date": True,
        })

    body: dict[str, Any] = {
        "query": arguments.query,
        "search_depth": "basic",
        "max_results": arguments.max_results,
        "topic": arguments.topic,
        "include_answer": False,
        "include_raw_content": False,
        "include_published_date": True,
        "filter_by_published_date": arguments.filter_by_published_date,
        "include_domains": arguments.include_domains,
        "exclude_domains": arguments.exclude_domains,
    }
    if arguments.time_range:
        body["time_range"] = arguments.time_range
    if arguments.start_date:
        body["start_date"] = arguments.start_date
    if arguments.end_date:
        body["end_date"] = arguments.end_date

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, transport=transport) as client:
            response = await client.post(
                TAVILY_SEARCH_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json=body,
            )
    except httpx.TimeoutException as error:
        raise WebSearchError(
            "search_timeout", "The web search timed out. Try again shortly."
        ) from error
    except httpx.HTTPError as error:
        raise WebSearchError(
            "search_connection_failed", "Could not connect to the web search provider."
        ) from error

    if response.status_code >= 400:
        raise _provider_error(response.status_code)
    try:
        payload = response.json()
    except ValueError as error:
        raise WebSearchError(
            "search_invalid_response", "The search provider returned an invalid response."
        ) from error
    return normalize_search_response(
        payload,
        arguments.query,
        arguments.topic,
        arguments.max_results,
        required_published_date=required_published_date,
    )


def _error_payload(error: WebSearchError) -> str:
    return json.dumps(
        {"ok": False, "error": {"code": error.code, "message": str(error)}},
        ensure_ascii=False,
        separators=(",", ":"),
    )


@tool(args_schema=WebSearchArguments)
async def web_search(
    query: str,
    max_results: int = 5,
    topic: SearchTopic = "general",
    time_range: SearchTimeRange | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
    filter_by_published_date: bool = False,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
) -> str:
    """Search public Internet pages for current or general external information.

    Use this when the answer depends on public web sources, fresh facts, or news.
    Do not use it to search files uploaded by the user. Returns up to five titled
    sources with URLs, short excerpts, and publication dates when available.
    """

    from app.config import get_settings

    settings = get_settings()
    if settings.tavily_api_key is None:
        return _error_payload(
            WebSearchError(
                "search_not_configured",
                "Web search is not configured. Add TAVILY_API_KEY to the application .env file.",
            )
        )
    try:
        result = await search_tavily(
            WebSearchArguments(
                query=query,
                max_results=max_results,
                topic=topic,
                time_range=time_range,
                start_date=start_date,
                end_date=end_date,
                filter_by_published_date=filter_by_published_date,
                include_domains=include_domains or [],
                exclude_domains=exclude_domains or [],
            ),
            api_key=settings.tavily_api_key.get_secret_value(),
            timeout_seconds=settings.tool_timeout_seconds,
        )
    except WebSearchError as error:
        return _error_payload(error)
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
