"""Evaluate model-selected tool routes against the full fixture by default."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from dataclasses import replace
from typing import Any

from app.agent import _select_tools_with_model, build_chat_model
from app.evaluation_config import EvaluationSettings
from app.router_eval import evaluate_tool_routes, score_tool_route
from app.tools import get_agent_tools
from benchmarks.router_fixture import evaluation_cases, validate_fixture


class EvaluationModel:
    """Observe failures even when the production router catches them as fallback."""

    def __init__(self, model: Any, interval_seconds: float) -> None:
        self.model = model
        self.interval_seconds = interval_seconds
        self.next_request_at = 0.0
        self.calls = 0
        self.errors: list[dict[str, Any]] = []

    def bind(self, **options: Any) -> Any:
        observer = self
        bound = self.model.bind(**options)

        class ObservedCall:
            async def ainvoke(self, messages: Any) -> Any:
                delay = observer.next_request_at - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                observer.calls += 1
                try:
                    return await bound.ainvoke(messages)
                except Exception as error:
                    status = getattr(error, "status_code", None)
                    observer.errors.append(
                        {
                            "error_type": type(error).__name__,
                            "http_status": status if isinstance(status, int) else None,
                            "stage": "review" if options.get("max_tokens") == 120 else "router",
                        }
                    )
                    raise
                finally:
                    observer.next_request_at = time.monotonic() + observer.interval_seconds

        return ObservedCall()


async def run_evaluation(
    provider: str,
    model_name: str | None,
    *,
    limit: int | None = None,
    interval_seconds: float = 10,
    split: str = "all",
) -> dict[str, Any]:
    if (
        (limit is not None and limit < 1)
        or not math.isfinite(interval_seconds)
        or interval_seconds < 0
    ):
        raise ValueError(
            "limit must be positive when set; interval_seconds must be finite and nonnegative."
        )
    benchmark = validate_fixture()
    settings = EvaluationSettings()
    model = EvaluationModel(
        build_chat_model(
            settings,
            provider=provider,
            model_name=model_name,
            sdk_max_retries=0,
        ),
        interval_seconds,
    )
    tools = list(get_agent_tools())
    if settings.demo_mode:
        demo_tool_names = {
            "calculator",
            "simple_interest",
            "datetime_tool",
            "web_search",
            "web_fetch",
            "read_uploaded_document",
            "list_uploaded_documents",
            "search_knowledge_base",
            "weather_lookup",
            "currency_convert",
        }
        tools = [tool for tool in tools if tool.name in demo_tool_names]
    available_names = {
        getattr(tool, "name", None) or getattr(tool, "__name__", "") for tool in tools
    }
    cases = []
    for case in evaluation_cases(split):
        supported_options = tuple(
            expected for expected in case.acceptable_tools if expected <= available_names
        )
        if supported_options:
            cases.append(replace(case, acceptable_tools=supported_options))
    if limit is not None:
        cases = cases[:limit]
    results = []
    provider_errors = []
    for case in cases:
        print(f"Evaluating {case.name}…", file=sys.stderr)
        error_count = len(model.errors)
        started_at = time.perf_counter()
        selected, routed, plan = await _select_tools_with_model(
            model,
            case.message,
            tools,
            [],
            allow_memory_write=False,
        )
        duration_ms = (time.perf_counter() - started_at) * 1000
        if len(model.errors) > error_count:
            provider_errors.append({"case": case.name, **model.errors[-1]})
            print(
                "Evaluation stopped after a model API error. See provider_errors in the report.",
                file=sys.stderr,
            )
            break
        selected_names = [
            getattr(tool, "name", None) or getattr(tool, "__name__", "") for tool in selected
        ]
        results.append(
            score_tool_route(
                case,
                predicted_action=plan.action,
                predicted_tools=selected_names,
                fallback=not routed,
                duration_ms=duration_ms,
            )
        )
    return {
        "status": "incomplete" if provider_errors else "complete",
        "benchmark": {**benchmark, "split": split},
        "provider": provider,
        "model": model_name
        or (settings.gemini_model if provider == "gemini" else settings.openai_model),
        "available_tool_count": len(tools),
        "planned_case_count": len(cases),
        "scored_case_count": len(results),
        "api_call_count": model.calls,
        "interval_seconds": interval_seconds,
        "provider_errors": provider_errors,
        "metrics": evaluate_tool_routes(results) if results else None,
        "cases": results,
        "limitations": (
            "Curated bilingual routing fixture; it does not call selected tools or "
            "evaluate final answers. "
            "Route latency includes the model router, reviewer, and configured pacing. "
            "Provider failures are excluded from quality metrics; incomplete runs are not "
            "comparable to complete runs. SDK retries are disabled for this evaluation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provider",
        choices=("gemini", "cloud"),
        default="gemini",
        help="Live model provider; requires its API key in .env.",
    )
    parser.add_argument("--model", help="Optional model override for the selected provider.")
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum case count. By default, all cases in the selected split run.",
    )
    parser.add_argument("--split", choices=("dev", "holdout", "all"), default="all")
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=10,
        help="Wait between model calls (including route review); not a quota guarantee.",
    )
    arguments = parser.parse_args()
    if (arguments.limit is not None and arguments.limit < 1) or (
        not math.isfinite(arguments.interval_seconds) or arguments.interval_seconds < 0
    ):
        parser.error(
            "--limit must be positive when set; --interval-seconds must be finite and nonnegative."
        )
    report = asyncio.run(
        run_evaluation(
            arguments.provider,
            arguments.model,
            limit=arguments.limit,
            interval_seconds=arguments.interval_seconds,
            split=arguments.split,
        )
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
