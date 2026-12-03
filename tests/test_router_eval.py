"""Tests for offline scoring of the live tool-router evaluation."""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.router_eval import ToolRouteCase, evaluate_tool_routes, score_tool_route
from scripts import evaluate_router


def test_tool_route_metrics_score_action_tools_fallback_and_latency() -> None:
    cases = [
        ToolRouteCase("time", "what time", (frozenset({"datetime_tool"}),), "use_tools"),
        ToolRouteCase("hello", "hello", (frozenset(),), "answer"),
    ]
    results = [
        score_tool_route(
            cases[0],
            predicted_action="use_tools",
            predicted_tools=["datetime_tool", "web_search"],
            fallback=False,
            duration_ms=100,
        ),
        score_tool_route(
            cases[1],
            predicted_action="answer",
            predicted_tools=[],
            fallback=True,
            duration_ms=300,
        ),
    ]

    metrics = evaluate_tool_routes(results)

    assert metrics["route_exact_match_accuracy"] == 0.5
    assert metrics["action_accuracy"] == 1.0
    assert metrics["tool_precision_micro"] == 0.5
    assert metrics["tool_recall_micro"] == 1.0
    assert metrics["tool_f1_micro"] == 0.6667
    assert metrics["router_fallback_rate"] == 0.5
    assert metrics["route_latency_mean_ms"] == 200
    assert metrics["route_latency_p50_ms"] == 200
    assert metrics["route_latency_p95_ms"] == 290
    assert metrics["action_confusion_matrix"] == {
        "use_tools": {"use_tools": 1},
        "answer": {"answer": 1},
    }
    assert metrics["category_metrics"] == {
        "unspecified": {
            "case_count": 2,
            "route_exact_match_accuracy": 0.5,
            "action_accuracy": 1.0,
            "router_fallback_rate": 0.5,
        }
    }
    assert metrics["macro_category_action_accuracy"] == 1.0


def test_tool_route_accepts_any_document_retrieval_tool_variant() -> None:
    case = ToolRouteCase(
        "document",
        "summarize my document",
        (frozenset({"search_knowledge_base"}), frozenset({"read_uploaded_document"})),
        "use_tools",
    )

    result = score_tool_route(
        case,
        predicted_action="use_tools",
        predicted_tools=["read_uploaded_document"],
        fallback=False,
        duration_ms=20,
    )

    assert result["exact_match"] is True
    assert result["expected_tools"] == ["read_uploaded_document"]


class QuotaError(Exception):
    status_code = 429


class ScriptedModel:
    def __init__(self, responses):
        self.responses = iter(responses)

    def bind(self, **_options):
        return self

    async def ainvoke(self, _messages):
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return AIMessage(content=response)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_on_review", [False, True])
async def test_live_eval_stops_on_provider_error_and_does_not_score_it(
    monkeypatch,
    failure_on_review,
) -> None:
    search = '{"action":"use_tools","tools":["web_search"],"plan":"Search"}'
    failure = QuotaError("Do not log this secret-provider-payload")
    responses = [search, failure] if failure_on_review else [failure]
    captured = {}

    def build(_settings, **options):
        captured.update(options)
        return ScriptedModel(responses)

    monkeypatch.setattr(evaluate_router, "build_chat_model", build)
    monkeypatch.setattr(
        evaluate_router,
        "EvaluationSettings",
        lambda: SimpleNamespace(
            demo_mode=False,
            gemini_model="test-model",
            openai_model="test-model",
        ),
    )
    monkeypatch.setattr(
        evaluate_router,
        "get_agent_tools",
        lambda: [
            SimpleNamespace(
                name="web_search",
                description="Search public web pages.",
                args_schema=None,
            )
        ],
    )
    monkeypatch.setattr(
        evaluate_router,
        "evaluation_cases",
        lambda _split: [
            ToolRouteCase(
                "search", "Find current information", (frozenset({"web_search"}),), "use_tools"
            )
        ],
    )

    report = await evaluate_router.run_evaluation(
        "gemini", None, limit=1, interval_seconds=0, split="dev"
    )

    assert captured["sdk_max_retries"] == 0
    assert report["status"] == "incomplete"
    assert report["api_call_count"] == (2 if failure_on_review else 1)
    assert report["scored_case_count"] == 0
    assert report["provider_errors"][0]["http_status"] == 429
    assert report["provider_errors"][0]["stage"] == ("review" if failure_on_review else "router")
    assert "secret-provider-payload" not in json.dumps(report)
    assert report["metrics"] is None


@pytest.mark.asyncio
async def test_live_eval_defaults_to_the_full_selected_split(monkeypatch) -> None:
    cases = [
        ToolRouteCase("one", "hello", (frozenset(),), "answer", "answer"),
        ToolRouteCase("two", "thanks", (frozenset(),), "answer", "answer"),
    ]

    class RepeatingModel:
        errors = []
        calls = 0

        def bind(self, **_options):
            return self

        async def ainvoke(self, _messages):
            self.calls += 1
            return AIMessage(content='{"action":"answer","tools":[],"plan":"Reply"}')

    monkeypatch.setattr(evaluate_router, "evaluation_cases", lambda _split: cases)
    monkeypatch.setattr(evaluate_router, "validate_fixture", lambda: {"case_count": 72})
    monkeypatch.setattr(
        evaluate_router,
        "EvaluationSettings",
        lambda: SimpleNamespace(
            demo_mode=False, gemini_model="test-model", openai_model="test-model"
        ),
    )
    monkeypatch.setattr(
        evaluate_router, "build_chat_model", lambda *_args, **_kwargs: RepeatingModel()
    )
    monkeypatch.setattr(evaluate_router, "get_agent_tools", lambda: [])

    report = await evaluate_router.run_evaluation("gemini", None, interval_seconds=0)

    assert report["benchmark"]["split"] == "all"
    assert report["planned_case_count"] == len(cases)
    assert report["scored_case_count"] == len(cases)
