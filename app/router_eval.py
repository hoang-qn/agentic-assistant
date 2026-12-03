"""Metrics and fixed cases for evaluating model-based tool selection."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolRouteCase:
    """A user request with acceptable routing outcomes and benchmark metadata."""

    name: str
    message: str
    acceptable_tools: tuple[frozenset[str], ...]
    expected_action: str
    category: str = "unspecified"
    split: str = "dev"


def evaluate_tool_routes(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Summarize route accuracy, tool precision/recall, fallback, and latency."""

    if not results:
        raise ValueError("At least one route result is required.")

    exact_matches = sum(bool(result["exact_match"]) for result in results)
    action_matches = sum(bool(result["action_match"]) for result in results)
    true_positives = sum(int(result["true_positives"]) for result in results)
    false_positives = sum(int(result["false_positives"]) for result in results)
    false_negatives = sum(int(result["false_negatives"]) for result in results)
    durations = sorted(float(result["duration_ms"]) for result in results)
    confusion: dict[str, dict[str, int]] = {}
    by_category: dict[str, list[dict[str, Any]]] = {}
    for result in results:
        expected = str(result["expected_action"])
        predicted = str(result["predicted_action"])
        row = confusion.setdefault(expected, {})
        row[predicted] = row.get(predicted, 0) + 1
        by_category.setdefault(str(result.get("category", "unspecified")), []).append(result)
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    f1 = _ratio(2 * precision * recall, precision + recall)

    category_metrics = {
        category: {
            "case_count": len(category_results),
            "route_exact_match_accuracy": _ratio(
                sum(bool(result["exact_match"]) for result in category_results),
                len(category_results),
            ),
            "action_accuracy": _ratio(
                sum(bool(result["action_match"]) for result in category_results),
                len(category_results),
            ),
            "router_fallback_rate": _ratio(
                sum(bool(result["fallback"]) for result in category_results),
                len(category_results),
            ),
        }
        for category, category_results in sorted(by_category.items())
    }
    return {
        "case_count": len(results),
        "route_exact_match_accuracy": round(exact_matches / len(results), 4),
        "action_accuracy": round(action_matches / len(results), 4),
        "tool_precision_micro": round(precision, 4),
        "tool_recall_micro": round(recall, 4),
        "tool_f1_micro": round(f1, 4),
        "router_fallback_rate": round(
            sum(bool(result["fallback"]) for result in results) / len(results), 4
        ),
        "route_latency_mean_ms": round(sum(durations) / len(durations), 2),
        "route_latency_p50_ms": round(_percentile(durations, 0.50), 2),
        "route_latency_p95_ms": round(_percentile(durations, 0.95), 2),
        "action_confusion_matrix": confusion,
        "category_metrics": category_metrics,
        "macro_category_action_accuracy": _ratio(
            sum(metric["action_accuracy"] for metric in category_metrics.values()),
            len(category_metrics),
        ),
    }


def score_tool_route(
    case: ToolRouteCase,
    *,
    predicted_action: str,
    predicted_tools: Sequence[str],
    fallback: bool,
    duration_ms: float,
) -> dict[str, Any]:
    """Score one prediction against one or more accepted tool sets."""

    predicted = set(predicted_tools)
    accepted = list(case.acceptable_tools)
    expected = min(
        accepted,
        key=lambda options: (
            _set_error_counts(predicted, options)[1:] + (_set_error_counts(predicted, options)[0],)
        ),
    )
    true_positives, false_positives, false_negatives = _set_error_counts(predicted, expected)
    return {
        "name": case.name,
        "category": case.category,
        "expected_action": case.expected_action,
        "predicted_action": predicted_action,
        "expected_tools": sorted(expected),
        "predicted_tools": sorted(predicted),
        "action_match": predicted_action == case.expected_action,
        "exact_match": predicted_action == case.expected_action and predicted == expected,
        "true_positives": true_positives,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "fallback": fallback,
        "duration_ms": round(max(0.0, duration_ms), 2),
    }


def _set_error_counts(predicted: set[str], expected: set[str]) -> tuple[int, int, int]:
    return (
        len(predicted & expected),
        len(predicted - expected),
        len(expected - predicted),
    )


def _ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _percentile(ordered_values: Sequence[float], percentile: float) -> float:
    position = (len(ordered_values) - 1) * percentile
    lower = int(position)
    upper = min(lower + 1, len(ordered_values) - 1)
    fraction = position - lower
    return ordered_values[lower] + (ordered_values[upper] - ordered_values[lower]) * fraction
