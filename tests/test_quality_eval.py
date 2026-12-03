"""Regression tests for project quality metrics and their denominator semantics."""

import pytest

from app.quality_eval import (
    score_grounded_answers,
    score_invoice_fields,
    score_ocr_text,
    score_tool_execution,
    summarize_service_observations,
)
from scripts.evaluate_quality import evaluate_payload


def test_ocr_metrics_use_corpus_error_rates_and_unicode_normalization() -> None:
    result = score_ocr_text(
        ["Tổng thanh toán 125.000 đồng", "Cà phê sữa"],
        ["Tong thanh toan 125.000 dong", "Cà phê sữa"],
    )

    assert result["sample_count"] == 2
    assert 0 < result["character_error_rate"] < 1
    assert 0 < result["word_error_rate"] < 1
    assert result["normalized_exact_match"] == 0.5


@pytest.mark.parametrize(
    ("references", "predictions"),
    [([], []), (["one"], []), ([], ["one"])],
)
def test_ocr_metrics_reject_empty_or_unaligned_samples(references, predictions) -> None:
    with pytest.raises(ValueError):
        score_ocr_text(references, predictions)


def test_invoice_metric_normalizes_currency_and_reports_field_and_document_quality() -> None:
    result = score_invoice_fields(
        [
            {"vendor": "Home Depot", "total": 1250000, "date": "2026-12-01"},
            {"vendor": "Market", "total": 98000},
        ],
        [
            {"vendor": "home depot", "total": "1.250.000 ₫", "date": "2026-12-01"},
            {"vendor": "Market", "total": "89,000 VND"},
        ],
    )

    assert result["field_accuracy"] == {"date": 1.0, "total": 0.5, "vendor": 1.0}
    assert result["macro_field_accuracy"] == 0.8333
    assert result["document_exact_match"] == 0.5


def test_grounded_answer_metrics_separate_facts_citations_and_abstentions() -> None:
    result = score_grounded_answers(
        [
            {
                "answer": "The allowance is 400000 VND per day.",
                "required_facts": ["400000 VND", "per day"],
                "unsupported_claims": ["free hotel"],
                "expected_sources": ["travel:p1"],
                "cited_sources": ["travel:p1", "unrelated:p1"],
            },
            {
                "answer": "I cannot verify that from the provided documents.",
                "required_facts": [],
                "unsupported_claims": [],
                "expected_sources": [],
                "cited_sources": [],
                "must_abstain": True,
                "abstained": True,
            },
            {
                "answer": "The laptop arrives on the first working day.",
                "required_facts": ["first working day"],
                "unsupported_claims": [],
                "expected_sources": ["onboarding:p1"],
                "cited_sources": [],
                "must_abstain": False,
                "abstained": True,
            },
        ]
    )

    assert result["required_fact_recall"] == 1.0
    assert result["unsupported_claim_rate"] == 0.0
    assert result["citation_precision"] == 0.5
    assert result["citation_recall"] == 0.5
    assert result["citation_f1"] == 0.5
    assert result["abstention_accuracy"] == 0.6667
    assert result["abstention_precision"] == 0.5
    assert result["abstention_recall"] == 1.0
    assert result["false_abstention_count"] == 1


def test_grounded_metrics_count_present_unsupported_claims_over_labeled_claims() -> None:
    result = score_grounded_answers(
        [
            {"answer": "The system has 99 workers.", "unsupported_claims": ["99 workers"]},
            {"answer": "Cannot verify", "unsupported_claims": ["99 workers"]},
        ]
    )

    assert result["unsupported_claim_rate"] == 0.5
    assert result["unsupported_claim_count"] == 1
    assert result["labeled_claim_count"] == 2


def test_service_metrics_report_tail_latency_success_cost_and_throughput() -> None:
    result = summarize_service_observations(
        [100, 200, 500, 1000],
        costs_usd=[0.001, 0.002, 0.0, 0.001],
        errors=[False, False, True, False],
        elapsed_seconds=2,
    )

    assert result == {
        "request_count": 4,
        "latency_mean_ms": 450.0,
        "latency_p50_ms": 200,
        "latency_p95_ms": 1000,
        "error_rate": 0.25,
        "success_rate": 0.75,
        "mean_cost_usd": 0.001,
        "throughput_requests_per_second": 2.0,
    }


@pytest.mark.parametrize(
    "options",
    [
        {"durations_ms": []},
        {"durations_ms": [1, -1]},
        {"durations_ms": [float("nan")]},
        {"durations_ms": [1], "costs_usd": [0.1, 0.2]},
        {"durations_ms": [1], "elapsed_seconds": 0},
    ],
)
def test_service_metrics_reject_invalid_measurements(options) -> None:
    with pytest.raises(ValueError):
        summarize_service_observations(**options)


def test_tool_execution_metrics_include_failure_timeout_and_bad_arguments() -> None:
    result = score_tool_execution(
        [
            {"succeeded": True, "arguments_valid": True, "timed_out": False},
            {"succeeded": False, "arguments_valid": False, "timed_out": True},
            {"succeeded": True, "arguments_valid": True, "timed_out": False},
        ]
    )

    assert result == {
        "case_count": 3,
        "execution_success_rate": 0.6667,
        "argument_validity_rate": 0.6667,
        "timeout_rate": 0.3333,
    }


def test_quality_cli_payload_can_score_multiple_metric_groups() -> None:
    report = evaluate_payload(
        {
            "ocr": {"references": ["total 100"], "predictions": ["total 100"]},
            "tool_execution": [{"succeeded": True, "arguments_valid": True, "timed_out": False}],
        }
    )

    assert report["status"] == "complete"
    assert report["case_counts"] == {"ocr": 1, "tool_execution": 1}
    assert report["metrics"]["ocr"]["character_error_rate"] == 0.0


def test_quality_cli_payload_requires_at_least_one_metric_group() -> None:
    with pytest.raises(ValueError, match="at least one"):
        evaluate_payload({})
