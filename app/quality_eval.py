"""Offline metric helpers for answer, OCR, tool execution, and service evaluations."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return round(numerator / denominator, 4) if denominator else 0.0


def _normalize_text(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).casefold()
    return " ".join(re.findall(r"\w+", normalized, flags=re.UNICODE))


def _edit_distance(left: Sequence[Any], right: Sequence[Any]) -> int:
    previous = list(range(len(right) + 1))
    for row, left_item in enumerate(left, start=1):
        current = [row]
        for column, right_item in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (left_item != right_item),
                )
            )
        previous = current
    return previous[-1]


def score_ocr_text(references: Sequence[str], predictions: Sequence[str]) -> dict[str, Any]:
    """Compute corpus character/word error rates; strings must be aligned case by case."""

    if not references or len(references) != len(predictions):
        raise ValueError("OCR references and predictions must be nonempty and equally sized.")
    char_errors = char_count = word_errors = word_count = exact = 0
    for reference, prediction in zip(references, predictions, strict=True):
        ref = _normalize_text(reference)
        pred = _normalize_text(prediction)
        ref_chars, pred_chars = list(ref.replace(" ", "")), list(pred.replace(" ", ""))
        ref_words, pred_words = ref.split(), pred.split()
        char_errors += _edit_distance(ref_chars, pred_chars)
        char_count += len(ref_chars)
        word_errors += _edit_distance(ref_words, pred_words)
        word_count += len(ref_words)
        exact += ref == pred
    return {
        "sample_count": len(references),
        "character_error_rate": _ratio(char_errors, char_count),
        "word_error_rate": _ratio(word_errors, word_count),
        "normalized_exact_match": _ratio(exact, len(references)),
    }


def score_invoice_fields(
    references: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Score field-level extraction using normalized exact match and document exact match."""

    if not references or len(references) != len(predictions):
        raise ValueError("Invoice references and predictions must be nonempty and aligned.")
    fields = sorted({field for row in references for field in row})
    correct = {field: 0 for field in fields}
    total = {field: 0 for field in fields}
    exact_documents = 0
    for reference, prediction in zip(references, predictions, strict=True):
        row_matches = []
        for field in fields:
            if field not in reference:
                continue
            total[field] += 1
            matched = _normalize_field(field, reference[field]) == _normalize_field(
                field, prediction.get(field)
            )
            correct[field] += int(matched)
            row_matches.append(matched)
        exact_documents += bool(row_matches) and all(row_matches)
    field_accuracy = {field: _ratio(correct[field], total[field]) for field in fields}
    return {
        "document_count": len(references),
        "field_accuracy": field_accuracy,
        "macro_field_accuracy": _ratio(sum(field_accuracy.values()), len(field_accuracy)),
        "document_exact_match": _ratio(exact_documents, len(references)),
        "field_counts": total,
    }


_AMOUNT_FIELD = re.compile(r"(?:amount|total|subtotal|tax|price|payment|due|paid|balance)", re.I)


def _normalize_field(field: str, value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return format(value, ".12g")
    text = str(value)
    if _AMOUNT_FIELD.search(field):
        # Treat common currency symbols and grouping separators as presentation only.
        numeric = re.sub(r"[^\d,.-]", "", text)
        if numeric:
            if "," in numeric and "." in numeric:
                decimal = "." if numeric.rfind(".") > numeric.rfind(",") else ","
                grouping = "," if decimal == "." else "."
                numeric = numeric.replace(grouping, "").replace(decimal, ".")
            elif numeric.count(".") > 1 and all(
                len(group) == 3 for group in numeric.split(".")[1:]
            ):
                numeric = numeric.replace(".", "")
            elif numeric.count(",") == 1 and len(numeric.rsplit(",", 1)[1]) <= 2:
                numeric = numeric.replace(",", ".")
            else:
                numeric = numeric.replace(",", "")
            try:
                return format(float(numeric), ".12g")
            except ValueError:
                pass
    return _normalize_text(str(value))


def score_grounded_answers(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score manually labeled required facts, unsupported claims, and citation coverage.

    Rows contain required_facts, answer, unsupported_claims and source citations. Labels must be
    human-reviewed; this lexical metric is not an LLM judge.
    """

    if not results:
        raise ValueError("At least one answer result is required.")
    fact_total = fact_found = unsupported_total = unsupported_found = 0
    citation_total = citation_found = 0
    answerable = abstention_correct = abstention_total = 0
    predicted_abstentions = true_abstentions = false_abstentions = 0
    true_non_abstentions = 0
    citation_predicted = 0
    for row in results:
        answer = _normalize_text(str(row.get("answer", "")))
        required = [_normalize_text(str(fact)) for fact in row.get("required_facts", [])]
        unsupported = [_normalize_text(str(claim)) for claim in row.get("unsupported_claims", [])]
        expected_sources = set(row.get("expected_sources", []))
        citations = set(row.get("cited_sources", []))
        fact_total += len(required)
        fact_found += sum(bool(fact) and fact in answer for fact in required)
        unsupported_total += len(unsupported)
        unsupported_found += sum(bool(claim) and claim in answer for claim in unsupported)
        citation_total += len(expected_sources)
        citation_found += len(expected_sources & citations)
        citation_predicted += len(citations)
        if required:
            answerable += 1
        must_abstain = bool(row.get("must_abstain", not required))
        abstained = bool(row.get("abstained", not answer.strip()))
        predicted_abstentions += int(abstained)
        true_abstentions += int(must_abstain)
        false_abstentions += int(abstained and not must_abstain)
        true_non_abstentions += int(not must_abstain and not abstained)
        if must_abstain:
            abstention_total += 1
            abstention_correct += int(abstained)
    abstention_true_positive = abstention_correct
    abstention_false_negative = true_abstentions - abstention_true_positive
    return {
        "case_count": len(results),
        "required_fact_recall": _ratio(fact_found, fact_total),
        "unsupported_claim_rate": _ratio(unsupported_found, unsupported_total),
        "unsupported_claim_count": unsupported_found,
        "labeled_claim_count": unsupported_total,
        "citation_recall": _ratio(citation_found, citation_total),
        "citation_precision": _ratio(citation_found, citation_predicted),
        "citation_f1": _ratio(
            2 * citation_found,
            citation_total + citation_predicted,
        ),
        "answerable_case_count": answerable,
        "abstention_accuracy": _ratio(
            abstention_true_positive + true_non_abstentions,
            len(results),
        ),
        "abstention_case_count": abstention_total,
        "abstention_precision": _ratio(
            abstention_true_positive,
            predicted_abstentions,
        ),
        "abstention_recall": _ratio(abstention_true_positive, true_abstentions),
        "false_abstention_count": false_abstentions,
        "missed_abstention_count": abstention_false_negative,
    }


def summarize_service_observations(
    durations_ms: Sequence[float],
    *,
    costs_usd: Sequence[float] = (),
    errors: Sequence[bool] = (),
    elapsed_seconds: float | None = None,
) -> dict[str, Any]:
    """Summarize request latency, cost and error rate without hiding failed observations."""

    if not durations_ms or any(not math.isfinite(value) or value < 0 for value in durations_ms):
        raise ValueError("Finite, nonnegative request durations are required.")
    if costs_usd and len(costs_usd) != len(durations_ms):
        raise ValueError("Cost observations must align with durations.")
    if errors and len(errors) != len(durations_ms):
        raise ValueError("Error observations must align with durations.")
    if elapsed_seconds is not None and (not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0):
        raise ValueError("Elapsed seconds must be finite and positive.")
    ordered = sorted(durations_ms)

    def percentile(p: float) -> float:
        return ordered[min(len(ordered) - 1, math.ceil(p * len(ordered)) - 1)]

    return {
        "request_count": len(ordered),
        "latency_mean_ms": round(sum(ordered) / len(ordered), 2),
        "latency_p50_ms": round(percentile(0.50), 2),
        "latency_p95_ms": round(percentile(0.95), 2),
        "error_rate": _ratio(sum(errors), len(ordered)) if errors else None,
        "success_rate": _ratio(len(ordered) - sum(errors), len(ordered)) if errors else None,
        "mean_cost_usd": round(sum(costs_usd) / len(costs_usd), 6) if costs_usd else None,
        "throughput_requests_per_second": (
            round(len(ordered) / elapsed_seconds, 4) if elapsed_seconds else None
        ),
    }


def score_tool_execution(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Score end-to-end tool execution and argument validity from labeled observations."""

    if not results:
        raise ValueError("At least one tool execution observation is required.")
    succeeded = sum(bool(row.get("succeeded")) for row in results)
    arguments_valid = sum(bool(row.get("arguments_valid")) for row in results)
    timed_out = sum(bool(row.get("timed_out")) for row in results)
    return {
        "case_count": len(results),
        "execution_success_rate": _ratio(succeeded, len(results)),
        "argument_validity_rate": _ratio(arguments_valid, len(results)),
        "timeout_rate": _ratio(timed_out, len(results)),
    }
