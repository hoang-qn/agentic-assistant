"""Score offline answer, OCR, invoice, tool-execution, and service observations from JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.quality_eval import (
    score_grounded_answers,
    score_invoice_fields,
    score_ocr_text,
    score_tool_execution,
    summarize_service_observations,
)


def evaluate_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and score supplied labeled observations without making provider calls."""

    report: dict[str, Any] = {"status": "complete", "metrics": {}}
    sections = {
        "grounded_answers": lambda rows: score_grounded_answers(rows),
        "tool_execution": lambda rows: score_tool_execution(rows),
    }
    for key, scorer in sections.items():
        if key in payload:
            report["metrics"][key] = scorer(payload[key])

    if "ocr" in payload:
        ocr = payload["ocr"]
        report["metrics"]["ocr"] = score_ocr_text(ocr["references"], ocr["predictions"])
    if "invoice_fields" in payload:
        invoices = payload["invoice_fields"]
        report["metrics"]["invoice_fields"] = score_invoice_fields(
            invoices["references"], invoices["predictions"]
        )
    if "service" in payload:
        service = payload["service"]
        report["metrics"]["service"] = summarize_service_observations(
            service["durations_ms"],
            costs_usd=service.get("costs_usd", ()),
            errors=service.get("errors", ()),
            elapsed_seconds=service.get("elapsed_seconds"),
        )
    if not report["metrics"]:
        raise ValueError("Input must include at least one supported evaluation section.")
    report["case_counts"] = {
        key: metric.get("case_count", metric.get("sample_count", metric.get("document_count")))
        for key, metric in report["metrics"].items()
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON containing aligned labels and predictions.")
    parser.add_argument("--output", type=Path, help="Optional report path; stdout by default.")
    arguments = parser.parse_args()
    payload = json.loads(arguments.input.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        parser.error("The JSON root must be an object.")
    report = json.dumps(evaluate_payload(payload), ensure_ascii=False, indent=2) + "\n"
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
