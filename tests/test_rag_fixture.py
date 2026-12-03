"""Check the reviewed benchmark labels before any retrieval score is reported."""

from dataclasses import replace

import pytest

from app.rag import RetrievedChunk
from app.rag_eval import RetrievalCase, evaluate_retrieval
from benchmarks import rag_fixture


def test_rag_fixture_has_balanced_coverage_and_disjoint_holdout() -> None:
    metadata = rag_fixture.validate_fixture()
    assert metadata["case_count"] == 100
    assert metadata["page_count"] == 12
    assert metadata["holdout_categories"] == {
        "single": 5,
        "multi": 5,
        "cross_language": 5,
        "unanswerable": 5,
    }
    all_names = {case.name for case in rag_fixture.evaluation_cases()}
    dev_names = {case.name for case in rag_fixture.evaluation_cases("dev")}
    holdout_names = {case.name for case in rag_fixture.evaluation_cases("holdout")}
    assert len(dev_names) == 80
    assert len(holdout_names) == 20
    assert dev_names.isdisjoint(holdout_names)
    assert dev_names | holdout_names == all_names


def test_rag_fixture_rejects_evidence_not_found_on_cited_page(monkeypatch) -> None:
    incorrect = replace(rag_fixture.QUESTIONS[0], evidence=("nonexistent fact",))
    monkeypatch.setattr(rag_fixture, "QUESTIONS", (incorrect, *rag_fixture.QUESTIONS[1:]))
    with pytest.raises(ValueError, match="Evidence absent"):
        rag_fixture.validate_fixture()


def test_rag_fixture_rejects_extra_unsupported_citation(monkeypatch) -> None:
    original = next(q for q in rag_fixture.QUESTIONS if q.name == "leave_remote")
    incorrect = replace(
        original,
        sources=(*original.sources, ("b" * 32, 2)),
    )
    questions = tuple(incorrect if q.name == original.name else q for q in rag_fixture.QUESTIONS)
    monkeypatch.setattr(rag_fixture, "QUESTIONS", questions)
    with pytest.raises(ValueError, match="Cited page has no supporting evidence"):
        rag_fixture.validate_fixture()


def test_retrieval_metrics_include_per_category_quality_breakdown() -> None:
    cases = [
        RetrievalCase("positive", "find policy", frozenset({("doc-a", 1)}), ("30 days",), "single"),
        RetrievalCase("negative", "unknown fact", frozenset(), (), "unanswerable"),
    ]

    def search(query: str, _k: int):
        if query == "find policy":
            return [
                RetrievedChunk(
                    id="chunk-a",
                    document_id="doc-a",
                    filename="policy.md",
                    page=1,
                    chunk_index=0,
                    text="Review after 30 days.",
                    score=0.9,
                    dense_score=0.9,
                )
            ]
        return [
            RetrievedChunk(
                id="chunk-b",
                document_id="doc-b",
                filename="unrelated.md",
                page=1,
                chunk_index=0,
                text="No related evidence.",
                score=0.1,
                dense_score=0.1,
            )
        ]

    report = evaluate_retrieval(cases, search)

    assert report["metrics"]["category_metrics"] == {
        "single": {
            "case_count": 1,
            "positive_case_count": 1,
            "recall_at_5": 1.0,
            "evidence_coverage": 1.0,
            "abstention_accuracy": None,
        },
        "unanswerable": {
            "case_count": 1,
            "positive_case_count": 0,
            "recall_at_5": None,
            "evidence_coverage": None,
            "abstention_accuracy": 1.0,
        },
    }
