"""Small, reproducible retrieval metrics for the local RAG evaluation set."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import monotonic
from typing import Any

from app.rag import RetrievedChunk

SourceKey = tuple[str, int | None]
Search = Callable[[str, int], list[RetrievedChunk]]


@dataclass(frozen=True)
class RetrievalCase:
    """One retrieval question and its expected document/page evidence."""

    name: str
    query: str
    expected_sources: frozenset[SourceKey]
    required_evidence: tuple[str, ...] = ()
    category: str = "unspecified"

    @property
    def must_abstain(self) -> bool:
        return not self.expected_sources


def evaluate_retrieval(
    cases: Sequence[RetrievalCase],
    search: Search,
    *,
    k_values: tuple[int, ...] = (1, 3, 5),
    relevance_threshold: float = 0.35,
) -> dict[str, Any]:
    """Measure retrieval recall, MRR, citation source accuracy, evidence, and abstention."""

    if not cases or not k_values or any(k < 1 for k in k_values):
        raise ValueError("Evaluation cases and positive cutoff values are required.")
    case_results = []
    positive_cases = 0
    recall_totals = {k: 0.0 for k in k_values}
    reciprocal_rank_total = 0.0
    citation_precision_totals = {k: 0.0 for k in k_values}
    evidence_matches = 0
    evidence_total = 0
    abstention_correct = 0
    abstention_total = 0
    search_durations_ms: list[float] = []

    for case in cases:
        started_at = monotonic()
        hits = search(case.query, max(k_values))
        search_durations_ms.append((monotonic() - started_at) * 1000)
        hit_sources = [(hit.document_id, hit.page) for hit in hits]
        if case.must_abstain:
            abstention_total += 1
            confident_hit = any(
                hit.dense_score is not None and hit.dense_score >= relevance_threshold
                for hit in hits
            )
            abstained = not confident_hit
            abstention_correct += int(abstained)
            case_results.append(
                {
                    "name": case.name,
                    "category": case.category,
                    "retrieved": hit_sources,
                    "scores": [
                        {
                            "dense": hit.dense_score,
                            "sparse": hit.sparse_score,
                            "rerank": hit.rerank_score,
                        }
                        for hit in hits
                    ],
                    "abstained": abstained,
                }
            )
            continue

        positive_cases += 1
        for cutoff in k_values:
            retrieved_at_k = hit_sources[:cutoff]
            found = len(set(retrieved_at_k) & case.expected_sources)
            recall_totals[cutoff] += found / len(case.expected_sources)
            citation_precision_totals[cutoff] += (
                found / len(retrieved_at_k) if retrieved_at_k else 0.0
            )
        first_relevant_rank = next(
            (
                rank
                for rank, source in enumerate(hit_sources, start=1)
                if source in case.expected_sources
            ),
            None,
        )
        reciprocal_rank_total += 1 / first_relevant_rank if first_relevant_rank else 0.0
        evidence_text = "\n".join(hit.text.casefold() for hit in hits)
        evidence_matches += sum(
            phrase.casefold() in evidence_text for phrase in case.required_evidence
        )
        evidence_total += len(case.required_evidence)
        case_results.append(
            {
                "name": case.name,
                "category": case.category,
                "retrieved": hit_sources,
                "scores": [
                    {
                        "dense": hit.dense_score,
                        "sparse": hit.sparse_score,
                        "rerank": hit.rerank_score,
                    }
                    for hit in hits
                ],
                "expected": sorted(case.expected_sources, key=lambda item: (item[0], item[1] or 0)),
                "first_relevant_rank": first_relevant_rank,
                "evidence_supported": all(
                    phrase.casefold() in evidence_text for phrase in case.required_evidence
                ),
            }
        )

    metrics: dict[str, Any] = {
        f"recall_at_{cutoff}": round(total / positive_cases, 4) if positive_cases else None
        for cutoff, total in recall_totals.items()
    }
    metrics.update(
        {
            "mrr": round(reciprocal_rank_total / positive_cases, 4) if positive_cases else None,
            "answer_evidence_coverage": (
                round(evidence_matches / evidence_total, 4) if evidence_total else None
            ),
            "abstention_accuracy": (
                round(abstention_correct / abstention_total, 4) if abstention_total else None
            ),
        }
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for result in case_results:
        grouped.setdefault(str(result["category"]), []).append(result)
    category_metrics: dict[str, dict[str, float | int | None]] = {}
    for category, rows in sorted(grouped.items()):
        positives = [row for row in rows if "expected" in row]
        negatives = [row for row in rows if "expected" not in row]
        category_metrics[category] = {
            "case_count": len(rows),
            "positive_case_count": len(positives),
            "recall_at_5": (
                round(
                    sum(
                        len(set(row["retrieved"][:5]) & set(map(tuple, row["expected"])))
                        / len(row["expected"])
                        for row in positives
                    )
                    / len(positives),
                    4,
                )
                if positives
                else None
            ),
            "evidence_coverage": (
                round(sum(bool(row["evidence_supported"]) for row in positives) / len(positives), 4)
                if positives
                else None
            ),
            "abstention_accuracy": (
                round(sum(bool(row["abstained"]) for row in negatives) / len(negatives), 4)
                if negatives
                else None
            ),
        }
    metrics["category_metrics"] = category_metrics
    ordered_durations = sorted(search_durations_ms)
    metrics["search_latency_mean_ms"] = round(sum(ordered_durations) / len(ordered_durations), 2)
    metrics["search_latency_p95_ms"] = round(
        ordered_durations[min(len(ordered_durations) - 1, int(len(ordered_durations) * 0.95))],
        2,
    )
    metrics.update(
        {
            f"citation_precision_at_{cutoff}": (
                round(total / positive_cases, 4) if positive_cases else None
            )
            for cutoff, total in citation_precision_totals.items()
        }
    )
    return {"metrics": metrics, "cases": case_results}
