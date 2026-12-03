# Quality benchmarks

This offline benchmark tests whether retrieval finds the pages needed to answer a question. It
does not call Gemini, Tavily, or the deployed service. The six documents and all people, policy,
and deployment facts in the fixture are synthetic; they are not claims about this project.

## Dataset and label review

The corpus has 6 English documents and 12 pages. There are 100 manually written questions:

| Category | Questions | What it tests |
| --- | ---: | --- |
| Single page | 40 | Locating a specific fact across each page |
| Multiple pages | 20 | Finding all pages needed to combine facts |
| Vietnamese question, English document | 20 | Cross-language retrieval |
| Unanswerable | 20 | Refusing to treat unrelated results as evidence |

Each answerable question names its relevant document/page IDs and exact evidence phrases. The
validator checks unique questions, source IDs, evidence on every cited page, category counts,
and a balanced 20-question holdout with 5 cases per category. Reports include a SHA-256 dataset
fingerprint so scores from changed fixtures are not compared as if they used the same data.
Incorrect labels fail before the evaluation starts. The 80 development questions can guide tuning;
use the holdout only for a
final comparison after parameters are fixed. Changes to questions or documents should include
manual review of whether an answer is truly supported and whether a negative question remains
unanswerable. Automated phrase checks cannot establish that semantic labels are correct.

## Run

```bash
uv run pytest -q tests/test_rag_fixture.py
uv run python -m scripts.evaluate_rag > reports/rag-all.json
uv run python -m scripts.evaluate_rag --split dev > reports/rag-dev.json
uv run python -m scripts.evaluate_rag --split holdout > reports/rag-holdout.json
```

The first run may download the embedding and reranker models. If the reranker model is unavailable,
`--methods base` runs dense and hybrid retrieval only. The runner uses an isolated temporary Chroma
index unless `--index-dir` is specified. `--model-cache-dir` selects a model cache. Reports contain
the split, case count, metrics, retrieved source IDs and scores for each question.

Review Recall@1/3/5, MRR, expected-evidence coverage, citation precision, abstention accuracy,
and latency. Positive-case metrics and negative-case abstention have different denominators.
`answer_evidence_coverage` measures whether retrieved text contains labeled phrases; it does not
score the generated answer. A good score on this synthetic corpus does not establish performance
on real uploaded documents, OCR errors, long files, or production traffic. Add a separate reviewed
real-document set before using benchmark numbers as a product quality claim.

## Tool routing benchmark

The second fixture has 72 manually labeled Vietnamese and English requests. It has twelve cases
each for direct answers, calculations, time, external structured data, public web search, and
documents. Eighteen cases are held out, three from each category. Cases list acceptable tool sets;
some document questions allow either direct document reading or knowledge-base search. The
validator rejects duplicate prompts, unknown tool names, mismatched answer/tool actions, and
unbalanced categories or holdout splits. These checks do not prove that a human label is
semantically correct; review new and changed cases before merging.

```bash
uv run pytest -q tests/test_router_fixture.py
uv run python -m scripts.evaluate_router --limit 1
uv run python -m scripts.evaluate_router > reports/router-all.json
uv run python -m scripts.evaluate_router --split dev > reports/router-dev.json
uv run python -m scripts.evaluate_router --split holdout > reports/router-holdout.json
```

The router evaluator calls the configured Gemini model and can consume quota. By default it runs
all 72 cases, including the reserved holdout. Use `--limit 1` for a smoke check, or `--split dev`
and `--split holdout` to report the two partitions separately. It stops at the first provider
error, marks partial runs incomplete, and never counts them as full quality runs. It evaluates
selection only; it does not execute tools or score final answers.

## Baseline and quality limits

The checked-in `reports/rag-base-60.json` is a historical offline baseline over the earlier
60-question fixture revision,
using the locally cached multilingual embedding model. Dense retrieval achieved Recall@5 of
0.9479; hybrid retrieval achieved 0.9896. Hybrid expected-evidence coverage was 0.9846, but
abstention accuracy was only 0.75 on the 12 unanswerable questions. The report includes per-case
retrieved pages and scores to inspect failures. It does not include the reranker because its model
was not cached for this run. The live router benchmark was not run during this change, so it has
no measured score in that historical report.

The CI gate checks fixture structure and regression tests. Treat model scores as observations,
not as a release pass: the small synthetic corpus can overstate retrieval quality, a 20-case
holdout still has wide uncertainty, and neither fixture measures final answer faithfulness. For a
credible deployment assessment, add independently reviewed questions from real documents,
including OCR errors and longer files, then measure answer correctness and citation support
separately. Do not add personal data or secrets to that set.

## Additional quality metrics

`app.quality_eval` and `scripts.evaluate_quality` add reusable scoring for end-to-end answer
grounding, OCR text, invoice fields, tool execution and service observations. The scorer accepts
recorded predictions plus reviewed labels, so it makes no Gemini, web-search or production calls.
This keeps those measurements separate from retrieval and router-selection scores.

Run it with `uv run python -m scripts.evaluate_quality eval-input.json --output reports/quality.json`.
The input is a JSON object containing one or more of `grounded_answers`, `ocr`, `invoice_fields`,
`tool_execution` or `service`. Each output/prediction must be aligned with its reference or labels.
For example:

```json
{
  "grounded_answers": [
    {
      "answer": "The daily meal allowance is 400,000 VND [1].",
      "required_facts": ["400,000 VND"],
      "unsupported_claims": [],
      "expected_sources": ["travel:p1"],
      "cited_sources": ["travel:p1"],
      "must_abstain": false,
      "abstained": false
    }
  ],
  "ocr": {"references": ["Total 125000"], "predictions": ["Total 125000"]},
  "invoice_fields": {
    "references": [{"vendor": "Store", "total": 125000}],
    "predictions": [{"vendor": "Store", "total": "125,000 VND"}]
  },
  "tool_execution": [
    {"succeeded": true, "arguments_valid": true, "timed_out": false}
  ],
  "service": {
    "durations_ms": [320, 410, 900],
    "errors": [false, false, false],
    "costs_usd": [0.001, 0.001, 0.002],
    "elapsed_seconds": 2
  }
}
```

Metrics include required-fact recall; citation precision, recall and F1; abstention accuracy,
precision and recall; labeled unsupported-claim rate; OCR corpus CER/WER/exact match; invoice
per-field accuracy and document exact match; tool success, argument validity and timeout rates;
and service mean/p50/p95 latency, success/error rate, throughput and mean cost. Unsupported claim
rate uses individually labeled claims as its denominator. Cost is reported only when observations
are supplied; missing cost data is not zero cost. These label-dependent metrics are not an automatic
truth judge. Review every reference, required fact, unsupported-claim label, citation ID and field.
Keep holdout examples out of tuning and include dataset fingerprint, split, case count, model/provider
and run date with any reported score. Invoice field scoring evaluates supplied predictions; it does
not imply an invoice parser is integrated into the product.
