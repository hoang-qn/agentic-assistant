"""Protect the larger router benchmark from duplicate or invalid labels."""

from dataclasses import replace

import pytest

from benchmarks import router_fixture


def test_router_fixture_has_balanced_categories_and_disjoint_holdout() -> None:
    metadata = router_fixture.validate_fixture()
    assert metadata["case_count"] == 72
    assert metadata["categories"] == {
        category: 12
        for category in ("answer", "calculation", "time", "external", "web", "document")
    }
    assert metadata["holdout_count"] == 18
    dev_names = {case.name for case in router_fixture.evaluation_cases("dev")}
    holdout_names = {case.name for case in router_fixture.evaluation_cases("holdout")}
    assert len(dev_names) == 54
    assert len(holdout_names) == 18
    assert dev_names.isdisjoint(holdout_names)


def test_router_fixture_rejects_unknown_tool(monkeypatch) -> None:
    original = router_fixture.CASES[2]
    incorrect = replace(original, acceptable_tools=(frozenset({"imaginary_tool"}),))
    cases = tuple(
        incorrect if case.name == original.name else case for case in router_fixture.CASES
    )
    monkeypatch.setattr(router_fixture, "CASES", cases)
    with pytest.raises(ValueError, match="Unknown tool label"):
        router_fixture.validate_fixture()
