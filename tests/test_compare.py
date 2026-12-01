"""Tests for ranking runs and picking the best."""

import pytest

from experiment_tracker.compare import (
    best_run,
    compare_table,
    metric_summary,
    ranked_runs,
)


def _run(run_id, name, metrics, created_at="2026-12-01 00:00:00"):
    return {"id": run_id, "name": name, "metrics": metrics,
            "status": "completed", "created_at": created_at}


def test_ranked_lower_is_better():
    runs = [
        _run(1, "a", {"mae": 18.91}),
        _run(2, "b", {"mae": 12.22}),
        _run(3, "c", {"mae": 14.37}),
    ]
    ranked = ranked_runs(runs, "mae", "lower")
    assert [r["name"] for r, _ in ranked] == ["b", "c", "a"]
    assert ranked[0][1] == 12.22


def test_ranked_higher_is_better():
    runs = [
        _run(1, "a", {"r2": 0.982}),
        _run(2, "b", {"r2": 0.996}),
        _run(3, "c", {"r2": 0.989}),
    ]
    ranked = ranked_runs(runs, "r2", "higher")
    assert [r["name"] for r, _ in ranked] == ["b", "c", "a"]


def test_ranked_skips_runs_without_the_metric():
    runs = [
        _run(1, "a", {"mae": 10.0}),
        _run(2, "b", {}),
        _run(3, "c", {"mae": 5.0}),
    ]
    ranked = ranked_runs(runs, "mae", "lower")
    assert [r["name"] for r, _ in ranked] == ["c", "a"]


def test_ranked_ties_go_to_the_earliest_run():
    runs = [
        _run(1, "later", {"mae": 5.0}, created_at="2026-12-01 00:00:02"),
        _run(2, "earlier", {"mae": 5.0}, created_at="2026-12-01 00:00:01"),
    ]
    ranked = ranked_runs(runs, "mae", "lower")
    assert ranked[0][0]["name"] == "earlier"
    ranked_high = ranked_runs(runs, "mae", "higher")
    assert ranked_high[0][0]["name"] == "earlier"


def test_ranked_bad_direction_rejected():
    with pytest.raises(ValueError):
        ranked_runs([], "mae", "sideways")


def test_best_run_returns_none_when_no_metric():
    assert best_run([_run(1, "a", {})], "mae", "lower") is None
    assert best_run([], "mae", "lower") is None


def test_best_run_picks_the_winner():
    runs = [_run(1, "a", {"mae": 9.0}), _run(2, "b", {"mae": 3.0})]
    run, value = best_run(runs, "mae", "lower")
    assert run["name"] == "b"
    assert value == 3.0


def test_compare_table_marks_best_and_differences():
    runs = [
        _run(1, "a", {"mae": 12.22}),
        _run(2, "b", {"mae": 14.37}),
    ]
    rows = compare_table(runs, "mae", "lower")
    assert rows[0]["rank"] == 1
    assert rows[0]["diff_from_best"] == 0
    assert rows[0]["pct_from_best"] == 0
    assert rows[1]["rank"] == 2
    assert rows[1]["diff_from_best"] == pytest.approx(2.15)
    assert rows[1]["pct_from_best"] == pytest.approx(17.59, abs=0.01)


def test_compare_table_lists_missing_metric_last():
    runs = [_run(1, "a", {"mae": 5.0}), _run(2, "b", {})]
    rows = compare_table(runs, "mae", "lower")
    assert rows[0]["name"] == "a"
    assert rows[1]["name"] == "b"
    assert rows[1]["value"] is None
    assert rows[1]["rank"] is None


def test_compare_table_empty_when_nothing_reported():
    rows = compare_table([_run(1, "a", {})], "mae", "lower")
    assert len(rows) == 1
    assert rows[0]["value"] is None


def test_metric_summary():
    runs = [
        _run(1, "a", {"mae": 10.0}),
        _run(2, "b", {"mae": 20.0}),
        _run(3, "c", {}),
    ]
    summary = metric_summary(runs, "mae")
    assert summary == {"count": 2, "min": 10.0, "max": 20.0, "mean": 15.0}


def test_metric_summary_none_when_missing():
    assert metric_summary([_run(1, "a", {})], "mae") is None
