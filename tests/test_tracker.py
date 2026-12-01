"""Tests for the Tracker wrapper: export and high level helpers."""

import json

import pytest

from experiment_tracker.tracker import Tracker


def test_export_json_round_trip(seeded_tracker):
    text = seeded_tracker.export_json("boq-rates")
    data = json.loads(text)
    assert len(data) == 3
    by_name = {run["name"]: run for run in data}
    assert by_name["ridge-alpha-0.1"]["metrics"]["mae"] == 12.22
    assert by_name["ridge-alpha-1.0"]["metrics"]["r2"] == 0.989


def test_export_csv_has_flat_columns(seeded_tracker):
    text = seeded_tracker.export_csv("boq-rates")
    lines = text.strip().splitlines()
    header = lines[0].split(",")
    assert "param.alpha" in header
    assert "metric.mae" in header
    assert "metric.r2" in header
    assert len(lines) == 4  # header plus three runs


def test_export_csv_empty_experiment(tracker):
    text = tracker.export_csv("nothing")
    assert text.strip().splitlines()[0].startswith("id,experiment")


def test_best_through_tracker(seeded_tracker):
    run, value = seeded_tracker.best("boq-rates", "mae", "lower")
    assert run["name"] == "ridge-alpha-0.1"
    assert value == 12.22
    run, value = seeded_tracker.best("boq-rates", "r2", "higher")
    assert run["name"] == "ridge-alpha-0.1"
    assert value == 0.996


def test_best_returns_none_when_metric_missing(seeded_tracker):
    assert seeded_tracker.best("boq-rates", "accuracy", "higher") is None


def test_summary_through_tracker(seeded_tracker):
    summary = seeded_tracker.summary("boq-rates", "mae")
    assert summary["count"] == 3
    assert summary["min"] == 12.22
    assert summary["max"] == 18.91
    assert summary["mean"] == pytest.approx(15.1667, abs=0.0001)


def test_experiments_through_tracker(seeded_tracker):
    seeded_tracker.log("concrete-strength", "gbm", {}, {"mae": 3.39})
    assert seeded_tracker.experiments() == ["boq-rates", "concrete-strength"]


def test_tracker_as_context_manager(tmp_path):
    db_path = tmp_path / "ctx.db"
    with Tracker(db_path) as tracker:
        tracker.log("exp", "run", {}, {"mae": 1.0})
    with Tracker(db_path) as tracker:
        assert tracker.store.count_runs() == 1


def test_log_returns_id_and_get_round_trip(tracker):
    run_id = tracker.log("exp", "run", {"alpha": 2}, {"mae": 7.5},
                         data_version="v2", notes="hello")
    run = tracker.get(run_id)
    assert run["name"] == "run"
    assert run["params"] == {"alpha": 2}
    assert run["data_version"] == "v2"
    assert run["notes"] == "hello"
