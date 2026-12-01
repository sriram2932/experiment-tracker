"""Tests for the SQLite store."""

import pytest

from experiment_tracker.store import RunStore


def test_add_and_get_run(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.add_run(
        "boq-rates", "ridge-alpha-0.1",
        {"alpha": 0.1}, {"mae": 12.22, "r2": 0.996},
        duration_seconds=38.4, data_version="v1",
        code_version="abc1234", notes="first run")
    run = store.get_run(run_id)
    assert run["id"] == run_id
    assert run["experiment"] == "boq-rates"
    assert run["name"] == "ridge-alpha-0.1"
    assert run["params"] == {"alpha": 0.1}
    assert run["metrics"] == {"mae": 12.22, "r2": 0.996}
    assert run["status"] == "completed"
    assert run["duration_seconds"] == 38.4
    assert run["data_version"] == "v1"
    assert run["code_version"] == "abc1234"
    assert run["notes"] == "first run"
    assert run["created_at"]
    store.close()


def test_get_missing_run_returns_none(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    assert store.get_run(999) is None
    store.close()


def test_list_runs_newest_first(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    first = store.add_run("exp", "run-one", {}, {"mae": 5.0})
    second = store.add_run("exp", "run-two", {}, {"mae": 4.0})
    runs = store.list_runs()
    assert [r["id"] for r in runs] == [second, first]
    store.close()


def test_list_runs_filters_by_experiment(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    store.add_run("exp-a", "run-a", {}, {"mae": 5.0})
    store.add_run("exp-b", "run-b", {}, {"mae": 4.0})
    runs = store.list_runs(experiment="exp-b")
    assert len(runs) == 1
    assert runs[0]["name"] == "run-b"
    store.close()


def test_list_runs_filters_by_status(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    store.add_run("exp", "good", {}, {"mae": 5.0}, status="completed")
    store.add_run("exp", "bad", {}, {}, status="failed")
    runs = store.list_runs(status="failed")
    assert len(runs) == 1
    assert runs[0]["name"] == "bad"
    store.close()


def test_list_experiments(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    store.add_run("zebra", "r1", {}, {})
    store.add_run("alpha", "r2", {}, {})
    store.add_run("zebra", "r3", {}, {})
    assert store.list_experiments() == ["alpha", "zebra"]
    store.close()


def test_delete_run(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.add_run("exp", "to-delete", {}, {"mae": 1.0})
    assert store.delete_run(run_id) is True
    assert store.get_run(run_id) is None
    assert store.delete_run(run_id) is False
    store.close()


def test_count_runs(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    assert store.count_runs() == 0
    store.add_run("exp-a", "r1", {}, {})
    store.add_run("exp-a", "r2", {}, {})
    store.add_run("exp-b", "r3", {}, {})
    assert store.count_runs() == 3
    assert store.count_runs("exp-a") == 2
    store.close()


def test_empty_experiment_name_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("", "run", {}, {})
    with pytest.raises(ValueError):
        store.add_run("  ", "run", {}, {})
    store.close()


def test_empty_run_name_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("exp", "", {}, {})
    store.close()


def test_bad_status_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("exp", "run", {}, {}, status="weird")
    store.close()


def test_non_numeric_metric_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("exp", "run", {}, {"mae": "low"})
    with pytest.raises(ValueError):
        store.add_run("exp", "run", {}, {"mae": True})
    store.close()


def test_non_dict_params_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("exp", "run", ["alpha"], {})
    store.close()


def test_negative_duration_rejected(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(ValueError):
        store.add_run("exp", "run", {}, {}, duration_seconds=-1)
    store.close()


def test_store_reopens_existing_database(tmp_path):
    db_path = tmp_path / "runs.db"
    store = RunStore(db_path)
    run_id = store.add_run("exp", "run", {"alpha": 1}, {"mae": 2.0})
    store.close()
    store = RunStore(db_path)
    assert store.get_run(run_id)["name"] == "run"
    assert store.count_runs() == 1
    store.close()
