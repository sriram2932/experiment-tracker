"""End to end test: the demo script trains real models and logs them."""

import subprocess
import sys
from pathlib import Path

from experiment_tracker import Tracker

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_demo_trains_and_logs_five_runs(tmp_path):
    db_path = tmp_path / "demo.db"
    result = subprocess.run(
        [sys.executable, "examples/demo_train.py", "--db", str(db_path)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr
    assert "Training ridge regression" in result.stdout
    with Tracker(db_path) as tracker:
        runs = tracker.runs("ridge-demo")
        assert len(runs) == 5
        alphas = sorted(run["params"]["alpha"] for run in runs)
        assert alphas == [0.01, 0.1, 1.0, 10.0, 100.0]
        for run in runs:
            assert run["metrics"]["cv_mae"] > 0
            assert run["metrics"]["test_mae"] > 0
            assert -1.0 <= run["metrics"]["test_r2"] <= 1.0
        best, value = tracker.best("ridge-demo", "cv_mae", "lower")
        assert best is not None
        assert value == min(r["metrics"]["cv_mae"] for r in runs)


def test_demo_is_deterministic(tmp_path):
    db_one = tmp_path / "one.db"
    db_two = tmp_path / "two.db"
    for db_path in (db_one, db_two):
        result = subprocess.run(
            [sys.executable, "examples/demo_train.py", "--db", str(db_path)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
        assert result.returncode == 0, result.stderr
    with Tracker(db_one) as first, Tracker(db_two) as second:
        first_runs = sorted(first.runs("ridge-demo"), key=lambda r: r["name"])
        second_runs = sorted(second.runs("ridge-demo"), key=lambda r: r["name"])
        for a, b in zip(first_runs, second_runs):
            assert a["metrics"] == b["metrics"]
