"""Shared fixtures for the experiment tracker tests."""

import pytest

from experiment_tracker import Tracker


@pytest.fixture
def tracker(tmp_path):
    """A tracker backed by a throwaway database."""
    db_path = tmp_path / "test.db"
    with Tracker(db_path) as tr:
        yield tr


@pytest.fixture
def seeded_tracker(tracker):
    """A tracker with three runs in one experiment, ready to compare."""
    tracker.log("boq-rates", "ridge-alpha-0.01",
                {"alpha": 0.01}, {"mae": 18.91, "r2": 0.982})
    tracker.log("boq-rates", "ridge-alpha-0.1",
                {"alpha": 0.1}, {"mae": 12.22, "r2": 0.996})
    tracker.log("boq-rates", "ridge-alpha-1.0",
                {"alpha": 1.0}, {"mae": 14.37, "r2": 0.989})
    return tracker
