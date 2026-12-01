"""SQLite storage for experiment runs.

One table, one row per run. Hyperparameters and metrics are stored as
JSON text, so a run can carry any set of numbers without a schema change.
"""

import json
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment TEXT NOT NULL,
    name TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    duration_seconds REAL,
    data_version TEXT,
    code_version TEXT,
    notes TEXT,
    params_json TEXT NOT NULL DEFAULT '{}',
    metrics_json TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_runs_experiment ON runs (experiment);
CREATE INDEX IF NOT EXISTS idx_runs_created ON runs (created_at);
"""

VALID_STATUSES = {"completed", "failed", "running", "aborted"}


class RunStore:
    """Thin wrapper around a SQLite database of experiment runs."""

    def __init__(self, db_path):
        self.db_path = Path(db_path)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def add_run(self, experiment, name, params, metrics, status="completed",
                duration_seconds=None, data_version=None,
                code_version=None, notes=None):
        """Insert one run and return its id."""
        if not experiment or not str(experiment).strip():
            raise ValueError("experiment name is required")
        if not name or not str(name).strip():
            raise ValueError("run name is required")
        if status not in VALID_STATUSES:
            raise ValueError(
                "status must be one of: " + ", ".join(sorted(VALID_STATUSES)))
        params = _checked_mapping(params, "params")
        metrics = _checked_mapping(metrics, "metrics")
        _checked_numbers(metrics, "metrics")
        if duration_seconds is not None and duration_seconds < 0:
            raise ValueError("duration_seconds cannot be negative")
        cur = self.conn.execute(
            """INSERT INTO runs
               (experiment, name, status, duration_seconds, data_version,
                code_version, notes, params_json, metrics_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (experiment.strip(), name.strip(), status, duration_seconds,
             data_version, code_version, notes,
             json.dumps(params, sort_keys=True),
             json.dumps(metrics, sort_keys=True)))
        self.conn.commit()
        return cur.lastrowid

    def get_run(self, run_id):
        """Return one run as a dict, or None if the id does not exist."""
        row = self.conn.execute(
            "SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        return _row_to_run(row) if row else None

    def list_runs(self, experiment=None, status=None):
        """List runs, newest first. Filter by experiment or status."""
        query = "SELECT * FROM runs"
        clauses = []
        values = []
        if experiment is not None:
            clauses.append("experiment = ?")
            values.append(experiment)
        if status is not None:
            clauses.append("status = ?")
            values.append(status)
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC, id DESC"
        rows = self.conn.execute(query, values).fetchall()
        return [_row_to_run(row) for row in rows]

    def list_experiments(self):
        """Return the experiment names in the database, sorted."""
        rows = self.conn.execute(
            "SELECT DISTINCT experiment FROM runs ORDER BY experiment"
        ).fetchall()
        return [row["experiment"] for row in rows]

    def delete_run(self, run_id):
        """Delete one run. Returns True if a row was deleted."""
        cur = self.conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def count_runs(self, experiment=None):
        if experiment is None:
            row = self.conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()
        else:
            row = self.conn.execute(
                "SELECT COUNT(*) AS n FROM runs WHERE experiment = ?",
                (experiment,)).fetchone()
        return row["n"]


def _row_to_run(row):
    run = dict(row)
    run["params"] = json.loads(row["params_json"])
    run["metrics"] = json.loads(row["metrics_json"])
    del run["params_json"]
    del run["metrics_json"]
    return run


def _checked_mapping(value, label):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(label + " must be a JSON object")
    for key in value:
        if not isinstance(key, str) or not key.strip():
            raise ValueError(label + " keys must be non-empty strings")
    return dict(value)


def _checked_numbers(mapping, label):
    for key, value in mapping.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(
                label + " values must be numbers, got " + repr(value)
                + " for " + key)
