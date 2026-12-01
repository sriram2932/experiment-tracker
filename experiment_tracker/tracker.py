"""High level tracking: log runs, export them, and summarise an experiment.

This is the layer a training script talks to. It wraps the store and the
comparison code so a script only needs three calls: open, log, close.
"""

import csv
import io
import json

from .compare import best_run, compare_table, metric_summary
from .store import RunStore

DEFAULT_DB = "experiments.db"


class Tracker:
    """One tracker, one database file. Use it as a context manager."""

    def __init__(self, db_path=DEFAULT_DB):
        self.store = RunStore(db_path)

    def close(self):
        self.store.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def log(self, experiment, name, params, metrics, **kwargs):
        """Log one run and return its id."""
        return self.store.add_run(experiment, name, params, metrics, **kwargs)

    def runs(self, experiment=None, status=None):
        return self.store.list_runs(experiment=experiment, status=status)

    def get(self, run_id):
        return self.store.get_run(run_id)

    def experiments(self):
        return self.store.list_experiments()

    def best(self, experiment, metric, direction):
        """Return the (run, value) pair for the best run, or None."""
        return best_run(self.runs(experiment), metric, direction)

    def compare(self, experiment, metric, direction):
        """Return the comparison table rows for one metric."""
        return compare_table(self.runs(experiment), metric, direction)

    def summary(self, experiment, metric):
        """Return count, min, max and mean for one metric, or None."""
        return metric_summary(self.runs(experiment), metric)

    def export_json(self, experiment=None):
        """Return all runs (or one experiment) as a JSON string."""
        runs = self.runs(experiment)
        return json.dumps(runs, indent=2, sort_keys=True)

    def export_csv(self, experiment=None):
        """Return all runs (or one experiment) as CSV text.

        Params and metrics are flattened into columns named
        param.<name> and metric.<name>. A column appears if any run
        in the export reports that key.
        """
        runs = self.runs(experiment)
        param_keys = sorted({k for r in runs for k in r["params"]})
        metric_keys = sorted({k for r in runs for k in r["metrics"]})
        columns = ["id", "experiment", "name", "status", "created_at",
                   "duration_seconds", "data_version", "code_version",
                   "notes"]
        columns += ["param." + k for k in param_keys]
        columns += ["metric." + k for k in metric_keys]
        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        for run in runs:
            row = {c: run.get(c) for c in columns[:9]}
            for key in param_keys:
                row["param." + key] = run["params"].get(key)
            for key in metric_keys:
                row["metric." + key] = run["metrics"].get(key)
            writer.writerow(row)
        return out.getvalue()
