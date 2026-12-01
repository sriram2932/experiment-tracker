"""Comparing runs and picking the best one.

The rules are simple on purpose. A metric is either lower-is-better
(MAE, RMSE, loss) or higher-is-better (accuracy, R-squared, F1).
Runs missing the metric are left out of the ranking, never guessed at.
Ties go to the earliest run, so the result is stable.
"""

LOWER_IS_BETTER = "lower"
HIGHER_IS_BETTER = "higher"


def ranked_runs(runs, metric, direction):
    """Rank runs that report the metric, best first.

    Returns a list of (run, value) pairs. Runs without the metric are
    left out. Raises ValueError for a bad direction.
    """
    if direction not in (LOWER_IS_BETTER, HIGHER_IS_BETTER):
        raise ValueError("direction must be 'lower' or 'higher'")
    scored = []
    for run in runs:
        value = run["metrics"].get(metric)
        if value is None:
            continue
        scored.append((run, value))
    if direction == HIGHER_IS_BETTER:
        # Negate the value so the sort stays ascending on the tie-breaks:
        # ties still go to the earliest run, not the latest.
        scored.sort(key=lambda pair: (-pair[1], pair[0]["created_at"],
                                      pair[0]["id"]))
    else:
        scored.sort(key=lambda pair: (pair[1], pair[0]["created_at"],
                                      pair[0]["id"]))
    return scored


def best_run(runs, metric, direction):
    """Return the (run, value) pair for the best run, or None."""
    ranked = ranked_runs(runs, metric, direction)
    return ranked[0] if ranked else None


def compare_table(runs, metric, direction):
    """Build a plain comparison table for the runs that report a metric.

    Returns a list of dict rows with rank, run id, name, metric value,
    difference from the best, and percent difference from the best.
    Runs without the metric are listed at the end with value None.
    """
    ranked = ranked_runs(runs, metric, direction)
    rows = []
    best_value = ranked[0][1] if ranked else None
    for rank, (run, value) in enumerate(ranked, start=1):
        if best_value is None or best_value == 0:
            diff = None
            pct = None
        else:
            diff = value - best_value
            pct = 100.0 * (value - best_value) / abs(best_value)
        rows.append({
            "rank": rank,
            "id": run["id"],
            "name": run["name"],
            "value": value,
            "diff_from_best": diff,
            "pct_from_best": pct,
            "status": run["status"],
        })
    ranked_ids = {run["id"] for run, _ in ranked}
    for run in runs:
        if run["id"] not in ranked_ids:
            rows.append({
                "rank": None,
                "id": run["id"],
                "name": run["name"],
                "value": None,
                "diff_from_best": None,
                "pct_from_best": None,
                "status": run["status"],
            })
    return rows


def metric_summary(runs, metric):
    """Summarise one metric across the runs that report it.

    Returns count, min, max and mean, or None if no run reports it.
    """
    values = [run["metrics"][metric] for run in runs
              if metric in run["metrics"]]
    if not values:
        return None
    return {
        "count": len(values),
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
    }
