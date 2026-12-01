"""Demo: train a small model five times and log every run.

This is the script to run first. It makes a small synthetic regression
problem, trains ridge regression with five different alphas, and logs
each run to the tracker with its hyperparameters and its scores.

Every run uses the same train and test split, so the comparison is fair.
The cross-validated MAE is the honest number: the test score comes from
only 40 rows, so it jumps around more than it looks like it should.

Usage:
    python examples/demo_train.py
    python examples/demo_train.py --db demo.db
    python examples/demo_train.py --db demo.db --fresh

Then compare the runs:
    python -m experiment_tracker --db demo.db compare ridge-demo mae --lower-is-better
"""

import argparse
import os
import sys
import time

import numpy as np
from sklearn.datasets import make_regression
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_score, train_test_split

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiment_tracker import Tracker  # noqa: E402

EXPERIMENT = "ridge-demo"
ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0]


def build_data(random_state=42):
    """A small synthetic regression problem, 200 rows, 8 features."""
    X, y = make_regression(
        n_samples=200, n_features=8, n_informative=5,
        noise=12.0, random_state=random_state)
    return train_test_split(X, y, test_size=0.2, random_state=random_state)


def run_demo(db_path, fresh=False):
    if fresh and os.path.exists(db_path):
        os.remove(db_path)
    X_train, X_test, y_train, y_test = build_data()
    print(f"Training ridge regression on {len(X_train)} rows, "
          f"testing on {len(X_test)} rows.")
    print()
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    with Tracker(db_path) as tracker:
        for alpha in ALPHAS:
            started = time.time()
            model = Ridge(alpha=alpha)
            cv_scores = cross_val_score(
                model, X_train, y_train, cv=cv,
                scoring="neg_mean_absolute_error")
            cv_mae = float(-cv_scores.mean())
            model.fit(X_train, y_train)
            predicted = model.predict(X_test)
            test_mae = float(mean_absolute_error(y_test, predicted))
            test_r2 = float(r2_score(y_test, predicted))
            duration = time.time() - started
            run_id = tracker.log(
                EXPERIMENT,
                f"ridge-alpha-{alpha}",
                params={"alpha": alpha, "model": "ridge",
                        "cv_folds": 5, "train_rows": len(X_train),
                        "test_rows": len(X_test)},
                metrics={"cv_mae": round(cv_mae, 4),
                         "test_mae": round(test_mae, 4),
                         "test_r2": round(test_r2, 4)},
                duration_seconds=round(duration, 2),
                data_version="synthetic-v1",
                notes="Demo run from examples/demo_train.py")
            print(f"  run {run_id}: alpha {alpha:<6} cv MAE {cv_mae:.4f} "
                  f"test MAE {test_mae:.4f} test R2 {test_r2:.4f}")
    print()
    print("Done. Compare the runs with:")
    print(f"  python -m experiment_tracker --db {db_path} compare "
          f"{EXPERIMENT} cv_mae --lower-is-better")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="demo.db",
                        help="database file to log into (default: demo.db)")
    parser.add_argument("--fresh", action="store_true",
                        help="delete the database first and start clean")
    args = parser.parse_args()
    run_demo(args.db, fresh=args.fresh)


if __name__ == "__main__":
    main()
