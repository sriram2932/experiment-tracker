"""Experiment Tracker.

Log training runs to a local SQLite database, compare them, and pick the
best one. No server, no account, no cloud. The database is a single file
you can copy, back up, or open with any SQLite tool.

Run it as a module: python -m experiment_tracker <command> --help
"""

from .tracker import Tracker

__version__ = "1.0.0"
__all__ = ["Tracker"]
