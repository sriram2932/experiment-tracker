"""Tests for the CLI, run in process through main()."""

import json

import pytest

from experiment_tracker.cli import main


def _run_cli(tmp_path, *args):
    db = str(tmp_path / "cli.db")
    return main(["--db", db, *args])


def test_log_and_list(capsys, tmp_path):
    assert _run_cli(tmp_path, "log", "exp", "run-one",
                    "--params", '{"alpha": 0.1}',
                    "--metrics", '{"mae": 12.22}') == 0
    out = capsys.readouterr().out
    assert "Logged run 1: run-one in exp" in out

    assert _run_cli(tmp_path, "list") == 0
    out = capsys.readouterr().out
    assert "run-one" in out
    assert "exp" in out


def test_log_bad_json_rejected(capsys, tmp_path):
    assert _run_cli(tmp_path, "log", "exp", "run",
                    "--params", "{not json}") == 2
    assert "not valid JSON" in capsys.readouterr().err


def test_log_non_object_json_rejected(tmp_path):
    assert _run_cli(tmp_path, "log", "exp", "run",
                    "--metrics", "[1, 2]") == 2


def test_show_run(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "run-one",
             "--params", '{"alpha": 0.1}',
             "--metrics", '{"mae": 12.22}',
             "--notes", "hello")
    assert _run_cli(tmp_path, "show", "1") == 0
    out = capsys.readouterr().out
    assert "Run 1: run-one" in out
    assert "alpha: 0.1" in out
    assert "mae: 12.22" in out
    assert "hello" in out


def test_show_missing_run(capsys, tmp_path):
    assert _run_cli(tmp_path, "show", "42") == 1
    assert "no run with id 42" in capsys.readouterr().err


def test_compare_and_best(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "slow", "--metrics", '{"mae": 20.0}')
    _run_cli(tmp_path, "log", "exp", "fast", "--metrics", '{"mae": 10.0}')
    capsys.readouterr()  # clear the log output before comparing
    assert _run_cli(tmp_path, "compare", "exp", "mae",
                    "--lower-is-better") == 0
    out = capsys.readouterr().out
    assert "fast" in out
    fast_pos = out.index("fast")
    slow_pos = out.index("slow")
    assert fast_pos < slow_pos  # best first

    assert _run_cli(tmp_path, "best", "exp", "mae",
                    "--lower-is-better") == 0
    out = capsys.readouterr().out
    assert "Best by mae: run 2 (fast), mae = 10.0" in out


def test_compare_with_no_matching_metric(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "run", "--metrics", '{"mae": 1.0}')
    assert _run_cli(tmp_path, "compare", "exp", "accuracy",
                    "--higher-is-better") == 0
    assert "No runs report the metric 'accuracy'" in capsys.readouterr().out


def test_best_with_no_matching_metric(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "run", "--metrics", '{"mae": 1.0}')
    assert _run_cli(tmp_path, "best", "exp", "accuracy",
                    "--higher-is-better") == 1


def test_summary(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "a", "--metrics", '{"mae": 10.0}')
    _run_cli(tmp_path, "log", "exp", "b", "--metrics", '{"mae": 20.0}')
    assert _run_cli(tmp_path, "summary", "exp", "mae") == 0
    out = capsys.readouterr().out
    assert "across 2 runs" in out
    assert "min:  10.0" in out
    assert "max:  20.0" in out
    assert "mean: 15.0000" in out


def test_experiments_command(capsys, tmp_path):
    _run_cli(tmp_path, "log", "zebra", "r1", "--metrics", '{}')
    _run_cli(tmp_path, "log", "alpha", "r2", "--metrics", '{}')
    assert _run_cli(tmp_path, "experiments") == 0
    out = capsys.readouterr().out
    assert "alpha (1 runs)" in out
    assert "zebra (1 runs)" in out


def test_export_json_to_file(tmp_path):
    out_path = tmp_path / "out.json"
    _run_cli(tmp_path, "log", "exp", "run", "--metrics", '{"mae": 3.0}')
    assert _run_cli(tmp_path, "export", "--format", "json",
                    "--out", str(out_path)) == 0
    data = json.loads(out_path.read_text())
    assert len(data) == 1
    assert data[0]["metrics"]["mae"] == 3.0


def test_export_csv_to_stdout(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "run", "--metrics", '{"mae": 3.0}')
    assert _run_cli(tmp_path, "export", "--format", "csv") == 0
    out = capsys.readouterr().out
    assert "metric.mae" in out
    assert "3.0" in out


def test_import_sample_runs(capsys, tmp_path):
    import pathlib
    sample = (pathlib.Path(__file__).resolve().parents[1]
              / "data" / "sample_runs.json")
    assert _run_cli(tmp_path, "import", str(sample)) == 0
    out = capsys.readouterr().out
    assert "Imported 9 runs" in out
    assert _run_cli(tmp_path, "list", "--experiment", "boq-rates") == 0
    out = capsys.readouterr().out
    assert "ridge-alpha-0.1" in out
    assert "small-neural-net" in out


def test_import_bad_file_rejected(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text('{"not": "a list"}')
    assert _run_cli(tmp_path, "import", str(bad)) == 2


def test_delete_run(capsys, tmp_path):
    _run_cli(tmp_path, "log", "exp", "run", "--metrics", '{}')
    assert _run_cli(tmp_path, "delete", "1") == 0
    assert "Deleted run 1" in capsys.readouterr().out
    assert _run_cli(tmp_path, "delete", "1") == 1


def test_list_empty(capsys, tmp_path):
    assert _run_cli(tmp_path, "list") == 0
    assert "No runs found." in capsys.readouterr().out
