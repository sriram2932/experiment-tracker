"""Command line interface for the experiment tracker.

Every command takes --db to point at a database file. If you leave it
out, it uses experiments.db in the current folder.
"""

import argparse
import json
import sys

from .compare import HIGHER_IS_BETTER, LOWER_IS_BETTER
from .tracker import DEFAULT_DB, Tracker


def build_parser():
    parser = argparse.ArgumentParser(
        prog="experiment-tracker",
        description="Log training runs to SQLite, compare them, pick the best.")
    parser.add_argument("--db", default=DEFAULT_DB,
                        help="database file (default: experiments.db)")
    sub = parser.add_subparsers(dest="command", required=True)

    log = sub.add_parser("log", help="log one run")
    log.add_argument("experiment", help="experiment name, e.g. boq-rates")
    log.add_argument("name", help="run name, e.g. ridge-alpha-0.1")
    log.add_argument("--params", default="{}",
                     help='hyperparameters as JSON, e.g. \'{"alpha": 0.1}\'')
    log.add_argument("--metrics", default="{}",
                     help='metrics as JSON, e.g. \'{"mae": 12.2, "r2": 0.82}\'')
    log.add_argument("--status", default="completed",
                     choices=["completed", "failed", "running", "aborted"])
    log.add_argument("--duration", type=float, default=None,
                     help="training time in seconds")
    log.add_argument("--data-version", default=None,
                     help="data version label, e.g. v1 or 2026-12-01")
    log.add_argument("--code-version", default=None,
                     help="code version label, e.g. a git short hash")
    log.add_argument("--notes", default=None, help="short note about the run")

    lst = sub.add_parser("list", help="list runs")
    lst.add_argument("--experiment", default=None)
    lst.add_argument("--status", default=None,
                     choices=["completed", "failed", "running", "aborted"])

    show = sub.add_parser("show", help="show one run in detail")
    show.add_argument("run_id", type=int)

    cmp_ = sub.add_parser("compare", help="rank runs in an experiment by a metric")
    cmp_.add_argument("experiment")
    cmp_.add_argument("metric", help="metric name, e.g. mae or accuracy")
    direction = cmp_.add_mutually_exclusive_group(required=True)
    direction.add_argument("--lower-is-better", action="store_true")
    direction.add_argument("--higher-is-better", action="store_true")

    best = sub.add_parser("best", help="show the best run in an experiment")
    best.add_argument("experiment")
    best.add_argument("metric")
    direction = best.add_mutually_exclusive_group(required=True)
    direction.add_argument("--lower-is-better", action="store_true")
    direction.add_argument("--higher-is-better", action="store_true")

    summ = sub.add_parser("summary", help="min, max and mean of one metric")
    summ.add_argument("experiment")
    summ.add_argument("metric")

    exp = sub.add_parser("export", help="export runs as JSON or CSV")
    exp.add_argument("--experiment", default=None)
    exp.add_argument("--format", default="json", choices=["json", "csv"])
    exp.add_argument("--out", default=None,
                     help="write to this file instead of printing")

    imp = sub.add_parser("import", help="import runs from a JSON file")
    imp.add_argument("file", help="JSON file, a list of run objects")

    dele = sub.add_parser("delete", help="delete one run")
    dele.add_argument("run_id", type=int)

    sub.add_parser("experiments", help="list experiment names")
    return parser


def _parse_json(text, label):
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(label + " is not valid JSON: " + str(exc))
    if not isinstance(value, dict):
        raise ValueError(label + " must be a JSON object")
    return value


def _direction(args):
    return (LOWER_IS_BETTER if args.lower_is_better else HIGHER_IS_BETTER)


def _fmt_number(value):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _print_runs(runs):
    if not runs:
        print("No runs found.")
        return
    header = f"{'id':>4}  {'experiment':<22} {'name':<28} {'status':<10} {'created_at'}"
    print(header)
    print("-" * len(header))
    for run in runs:
        print(f"{run['id']:>4}  {run['experiment']:<22} {run['name']:<28} "
              f"{run['status']:<10} {run['created_at']}")


def _print_compare(rows, metric, direction):
    scored = [r for r in rows if r["value"] is not None]
    missing = [r for r in rows if r["value"] is None]
    if not scored:
        print(f"No runs report the metric '{metric}'.")
        return
    word = "lowest" if direction == LOWER_IS_BETTER else "highest"
    print(f"Ranked by {metric} ({word} first). Best is rank 1.")
    print()
    header = f"{'rank':>4}  {'id':>4}  {'name':<28} {metric:>12} {'diff':>12} {'pct':>9}"
    print(header)
    print("-" * len(header))
    for row in scored:
        diff = _fmt_number(row["diff_from_best"])
        pct = "-" if row["pct_from_best"] is None else f"{row['pct_from_best']:+.2f}%"
        print(f"{row['rank']:>4}  {row['id']:>4}  {row['name']:<28} "
              f"{row['value']:>12.4f} {diff:>12} {pct:>9}")
    if missing:
        print()
        print("Runs without this metric (not ranked):")
        for row in missing:
            print(f"  id {row['id']}: {row['name']} ({row['status']})")


def _print_run(run):
    print(f"Run {run['id']}: {run['name']}")
    print(f"  experiment:     {run['experiment']}")
    print(f"  status:         {run['status']}")
    print(f"  created:        {run['created_at']}")
    if run["duration_seconds"] is not None:
        print(f"  duration:       {run['duration_seconds']} seconds")
    if run["data_version"]:
        print(f"  data version:   {run['data_version']}")
    if run["code_version"]:
        print(f"  code version:   {run['code_version']}")
    if run["notes"]:
        print(f"  notes:          {run['notes']}")
    print("  params:")
    for key in sorted(run["params"]):
        print(f"    {key}: {run['params'][key]}")
    print("  metrics:")
    for key in sorted(run["metrics"]):
        print(f"    {key}: {run['metrics'][key]}")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


def _run(args):
    with Tracker(args.db) as tracker:
        if args.command == "log":
            params = _parse_json(args.params, "--params")
            metrics = _parse_json(args.metrics, "--metrics")
            run_id = tracker.log(
                args.experiment, args.name, params, metrics,
                status=args.status, duration_seconds=args.duration,
                data_version=args.data_version,
                code_version=args.code_version, notes=args.notes)
            print(f"Logged run {run_id}: {args.name} in {args.experiment}")
            return 0

        if args.command == "list":
            _print_runs(tracker.runs(args.experiment, args.status))
            return 0

        if args.command == "show":
            run = tracker.get(args.run_id)
            if run is None:
                print(f"Error: no run with id {args.run_id}", file=sys.stderr)
                return 1
            _print_run(run)
            return 0

        if args.command == "compare":
            rows = tracker.compare(args.experiment, args.metric,
                                   _direction(args))
            _print_compare(rows, args.metric, _direction(args))
            return 0

        if args.command == "best":
            result = tracker.best(args.experiment, args.metric,
                                  _direction(args))
            if result is None:
                print(f"No runs in '{args.experiment}' report "
                      f"the metric '{args.metric}'.")
                return 1
            run, value = result
            print(f"Best by {args.metric}: run {run['id']} ({run['name']}), "
                  f"{args.metric} = {value}")
            print(f"  params: {json.dumps(run['params'], sort_keys=True)}")
            return 0

        if args.command == "summary":
            summary = tracker.summary(args.experiment, args.metric)
            if summary is None:
                print(f"No runs in '{args.experiment}' report "
                      f"the metric '{args.metric}'.")
                return 1
            print(f"{args.metric} across {summary['count']} runs "
                  f"in '{args.experiment}':")
            print(f"  min:  {summary['min']}")
            print(f"  max:  {summary['max']}")
            print(f"  mean: {summary['mean']:.4f}")
            return 0

        if args.command == "export":
            if args.format == "json":
                text = tracker.export_json(args.experiment)
            else:
                text = tracker.export_csv(args.experiment)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as fh:
                    fh.write(text)
                print(f"Wrote {args.out}")
            else:
                print(text, end="")
            return 0

        if args.command == "import":
            with open(args.file, encoding="utf-8") as fh:
                data = json.load(fh)
            if not isinstance(data, list):
                raise ValueError("import file must hold a JSON list of runs")
            count = 0
            for entry in data:
                if not isinstance(entry, dict):
                    raise ValueError("each imported run must be a JSON object")
                tracker.log(
                    entry["experiment"], entry["name"],
                    entry.get("params", {}), entry.get("metrics", {}),
                    status=entry.get("status", "completed"),
                    duration_seconds=entry.get("duration_seconds"),
                    data_version=entry.get("data_version"),
                    code_version=entry.get("code_version"),
                    notes=entry.get("notes"))
                count += 1
            print(f"Imported {count} runs from {args.file}")
            return 0

        if args.command == "delete":
            if tracker.store.delete_run(args.run_id):
                print(f"Deleted run {args.run_id}")
                return 0
            print(f"Error: no run with id {args.run_id}", file=sys.stderr)
            return 1

        if args.command == "experiments":
            names = tracker.experiments()
            if not names:
                print("No experiments yet.")
            for name in names:
                print(f"{name} ({tracker.store.count_runs(name)} runs)")
            return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
