# Experiment Tracker

I kept running into the same small problem while building my machine learning repos. I would train a model three or four times with different settings, and then I could not remember which run was which. The numbers lived in terminal scrollback, or in a notebook cell I had already overwritten. When I wrote up the results for a README, I was guessing from memory.

So I built a small tracker. It logs each training run to a local SQLite database: the hyperparameters, the metrics, the data version, how long it took. Then it compares the runs and tells me which one was best, by the metric I choose.

## What it does

- **Logs runs** with any hyperparameters and any metrics. You decide what to record.
- **Ranks runs** by one metric, lower-is-better or higher-is-better. It shows the difference from the best, in plain numbers and in percent.
- **Picks the best run** in one command, so a script can ask for it.
- **Handles failed runs honestly.** A run with no metrics is listed as unranked, not silently dropped and not scored as zero.
- **Exports** runs as JSON or CSV, so the numbers can go into a README or a spreadsheet.
- **Imports** runs from a JSON file, so sample data or old runs can be loaded in one step.
- **Works from Python too.** A training script can log runs with three lines of code, no shelling out.

## The demo, with real numbers

The fastest way to see it work is the demo script. It trains ridge regression five times on the same synthetic data, with five different alphas, and logs every run. Same train and test split each time, so the comparison is fair.

```bash
pip install -r requirements.txt
python examples/demo_train.py --db demo.db --fresh
python -m experiment_tracker --db demo.db compare ridge-demo cv_mae --lower-is-better
```

This is the real output from that demo, on 160 training rows and 40 test rows, 5-fold cross-validation:

| Run | Alpha | CV MAE | Test MAE | Test R2 |
| --- | --- | --- | --- | --- |
| ridge-alpha-0.01 | 0.01 | 9.3558 | 9.4043 | 0.9906 |
| ridge-alpha-0.1 | 0.1 | 9.3598 | 9.4203 | 0.9906 |
| ridge-alpha-1.0 | 1.0 | 9.4293 | 9.5986 | 0.9904 |
| ridge-alpha-10.0 | 10.0 | 12.4134 | 12.9238 | 0.9844 |
| ridge-alpha-100.0 | 100.0 | 43.5619 | 44.6073 | 0.8062 |

Two things worth saying plainly. First, alpha 0.01 and alpha 0.1 are basically tied: their CV MAEs differ by 0.004, which is noise, not a real difference. The tracker still ranks one first, because something has to be first, but the percent column shows how small the gap is. Second, the test scores come from only 40 rows, so they jump around more than they look like they should. The cross-validated MAE is the number to trust here, which is why the demo compares on that.

The demo is deterministic. Run it twice and you get the same metrics both times. The tests check that.

## Try it with sample data

If you want to poke around without training anything, the repo ships nine sample runs across two experiments. They are labelled as sample runs, and the numbers come from my earlier repos, not from a live training session.

```bash
python -m experiment_tracker --db sample.db import data/sample_runs.json
python -m experiment_tracker --db sample.db compare boq-rates cv_mae --lower-is-better
python -m experiment_tracker --db sample.db compare concrete-strength cv_mae --lower-is-better
```

The concrete-strength comparison shows the failed run handling. One run in the sample data failed and has no metrics. It appears at the bottom as "Runs without this metric (not ranked)", and the ranking only covers the three runs that have a score.

## Commands

Every command takes `--db` to point at a database file. Leave it out and it uses `experiments.db` in the current folder. The database file is created on first use.

Log a run:

```bash
python -m experiment_tracker log boq-rates ridge-alpha-0.1 \
  --params '{"alpha": 0.1}' \
  --metrics '{"cv_mae": 12.22, "val_mae": 17.29, "test_mae": 2.99, "test_r2": 0.996}' \
  --data-version v1 \
  --duration 38.4 \
  --notes "Best alpha so far"
```

List runs, and filter by experiment or status:

```bash
python -m experiment_tracker list
python -m experiment_tracker list --experiment boq-rates
python -m experiment_tracker list --status failed
```

Show one run in full detail:

```bash
python -m experiment_tracker show 2
```

Rank the runs in an experiment by a metric:

```bash
python -m experiment_tracker compare boq-rates cv_mae --lower-is-better
python -m experiment_tracker compare concrete-strength test_r2 --higher-is-better
```

One of `--lower-is-better` or `--higher-is-better` is required. Use lower for error metrics like MAE, RMSE and loss. Use higher for accuracy, R-squared and F1.

Show just the best run:

```bash
python -m experiment_tracker best boq-rates cv_mae --lower-is-better
```

Summarise one metric across an experiment:

```bash
python -m experiment_tracker summary boq-rates cv_mae
```

Export runs, to the screen or to a file:

```bash
python -m experiment_tracker export --format json
python -m experiment_tracker export --experiment boq-rates --format csv --out boq-rates.csv
```

List experiments, and delete a run:

```bash
python -m experiment_tracker experiments
python -m experiment_tracker delete 7
```

## How the comparison works

The rules are deliberately simple, and they are all in `experiment_tracker/compare.py`:

- A metric is either lower-is-better or higher-is-better. You say which one when you compare.
- Runs that do not report the metric are left out of the ranking. They are still listed, so nothing is hidden.
- Ties go to the earliest run, so the result is stable. If two runs score the same, the one logged first wins.
- The difference from the best is shown in the metric's own units and as a percent, so a gap of 0.004 and a gap of 34 both read clearly.

## Using it from a training script

```python
from experiment_tracker import Tracker

with Tracker("experiments.db") as tracker:
    tracker.log(
        experiment="boq-rates",
        name="ridge-alpha-0.1",
        params={"alpha": 0.1, "cv_folds": 5},
        metrics={"cv_mae": 12.22, "test_mae": 2.99, "test_r2": 0.996},
        data_version="v1",
        duration_seconds=38.4,
        notes="Best alpha so far",
    )

    best, value = tracker.best("boq-rates", "cv_mae", "lower")
    print(best["name"], value)
```

`Tracker` is a context manager, so the database closes cleanly. Params and metrics are plain dicts. Metric values must be numbers. Statuses are `completed`, `failed`, `running` or `aborted`.

## Project layout

```text
experiment-tracker/
  experiment_tracker/
    store.py      SQLite storage, one row per run
    compare.py    Ranking, best run, summaries
    tracker.py    The Tracker class and JSON/CSV export
    cli.py        The command line interface
  examples/
    demo_train.py Trains ridge regression five times and logs each run
  data/
    sample_runs.json  Nine sample runs for trying the CLI
  tests/          54 tests
```

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest tests/ -q
```

54 tests, all passing. They cover the store, the ranking rules (including ties and missing metrics), the exports, every CLI command, and the demo script end to end, including that the demo gives the same metrics on a repeat run.

## Honest scope

This is a local tool, not a platform. It stores runs in one SQLite file on your machine. There is no server, no web UI, no user accounts, and no sharing between machines. If you need a team tool with a dashboard, use MLflow or Weights and Biases. This is for one person keeping their own runs straight, which is the problem I actually had.

The sample data is labelled as sample. The demo data is synthetic, made up by scikit-learn, not from a real project. Nothing here claims production use, a real client, or results from a real dataset.
