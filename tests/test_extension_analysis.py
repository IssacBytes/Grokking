import csv
import json
import sys
from pathlib import Path

from grokking.analysis.extension import (
    _fmt,
    _run_path,
    censored_rows,
    load_runs,
    main,
    paired_changes,
    per_alpha_summary,
)

SEEDS = (0, 1, 2)
BASELINE = {0: (200, 1_200), 1: (200, 2_200), 2: (200, 3_200)}


def run_record(alpha, seed, train_step, test_step, initial_norm=None):
    delay = test_step - train_step if train_step is not None and test_step is not None else None
    if train_step is None and test_step is None:
        status = "both_not_reached"
    elif train_step is None:
        status = "train_not_reached"
    elif test_step is None:
        status = "test_not_reached"
    else:
        status = "complete"
    if initial_norm is None:
        initial_norm = 10.0 * alpha
    return {
        "alpha": alpha,
        "seed": seed,
        "run": (f"../replication/fraction_0.30/seed_{seed}" if alpha == 1
                else f"alpha_{alpha:g}/fraction_0.30/seed_{seed}"),
        "train_step": train_step,
        "test_step": test_step,
        "delay": delay,
        "initial_norm": initial_norm,
        "norm_1000": initial_norm,
        "norm_5000": initial_norm,
        "norm_10000": initial_norm,
        "norm_20000": initial_norm,
        "final_norm": initial_norm,
        "min_norm": initial_norm,
        "norm_at_train_step": initial_norm if train_step is not None else None,
        "norm_at_test_step": initial_norm if test_step is not None else None,
        "final_train_accuracy": 1.0 if train_step is not None else 0.5,
        "final_val_accuracy": 0.5,
        "final_test_accuracy": 1.0 if test_step is not None else 0.5,
        "status": status,
        "thresholds_113_match": True,
    }


def synthetic_runs():
    runs = {}
    for seed, (train_step, test_step) in BASELINE.items():
        runs[(1.0, seed)] = run_record(1.0, seed, train_step, test_step)
    for alpha in (0.25, 0.5, 2.0, 4.0):
        for seed in SEEDS:
            if alpha == 0.25:
                train_step, test_step = [(None, None), (600, 1_800), (5_000, None)][seed]
            elif alpha == 2.0:
                train_step, test_step = [(400, 900), (400, 1_700), (300, 2_700)][seed]
            else:
                train_step, test_step = BASELINE[seed]
            runs[(alpha, seed)] = run_record(alpha, seed, train_step, test_step)
    return runs


def test_paired_summary_uses_censored_and_threshold_specific_counts():
    summaries = {row["alpha"]: row for row in per_alpha_summary(synthetic_runs())}

    assert summaries[0.25]["n_complete"] == 1
    assert summaries[0.25]["n_censored"] == 2
    assert summaries[0.25]["mean_delay"] == 1_200
    assert summaries[0.25]["delay_range"] is None
    assert summaries[0.25]["n_paired"] == 1
    assert summaries[0.25]["median_paired_delay_change"] == -800
    # seed 2 has a train threshold but no test threshold: it pairs for train only.
    assert summaries[0.25]["n_paired_train"] == 2
    assert summaries[0.25]["median_delta_train"] == 2_600
    assert summaries[0.25]["n_paired_test"] == 1
    assert summaries[0.25]["median_delta_test"] == -400

    assert summaries[2.0]["n_complete"] == 3
    assert summaries[2.0]["mean_delay"] == 1_400
    assert summaries[2.0]["median_delay"] == 1_300
    assert summaries[2.0]["delay_range"] == 1_900
    assert summaries[2.0]["n_paired"] == 3
    assert summaries[2.0]["median_paired_delay_change"] == -600
    assert summaries[2.0]["n_paired_train"] == 3
    assert summaries[2.0]["median_delta_train"] == 200
    assert summaries[2.0]["n_paired_test"] == 3
    assert summaries[2.0]["median_delta_test"] == -500
    assert summaries[2.0]["baseline_spread"] == 2_000


def test_paired_changes_leave_missing_thresholds_empty_not_budget():
    changes = {(row["alpha"], row["seed"]): row for row in paired_changes(synthetic_runs())}

    assert changes[(0.25, 0)]["delta_train"] is None
    assert changes[(0.25, 0)]["delta_test"] is None
    assert changes[(0.25, 0)]["delta_delay"] is None
    assert changes[(0.25, 2)]["delta_train"] == 4_800
    assert changes[(0.25, 2)]["delta_test"] is None
    assert changes[(0.25, 2)]["delta_delay"] is None
    assert changes[(2.0, 0)]["delta_train"] == 200
    assert changes[(2.0, 0)]["delta_test"] == -300
    assert changes[(2.0, 0)]["delta_delay"] == -500


def test_censored_rows_are_the_two_alpha_025_runs():
    rows = censored_rows(synthetic_runs())
    assert [(row["alpha"], row["seed"]) for row in rows] == [(0.25, 0), (0.25, 2)]
    assert [row["status"] for row in rows] == ["both_not_reached", "test_not_reached"]


def test_formatting_uses_em_dash_for_missing_values():
    assert _fmt(None) == "—"
    assert _fmt(1_234) == "1,234"
    assert _fmt(1_234.5, 1) == "1,234.5"


def _write_run(root: Path, alpha: float, seed: int, train_step, test_step):
    path = _run_path(root, alpha, seed)
    path.mkdir(parents=True)
    config = {
        "steps": 40_000,
        "eval_every": 100,
        "fraction": 0.3,
        "seed": seed,
        "init_scale": alpha,
    }
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    fields = [
        "step", "train_accuracy", "train_loss", "train_accuracy_113",
        "train_loss_113", "val_accuracy", "val_loss", "val_accuracy_113",
        "val_loss_113", "test_accuracy", "test_loss", "test_accuracy_113",
        "test_loss_113", "weight_norm",
    ]
    with (path / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for step in range(0, 40_001, 100):
            train_accuracy = 1.0 if train_step is not None and step >= train_step else 0.0
            test_accuracy = 1.0 if test_step is not None and step >= test_step else 0.0
            writer.writerow({
                "step": step,
                "train_accuracy": train_accuracy,
                "train_loss": 1.0,
                "train_accuracy_113": train_accuracy,
                "train_loss_113": 1.0,
                "val_accuracy": 0.0,
                "val_loss": 1.0,
                "val_accuracy_113": 0.0,
                "val_loss_113": 1.0,
                "test_accuracy": test_accuracy,
                "test_loss": 1.0,
                "test_accuracy_113": test_accuracy,
                "test_loss_113": 1.0,
                "weight_norm": 10.0 * alpha,
            })


def _write_all_runs(root: Path):
    for seed, (train_step, test_step) in BASELINE.items():
        _write_run(root, 1.0, seed, train_step, test_step)
    for alpha in (0.25, 0.5, 2.0, 4.0):
        for seed in SEEDS:
            if alpha == 0.25:
                train_step, test_step = [(None, None), (600, 1_800), (5_000, None)][seed]
            elif alpha == 2.0:
                train_step, test_step = [(400, 900), (400, 1_700), (300, 2_700)][seed]
            else:
                train_step, test_step = BASELINE[seed]
            _write_run(root, alpha, seed, train_step, test_step)


def test_load_runs_and_cli_write_censored_values_as_empty(tmp_path, monkeypatch):
    _write_all_runs(tmp_path)
    runs = load_runs(tmp_path)
    assert len(runs) == 15
    assert runs[(0.25, 0)]["status"] == "both_not_reached"
    assert runs[(0.25, 2)]["train_step"] == 5_000
    assert runs[(0.25, 2)]["test_step"] is None
    assert abs(runs[(0.25, 2)]["initial_norm"] / runs[(1.0, 2)]["initial_norm"] - 0.25) < 1e-12

    output = tmp_path / "reports"
    monkeypatch.setattr(sys, "argv", [
        "extension", "--results-dir", str(tmp_path), "--output-dir", str(output),
    ])
    main()

    with (output / "per_run.csv").open(newline="", encoding="utf-8") as stream:
        per_run = list(csv.DictReader(stream))
    assert len(per_run) == 15
    censored_run = next(row for row in per_run if row["alpha"] == "0.25" and row["seed"] == "0")
    assert censored_run["train_step"] == ""
    assert censored_run["test_step"] == ""
    assert censored_run["delay"] == ""
    assert censored_run["status"] == "both_not_reached"

    with (output / "censored.csv").open(newline="", encoding="utf-8") as stream:
        censored = list(csv.DictReader(stream))
    assert len(censored) == 2

    with (output / "paired_summary.csv").open(newline="", encoding="utf-8") as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 5
    assert (output / "tables.md").is_file()
    assert "—" in (output / "tables.md").read_text(encoding="utf-8")
