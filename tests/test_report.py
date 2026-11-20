import csv
import json
import sys

from grokking.analysis.metrics import summarize
from grokking.analysis.summarize import main


def test_summary_uses_first_evaluated_crossing():
    rows = [
        {"step": 0, "train_accuracy": 0.01, "test_accuracy": 0.01},
        {"step": 100, "train_accuracy": 1.0, "test_accuracy": 0.10},
        {"step": 200, "train_accuracy": 1.0, "test_accuracy": 0.995},
        {"step": 300, "train_accuracy": 1.0, "test_accuracy": 1.0},
    ]
    assert summarize(rows) == {"train_step": 100, "test_step": 200, "delay": 100}


def test_summary_does_not_replace_missing_crossing_with_budget():
    rows = [
        {"step": 0, "train_accuracy": 0.01, "test_accuracy": 0.01},
        {"step": 40000, "train_accuracy": 1.0, "test_accuracy": 0.98},
    ]
    assert summarize(rows) == {"train_step": 40000, "test_step": None, "delay": None}


def test_extension_summary_includes_only_its_shared_baselines(tmp_path, monkeypatch):
    extension = tmp_path / "extension_init_scale"
    for group, fraction, scale in (("replication", 0.25, 1), ("replication", 0.3, 1),
                                   ("extension_init_scale", 0.3, 2)):
        directory = tmp_path / group / f"fraction_{fraction}" / "seed_0"
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps(
            dict(seed=0, fraction=fraction, init_scale=scale, steps=100)))
        (directory / "metrics.csv").write_text(
            "step,train_accuracy,val_accuracy,test_accuracy\n100,1.0,1.0,1.0\n")
        if fraction == 0.25:
            with (directory / "metrics.csv").open("a") as stream:
                stream.write("2")
    output = tmp_path / "summary.csv"
    monkeypatch.setattr(sys, "argv", ["summarize", "--results-dir", str(extension),
                                      "--output", str(output)])
    main()
    with output.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [(row["fraction"], row["init_scale"]) for row in rows] == [("0.3", "1"), ("0.3", "2")]
    assert [row["run"] for row in rows] == [
        "../replication/fraction_0.3/seed_0", "fraction_0.3/seed_0"]
    assert all((extension / row["run"] / "metrics.csv").is_file() for row in rows)
