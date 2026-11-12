"""Rebuild the recorded Milestone 2 accuracy plot without rewriting the notes."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from grokking.paths import BASELINE_RUN, REPORTS


def generate_plot(run_dir: Path, output_dir: Path) -> Path:
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if (config["seed"], config["fraction"], config.get("init_scale", 1), config["steps"]) != (0, 0.3, 1, 40_000):
        raise ValueError("Milestone 2 builder requires the 30% / seed 0 / alpha 1 / 40,000-step run")
    with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("metrics.csv has no measurements")
    if [int(row["step"]) for row in rows] != list(range(0, 40_001, 100)):
        raise ValueError("Milestone 2 builder requires all 100-step evaluations through 40,000")
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = [int(row["step"]) for row in rows]
    fig, ax = plt.subplots(figsize=(18, 6))
    ax.plot(steps, [float(row["train_accuracy"]) for row in rows], label="Our train accuracy")
    ax.plot(steps, [float(row["test_accuracy"]) for row in rows], label="Our test accuracy")
    ax.axvline(10_000, color="gray", linestyle="--", linewidth=1,
               label="Nanda et al.: generalization around 10,000 steps")
    ax.set(xlabel="Full-batch optimizer steps", ylabel="Accuracy", ylim=(-0.02, 1.02),
           title="Modular addition, 30% training fraction, initialization seed 0")
    ax.set_xlim(0, max(steps))
    ax.xaxis.set_major_locator(MultipleLocator(1000))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.tick_params(axis="x", labelrotation=45)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=16, framealpha=0.96,
              borderpad=1.0, labelspacing=0.7, handlelength=2.5)
    fig.tight_layout()
    figure_path = output_dir / "accuracy_seed0.png"
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)

    return figure_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=BASELINE_RUN)
    parser.add_argument("--output-dir", type=Path, default=REPORTS / "milestone2")
    args = parser.parse_args()
    print(generate_plot(args.run_dir, args.output_dir))


if __name__ == "__main__":
    main()
