"""Render the course replication and initialization-scale figures from saved logs."""

import csv
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

from grokking.analysis.metrics import committed_rows, summarize
from grokking.paths import REPORTS, run_directory


SEEDS = (0, 1, 2)
FRACTIONS = (0.25, 0.30, 0.35, 0.40)
SCALES = (0.25, 0.5, 1, 2, 4)
BUDGET = 40_000
COLORS = ("#0072B2", "#C45100", "#008061")
MARKERS = ("o", "s", "^")
SCALE_COLORS = ("#764C97", "#C45100", "#4A5560", "#0072B2", "#008061")
TRAIN, TEST = "#076C9D", "#BD5010"


def load_run(fraction, seed, scale=1):
    path = run_directory(fraction, seed, scale) / "metrics.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(committed_rows(reader, BUDGET, 100, BUDGET))
        if next(reader, None) is not None:
            raise ValueError(f"Unexpected evaluations after step {BUDGET} in {path}")
    return {key: [float(row[key]) for row in rows] for key in rows[0]}, summarize(rows)


def time_axis(ax):
    ax.set_xscale("symlog", linthresh=1000, linscale=0.65)
    ax.set_xlim(0, BUDGET)
    ax.set_xticks([0, 1000, 10000, BUDGET], ["0", "1k", "10k", "40k"])
    ax.xaxis.set_minor_locator(NullLocator())


def panel(ax, letter, title):
    ax.set_title(f"{letter}   {title}", loc="left", weight="bold", pad=9)


def save(fig, stem):
    directory = REPORTS / "figures"
    directory.mkdir(exist_ok=True, parents=True)
    for extension in ("pdf", "png"):
        fig.savefig(directory / f"{stem}.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


def curves(baselines):
    fig, axs = plt.subplots(2, 3, figsize=(9.0, 5.5), sharex=True, sharey="row")
    fig.subplots_adjust(left=.10, right=.975, top=.79, bottom=.22, hspace=.20, wspace=.17)
    fig.text(.10, .938, "Delayed generalization in modular addition", size=17, weight="bold")
    fig.text(.10, .878, "30% training data   ·   Baseline initialization   ·   Full-batch training", size=10)
    for col, seed in enumerate(SEEDS):
        data, thresholds = baselines[seed]
        accuracy, loss = axs[:, col]
        panel(accuracy, "ABC"[col], f"Seed {seed}")
        for split, color in (("train", TRAIN), ("test", TEST)):
            ls = "--" if split == "train" else "-"
            accuracy.plot(data["step"], [v * 100 for v in data[f"{split}_accuracy"]],
                          color=color, ls=ls)
            loss.plot(data["step"], data[f"{split}_loss"], color=color, ls=ls)
        accuracy.set(ylim=(-4, 105), yticks=[0, 25, 50, 75, 100])
        accuracy.plot(thresholds["test_step"], 100 * data["test_accuracy"][thresholds["test_step"] // 100],
                      marker="o", markeredgecolor="white", color=TEST, ms=5)
        loss.set_yscale("log")
        time_axis(loss)
        loss.set_xlabel("Training step")
    axs[0, 0].set_ylabel("Accuracy (%)")
    axs[1, 0].set_ylabel("Cross-entropy loss")
    handles = [Line2D([], [], color=TRAIN, ls="--", label="Train"),
               Line2D([], [], color=TEST, label="Test"),
               Line2D([], [], color=TEST, ls="", marker="o", label="First test accuracy ≥99%")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.09, .078), ncol=3)
    fig.text(.10, .045, "Evaluated every 100 steps. Step axis is linear through 1,000 and logarithmic thereafter.", size=9)
    save(fig, "01_grokking_curves")


def seed_handles():
    return [Line2D([], [], ls="", marker=MARKERS[s], color=COLORS[s], label=f"Seed {s}") for s in SEEDS]


def threshold_panel(ax, settings, entries, metric, ticks):
    for pos, setting in enumerate(settings):
        for seed in SEEDS:
            value = entries[setting, seed][1][metric]
            ax.scatter(pos + (seed - 1) * .115, BUDGET if value is None else value,
                       s=42, marker=MARKERS[seed], edgecolors=COLORS[seed],
                       facecolors="white" if value is None else COLORS[seed], linewidth=1.35, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(ticks[0] * .8, BUDGET * 1.33)
    ax.set_yticks(ticks)
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-.42, len(settings) - .58)
    ax.axhline(BUDGET, ls=":", lw=.85, color="#777777")
    ax.set_ylabel("Steps (log scale)")


def fractions_figure(entries):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.65))
    fig.subplots_adjust(left=.105, right=.98, bottom=.30, top=.75, wspace=.34)
    fig.text(.105, .927, "Training fraction and time to generalization", size=17, weight="bold")
    fig.text(.105, .855, "Baseline initialization   ·   Three seeds at each fraction", size=10)
    for ax, letter, title, metric in zip(axes, "AB", ("First test accuracy ≥99%", "Grokking delay"),
                                         ("test_step", "delay")):
        panel(ax, letter, title)
        threshold_panel(ax, FRACTIONS, entries, metric, [1000, 2000, 5000, 10000, 20000, BUDGET])
        ax.set_xticks(range(4), ["25", "30", "35", "40"])
        ax.set_xlabel("Training fraction (%)")
    fig.legend(handles=seed_handles(), ncol=3, loc="lower left", bbox_to_anchor=(.095, .135))
    fig.text(.105, .10, "An open symbol marks a run that ended at 40,000 steps with the test threshold unreached and delay undefined.", size=8.7)
    fig.text(.105, .052, "Delay is the first test step at ≥99% accuracy minus the first training step at ≥99.9% accuracy.", size=9)
    save(fig, "02_training_fraction")


def extension_counts(entries, scale):
    """Return (complete delays, paired delays) for one initialization scale."""
    complete = sum(entries[scale, seed][1]["delay"] is not None for seed in SEEDS)
    paired = sum(entries[scale, seed][1]["delay"] is not None
                 and entries[1, seed][1]["delay"] is not None for seed in SEEDS)
    return complete, paired


def extension_figure(entries):
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 7.6))
    fig.subplots_adjust(left=.105, right=.975, top=.805, bottom=.21, hspace=.56, wspace=.35)
    fig.text(.105, .94, "Initialization scale and grokking delay", size=18, weight="bold")
    fig.text(.105, .89, "30% training data   ·   Matched initialization seeds   ·   Baseline scale α = 1", size=10)
    fig.legend(handles=seed_handles(), loc="lower left", bbox_to_anchor=(.097,.829), ncol=3)
    for ax, letter, title, metric in zip(axes[0], "AB", ("First train accuracy ≥99.9%", "First test accuracy ≥99%"),
                                         ("train_step", "test_step")):
        panel(ax, letter, title)
        threshold_panel(ax, SCALES, entries, metric, [200, 1000, 5000, 10000, BUDGET])
    diff, norm = axes[1]
    panel(diff, "C", "Change in delay vs. matched baseline")
    bases = [entries[1, s][1]["delay"] for s in SEEDS]
    spread = max(bases) - min(bases)
    diff.axhspan(-spread, spread, color="#E5E9EC", zorder=0)
    diff.axhline(0, color="#606870", lw=.85)
    for pos, scale in enumerate(SCALES):
        changes = []
        for seed in SEEDS:
            delay = entries[scale, seed][1]["delay"]
            if delay is not None:
                change = delay - bases[seed]
                changes.append(change)
                diff.scatter(pos + (seed - 1) * .115, change, color=COLORS[seed], marker=MARKERS[seed], s=34, zorder=3)
        if changes:
            diff.hlines(median(changes), pos-.22, pos+.22, color="#222222", lw=1.1, zorder=2)
    diff.set_ylabel("Paired change (steps)")
    diff.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    diff.set_xlim(-.42, len(SCALES) - .58)
    labels = []
    for scale in SCALES:
        complete, paired = extension_counts(entries, scale)
        labels.append(f"{scale:g}\n({complete}/{paired})")
    for ax in (*axes[0], diff):
        ax.set_xticks(range(len(SCALES)), labels)
        ax.set_xlabel("Initialization scale α")
    panel(norm, "D", "Weight norm during training")
    for scale, color in zip(SCALES, SCALE_COLORS):
        for seed in SEEDS:
            data, _ = entries[scale, seed]
            norm.plot(data["step"], data["weight_norm"], lw=.95, alpha=.78, color=color,
                      label=f"{scale:g}" if seed == 0 else None)
    time_axis(norm)
    norm.set_xlabel("Training step")
    norm.set_ylabel("Global weight ℓ₂ norm")
    norm.legend(title="α", ncol=3, loc="upper right", columnspacing=.8, handlelength=1.2, fontsize=8)
    fig.text(.105, .079, "A–B   Open symbols at 40,000 mark unreached thresholds. C   Bars show medians over paired seeds; x labels give complete/paired runs.", size=8.6)
    fig.text(.105, .053, "The band spans ± the baseline seed range in delay (3,500 steps). D   Each line follows one seed. Steps above 1,000 use a log scale.", size=8.3)
    save(fig, "03_initialization_scale")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#64707B",
                         "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
                         "grid.color": "#E2E6E9", "grid.linewidth": .65, "lines.linewidth": 1.55,
                         "legend.frameon": False, "pdf.fonttype": 42, "axes.labelpad": 5})
    replication = {(f, s): load_run(f, s) for f in FRACTIONS for s in SEEDS}
    baselines = {s: replication[.30, s] for s in SEEDS}
    extension = {(a, s): baselines[s] if a == 1 else load_run(.30, s, a) for a in SCALES for s in SEEDS}
    curves(baselines)
    fractions_figure(replication)
    extension_figure(extension)


if __name__ == "__main__":
    main()
