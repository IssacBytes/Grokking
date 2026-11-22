"""Paired analysis for the initialization-scale extension.

The extension reuses the three 30% replication runs as the alpha=1 baseline.
Missing thresholds stay missing: they are never replaced by the final step or
the training budget.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path
from typing import Any

from grokking.analysis.metrics import summarize
from grokking.paths import REPORTS, RESULTS

ALPHAS = (0.25, 0.5, 1.0, 2.0, 4.0)
SEEDS = (0, 1, 2)
FRACTION = 0.3
STEPS = 40_000
EVAL_EVERY = 100
SNAPSHOTS = (1_000, 5_000, 10_000, 20_000)

REQUIRED_COLUMNS = {
    "step",
    "train_accuracy",
    "val_accuracy",
    "test_accuracy",
    "train_accuracy_113",
    "test_accuracy_113",
    "weight_norm",
}

PER_RUN_FIELDS = [
    "alpha", "seed", "run", "train_step", "test_step", "delay",
    "initial_norm", "norm_1000", "norm_5000", "norm_10000", "norm_20000",
    "final_norm", "min_norm", "norm_at_train_step", "norm_at_test_step",
    "final_train_accuracy", "final_val_accuracy", "final_test_accuracy",
    "status", "thresholds_113_match",
]

PER_ALPHA_FIELDS = [
    "alpha", "n_complete", "n_censored", "mean_delay", "median_delay",
    "delay_min", "delay_max", "delay_range",
    "n_paired", "mean_paired_delay_change", "median_paired_delay_change",
    "n_paired_train", "mean_delta_train", "median_delta_train",
    "n_paired_test", "mean_delta_test", "median_delta_test",
    "initial_norm_ratio_mean", "baseline_spread",
]

PAIRED_FIELDS = [
    "alpha", "seed", "run",
    "alpha_train_step", "baseline_train_step", "delta_train",
    "alpha_test_step", "baseline_test_step", "delta_test",
    "alpha_delay", "baseline_delay", "delta_delay",
]

CENSORED_FIELDS = [
    "alpha", "seed", "run", "train_step", "test_step", "status",
    "final_train_accuracy", "final_val_accuracy", "final_test_accuracy",
]


def _run_path(results_root: Path, alpha: float, seed: int) -> Path:
    """Mirror paths.run_directory while allowing an injectable results root."""
    fraction = f"fraction_{FRACTION:.2f}"
    if math.isclose(alpha, 1.0):
        return results_root / "replication" / fraction / f"seed_{seed}"
    return (results_root / "extension_init_scale" / f"alpha_{alpha:g}"
            / fraction / f"seed_{seed}")


def _run_name(results_root: Path, alpha: float, path: Path) -> str:
    if math.isclose(alpha, 1.0):
        return "../" + path.relative_to(results_root).as_posix()
    return path.relative_to(results_root / "extension_init_scale").as_posix()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"no evaluations in {path}")
    missing = REQUIRED_COLUMNS - set(rows[0])
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return rows


def _step_grid(rows: list[dict[str, str]], path: Path) -> list[int]:
    try:
        steps = [int(float(row["step"])) for row in rows]
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid step value in {path}") from error
    expected = list(range(0, STEPS + 1, EVAL_EVERY))
    if steps != expected:
        raise ValueError(f"{path} does not contain exactly steps 0..{STEPS} every {EVAL_EVERY}")
    return steps


def _norm_at(by_step: dict[int, dict[str, str]], step: int) -> float:
    row = by_step.get(step)
    if row is None:
        raise ValueError(f"missing evaluation at step {step}")
    return float(row["weight_norm"])


def _status(train_step: int | None, test_step: int | None) -> str:
    if train_step is None and test_step is None:
        return "both_not_reached"
    if train_step is None:
        return "train_not_reached"
    if test_step is None:
        return "test_not_reached"
    return "complete"


def load_run(results_root: Path, alpha: float, seed: int) -> dict[str, Any]:
    """Load and validate one run, keeping missing thresholds as None."""
    path = _run_path(results_root, alpha, seed)
    config_path = path / "config.json"
    metrics_path = path / "metrics.csv"
    if not config_path.is_file() or not metrics_path.is_file():
        raise FileNotFoundError(f"missing config.json or metrics.csv under {path}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("steps") != STEPS or config.get("eval_every") != EVAL_EVERY:
        raise ValueError(f"{path}: expected steps={STEPS}, eval_every={EVAL_EVERY}")
    if not math.isclose(float(config.get("fraction", -1)), FRACTION, abs_tol=1e-12):
        raise ValueError(f"{path}: expected fraction={FRACTION}")
    if config.get("seed") != seed:
        raise ValueError(f"{path}: expected seed={seed}")
    if not math.isclose(float(config.get("init_scale", 1.0)), alpha, abs_tol=1e-12):
        raise ValueError(f"{path}: expected init_scale={alpha:g}")

    rows = _read_rows(metrics_path)
    steps = _step_grid(rows, metrics_path)
    by_step = dict(zip(steps, rows))
    thresholds = summarize(rows)
    thresholds_113 = summarize(rows, "_113")
    final = rows[-1]
    train_step = thresholds["train_step"]
    test_step = thresholds["test_step"]

    record: dict[str, Any] = {
        "alpha": alpha,
        "seed": seed,
        "run": _run_name(results_root, alpha, path),
        "train_step": train_step,
        "test_step": test_step,
        "delay": thresholds["delay"],
        "initial_norm": _norm_at(by_step, 0),
        "final_norm": _norm_at(by_step, STEPS),
        "min_norm": min(float(row["weight_norm"]) for row in rows),
        "norm_at_train_step": _norm_at(by_step, train_step) if train_step is not None else None,
        "norm_at_test_step": _norm_at(by_step, test_step) if test_step is not None else None,
        "final_train_accuracy": float(final["train_accuracy"]),
        "final_val_accuracy": float(final["val_accuracy"]),
        "final_test_accuracy": float(final["test_accuracy"]),
        "status": _status(train_step, test_step),
        "thresholds_113_match": thresholds == thresholds_113,
    }
    for step in SNAPSHOTS:
        record[f"norm_{step}"] = _norm_at(by_step, step)
    return record


def _validate_pairs(runs: dict[tuple[float, int], dict[str, Any]]) -> None:
    for seed in SEEDS:
        if runs[(1.0, seed)]["delay"] is None:
            raise ValueError(f"baseline seed {seed} did not reach both thresholds")
    for alpha in ALPHAS:
        for seed in SEEDS:
            ratio = runs[(alpha, seed)]["initial_norm"] / runs[(1.0, seed)]["initial_norm"]
            if not math.isclose(ratio, alpha, rel_tol=1e-6, abs_tol=1e-12):
                raise ValueError(
                    f"alpha={alpha:g} seed={seed}: initial norm ratio {ratio:.6g} != alpha"
                )


def load_runs(results_root: Path | None = None) -> dict[tuple[float, int], dict[str, Any]]:
    root = Path(results_root) if results_root is not None else Path(RESULTS)
    runs = {(alpha, seed): load_run(root, alpha, seed)
            for alpha in ALPHAS for seed in SEEDS}
    _validate_pairs(runs)
    return runs


def _mean(values: list[float | int]) -> float | None:
    return statistics.mean(values) if values else None


def _median(values: list[float | int]) -> float | None:
    return statistics.median(values) if values else None


def _delta(a: dict[str, Any], b: dict[str, Any], key: str) -> int | None:
    if a[key] is None or b[key] is None:
        return None
    return a[key] - b[key]


def per_alpha_summary(runs: dict[tuple[float, int], dict[str, Any]]) -> list[dict[str, Any]]:
    baselines = {seed: runs[(1.0, seed)] for seed in SEEDS}
    baseline_delays = [run["delay"] for run in baselines.values() if run["delay"] is not None]
    baseline_spread = max(baseline_delays) - min(baseline_delays) if len(baseline_delays) >= 2 else None

    summaries = []
    for alpha in ALPHAS:
        alpha_runs = [runs[(alpha, seed)] for seed in SEEDS]
        complete = [run["delay"] for run in alpha_runs if run["delay"] is not None]
        delay_min = min(complete) if complete else None
        delay_max = max(complete) if complete else None
        delay_range = delay_max - delay_min if len(complete) >= 2 else None

        pairs = [(a, baselines[s]) for s, a in enumerate(alpha_runs)
                 if a["delay"] is not None and baselines[s]["delay"] is not None]
        delay_changes = [a["delay"] - b["delay"] for a, b in pairs]

        train_pairs = [(a, baselines[s]) for s, a in enumerate(alpha_runs)
                       if a["train_step"] is not None and baselines[s]["train_step"] is not None]
        test_pairs = [(a, baselines[s]) for s, a in enumerate(alpha_runs)
                      if a["test_step"] is not None and baselines[s]["test_step"] is not None]
        train_changes = [a["train_step"] - b["train_step"] for a, b in train_pairs]
        test_changes = [a["test_step"] - b["test_step"] for a, b in test_pairs]

        ratios = [a["initial_norm"] / baselines[s]["initial_norm"]
                  for s, a in enumerate(alpha_runs)]

        summaries.append({
            "alpha": alpha,
            "n_complete": len(complete),
            "n_censored": len(alpha_runs) - len(complete),
            "mean_delay": _mean(complete),
            "median_delay": _median(complete),
            "delay_min": delay_min,
            "delay_max": delay_max,
            "delay_range": delay_range,
            "n_paired": len(pairs),
            "mean_paired_delay_change": _mean(delay_changes),
            "median_paired_delay_change": _median(delay_changes),
            "n_paired_train": len(train_pairs),
            "mean_delta_train": _mean(train_changes),
            "median_delta_train": _median(train_changes),
            "n_paired_test": len(test_pairs),
            "mean_delta_test": _mean(test_changes),
            "median_delta_test": _median(test_changes),
            "initial_norm_ratio_mean": _mean(ratios),
            "baseline_spread": baseline_spread,
        })
    return summaries


def paired_changes(runs: dict[tuple[float, int], dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for alpha in ALPHAS:
        if math.isclose(alpha, 1.0):
            continue
        for seed in SEEDS:
            a, b = runs[(alpha, seed)], runs[(1.0, seed)]
            rows.append({
                "alpha": alpha,
                "seed": seed,
                "run": a["run"],
                "alpha_train_step": a["train_step"],
                "baseline_train_step": b["train_step"],
                "delta_train": _delta(a, b, "train_step"),
                "alpha_test_step": a["test_step"],
                "baseline_test_step": b["test_step"],
                "delta_test": _delta(a, b, "test_step"),
                "alpha_delay": a["delay"],
                "baseline_delay": b["delay"],
                "delta_delay": _delta(a, b, "delay"),
            })
    return rows


def censored_rows(runs: dict[tuple[float, int], dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {key: run[key] for key in CENSORED_FIELDS}
        for alpha in ALPHAS for seed in SEEDS
        if (run := runs[(alpha, seed)])["status"] != "complete"
    ]


def _fmt(value: Any, digits: int = 0) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}"
    return f"{value:,.0f}"


def _display_status(status: str) -> str:
    return {
        "complete": "complete",
        "both_not_reached": "both not reached",
        "train_not_reached": "train not reached",
        "test_not_reached": "test not reached",
    }[status]


def _baseline_text(runs: dict[tuple[float, int], dict[str, Any]]) -> str:
    delays = [runs[(1.0, seed)]["delay"] for seed in SEEDS]
    spread = max(delays) - min(delays) if len(delays) >= 2 else None
    return (f"Baseline delays (alpha = 1): {_fmt(delays[0])}, {_fmt(delays[1])}, "
            f"{_fmt(delays[2])}; spread = {_fmt(spread)} steps.")


def data_checks_markdown(runs: dict[tuple[float, int], dict[str, Any]]) -> str:
    lines = [
        "# Extension A data checks",
        "",
        f"Loaded {len(runs)} required runs: 12 extension runs and 3 shared alpha=1 baselines.",
        f"Every metrics.csv has 401 evaluations at steps 0..{STEPS} every {EVAL_EVERY}.",
        "All configs passed the protocol checks (fraction=0.3, steps=40000, eval_every=100).",
        "",
        "| alpha | seed | initial norm | matched baseline norm | ratio | expected | 114/113 thresholds | status |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for alpha in ALPHAS:
        for seed in SEEDS:
            run = runs[(alpha, seed)]
            base = runs[(1.0, seed)]
            ratio = run["initial_norm"] / base["initial_norm"]
            lines.append(
                f"| {alpha:g} | {seed} | {run['initial_norm']:.6f} | "
                f"{base['initial_norm']:.6f} | {ratio:.6f} | {alpha:g} | "
                f"{'match' if run['thresholds_113_match'] else 'MISMATCH'} | "
                f"{_display_status(run['status'])} |"
            )
    mismatches = sum(not runs[(alpha, seed)]["thresholds_113_match"]
                     for alpha in ALPHAS for seed in SEEDS)
    lines.extend([
        "",
        f"114-class vs 113-class threshold mismatches: {mismatches}.",
        _baseline_text(runs),
        "The other nine replication runs (25/35/40%) are outside the Extension A analysis.",
    ])
    return "\n".join(lines) + "\n"


def tables_markdown(runs: dict[tuple[float, int], dict[str, Any]],
                    summaries: list[dict[str, Any]],
                    changes: list[dict[str, Any]],
                    censored: list[dict[str, Any]]) -> str:
    lines = [
        "# Extension A tables",
        "",
        _baseline_text(runs),
        "Missing thresholds are shown as em dashes and are never replaced by the budget.",
        "",
        "## Per-run thresholds and weight norm",
        "",
        "| alpha | seed | train >=99.9% | test >=99% | delay | initial norm | norm@1k | norm@10k | final norm | final train | final test | status |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for alpha in ALPHAS:
        for seed in SEEDS:
            r = runs[(alpha, seed)]
            lines.append(
                f"| {alpha:g} | {seed} | {_fmt(r['train_step'])} | {_fmt(r['test_step'])} | "
                f"{_fmt(r['delay'])} | {_fmt(r['initial_norm'], 2)} | "
                f"{_fmt(r['norm_1000'], 1)} | {_fmt(r['norm_10000'], 1)} | "
                f"{_fmt(r['final_norm'], 1)} | {r['final_train_accuracy']:.4f} | "
                f"{r['final_test_accuracy']:.4f} | {_display_status(r['status'])} |"
            )

    lines.extend([
        "",
        "## Weight norm at threshold crossings",
        "",
        "| alpha | seed | norm at train threshold | norm at test threshold | final norm |",
        "|---|---|---|---|---|",
    ])
    for alpha in ALPHAS:
        for seed in SEEDS:
            r = runs[(alpha, seed)]
            lines.append(
                f"| {alpha:g} | {seed} | {_fmt(r['norm_at_train_step'], 2)} | "
                f"{_fmt(r['norm_at_test_step'], 2)} | {_fmt(r['final_norm'], 2)} |"
            )

    lines.extend([
        "",
        "## Per-alpha paired summary",
        "",
        "| alpha | n_complete | mean delay | median delay | delay range | n_paired | median delta delay | n_paired train | median delta train | n_paired test | median delta test | initial norm ratio |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ])
    for s in summaries:
        lines.append(
            f"| {s['alpha']:g} | {s['n_complete']} | {_fmt(s['mean_delay'], 1)} | "
            f"{_fmt(s['median_delay'], 1)} | {_fmt(s['delay_range'])} | "
            f"{s['n_paired']} | {_fmt(s['median_paired_delay_change'])} | "
            f"{s['n_paired_train']} | {_fmt(s['median_delta_train'])} | "
            f"{s['n_paired_test']} | {_fmt(s['median_delta_test'])} | "
            f"{_fmt(s['initial_norm_ratio_mean'], 4)} |"
        )

    lines.extend([
        "",
        "## Paired changes against the matched alpha=1 seed",
        "",
        "| alpha | seed | delta train step | delta test step | delta delay |",
        "|---|---|---|---|---|",
    ])
    for row in changes:
        lines.append(
            f"| {row['alpha']:g} | {row['seed']} | {_fmt(row['delta_train'])} | "
            f"{_fmt(row['delta_test'])} | {_fmt(row['delta_delay'])} |"
        )

    lines.extend([
        "",
        "## Censored runs",
        "",
        "| alpha | seed | train >=99.9% | test >=99% | final train | final test | status |",
        "|---|---|---|---|---|---|---|",
    ])
    if censored:
        for row in censored:
            lines.append(
                f"| {row['alpha']:g} | {row['seed']} | {_fmt(row['train_step'])} | "
                f"{_fmt(row['test_step'])} | {row['final_train_accuracy']:.4f} | "
                f"{row['final_test_accuracy']:.4f} | {_display_status(row['status'])} |"
            )
    else:
        lines.append("| — | — | — | — | — | — | none |")

    lines.extend([
        "",
        "Notes:",
        "- n_complete counts runs that reach both thresholds; mean/median delay use only those runs.",
        "- n_paired counts matched seeds with a delay in both the alpha run and alpha=1.",
        "- delta train/test use their own threshold-specific pair counts; they are not delay pairs.",
        "- alpha=0.25 has one complete delay, so its mean/median and paired change describe one seed.",
    ])
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row[key] for key in fields})


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=Path(RESULTS))
    parser.add_argument("--output-dir", type=Path, default=Path(REPORTS) / "extension_init_scale")
    parser.add_argument("--check-only", action="store_true",
                        help="only write data_checks.md and print the validation summary")
    args = parser.parse_args()

    runs = load_runs(args.results_dir)
    output_dir = args.output_dir
    _write_text(output_dir / "data_checks.md", data_checks_markdown(runs))
    print(f"Loaded {len(runs)} runs; {_baseline_text(runs)}")
    if args.check_only:
        return

    per_run = [runs[(alpha, seed)] for alpha in ALPHAS for seed in SEEDS]
    summaries = per_alpha_summary(runs)
    changes = paired_changes(runs)
    censored = censored_rows(runs)

    _write_csv(output_dir / "per_run.csv", per_run, PER_RUN_FIELDS)
    _write_csv(output_dir / "paired_summary.csv", summaries, PER_ALPHA_FIELDS)
    _write_csv(output_dir / "paired_changes.csv", changes, PAIRED_FIELDS)
    _write_csv(output_dir / "censored.csv", censored, CENSORED_FIELDS)
    _write_text(output_dir / "tables.md",
                tables_markdown(runs, summaries, changes, censored))

    for row in summaries:
        print(f"alpha={row['alpha']:g} n_complete={row['n_complete']} "
              f"mean_delay={_fmt(row['mean_delay'], 1)} n_paired={row['n_paired']} "
              f"median_delta_delay={_fmt(row['median_paired_delay_change'])}")
    print(f"wrote {output_dir}")


if __name__ == "__main__":
    main()
