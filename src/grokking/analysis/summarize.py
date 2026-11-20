"""Write per-run threshold statistics from saved CSVs without loading models."""

import argparse
import csv
import json
from pathlib import Path

from grokking.analysis.metrics import summarize
from grokking.paths import REPORTS, RESULTS


def summarize_runs(results_dir: Path, *, shared_baselines_only: bool = False) -> list[dict]:
    summaries = []
    for metrics_path in sorted(results_dir.rglob("metrics.csv")):
        run_dir = metrics_path.parent
        config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        scale = config.get("init_scale", 1.0)
        if shared_baselines_only and (config["fraction"] != 0.3 or scale != 1):
            continue
        with metrics_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        if not rows:
            continue
        steps = [int(row["step"]) for row in rows]
        if steps != sorted(set(steps)):
            raise ValueError(f"duplicate or unordered steps: {metrics_path}")
        final = rows[-1]
        summaries.append({
            "run": run_dir.relative_to(results_dir).as_posix(), "seed": config["seed"],
            "fraction": config["fraction"], "init_scale": scale,
            "last_step": steps[-1], "requested_steps": config["steps"],
            "budget_reached": steps[-1] == config["steps"], **summarize(rows),
            "final_train_accuracy": final["train_accuracy"],
            "final_val_accuracy": final["val_accuracy"],
            "final_test_accuracy": final["test_accuracy"],
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS / "replication")
    parser.add_argument("--output", type=Path, default=REPORTS / "replication/summary.csv")
    args = parser.parse_args()
    rows = summarize_runs(args.results_dir)
    if args.results_dir.resolve().name == "extension_init_scale":
        replication = args.results_dir.resolve().parent / "replication"
        for row in summarize_runs(replication, shared_baselines_only=True):
            row["run"] = (Path("..") / "replication" / row["run"]).as_posix()
            rows.append(row)
        rows.sort(key=lambda row: (row["init_scale"], row["seed"]))
    if not rows:
        parser.error("no saved runs found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(args.output)


if __name__ == "__main__":
    main()
