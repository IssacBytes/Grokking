"""Preview an experiment matrix; execute sequentially only with --execute."""

import argparse
import csv
import itertools
import json
import math
import pickle
from pathlib import Path
import subprocess
import sys

import torch

from grokking.analysis.metrics import committed_rows

from grokking.paths import ROOT, run_directory


def expand_config(path: Path) -> list[dict]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {"name", "steps", "eval_every", "device", "seeds", "fractions", "init_scales"}
    if set(config) != required:
        raise ValueError(f"configuration must contain exactly {sorted(required)}")
    if not isinstance(config["steps"], int) or config["steps"] <= 0:
        raise ValueError("steps must be a positive integer")
    if not isinstance(config["eval_every"], int) or config["eval_every"] <= 0:
        raise ValueError("eval_every must be a positive integer")
    for key in ("seeds", "fractions", "init_scales"):
        if not isinstance(config[key], list) or not config[key]:
            raise ValueError(f"{key} must be a nonempty list")
    jobs, destinations = [], set()
    for fraction, alpha, seed in itertools.product(
            config["fractions"], config["init_scales"], config["seeds"]):
        if not isinstance(seed, int) or seed < 0:
            raise ValueError("seeds must be nonnegative integers")
        if not 0 < fraction < 0.9 or not math.isclose(fraction * 100, round(fraction * 100)):
            raise ValueError("fractions must be between 0 and 0.9 in whole percentage points")
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("init_scales must be finite and positive")
        output = run_directory(fraction, seed, alpha)
        if output in destinations:
            raise ValueError(f"duplicate experiment destination: {output}")
        destinations.add(output)
        jobs.append(dict(seed=seed, fraction=fraction, init_scale=alpha,
                         steps=config["steps"], eval_every=config["eval_every"],
                         device=config["device"], output_dir=output))
    return jobs


def job_status(job: dict) -> str:
    directory = job["output_dir"]
    if not directory.exists() or not any(directory.iterdir()):
        return "new"
    try:
        saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        for key in ("seed", "fraction", "init_scale", "steps", "eval_every"):
            if saved.get(key, 1.0 if key == "init_scale" else None) != job[key]:
                return "conflict"
        step = torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)["step"]
        if type(step) is not int or not 0 <= step <= job["steps"]:
            return "conflict"
        with (directory / "metrics.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            list(committed_rows(reader, step, job["eval_every"], job["steps"]))
            if step < job["steps"] or stream.read(1):
                return "incomplete"
        return "complete"
    except (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError,
            IndexError, csv.Error, pickle.UnpicklingError):
        return "conflict"


def command_for(job: dict, resume: bool = False) -> list[str]:
    command = [sys.executable, "-m", "grokking.train"]
    for key, value in job.items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    if resume:
        command.append("--resume")
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/replication.json")
    parser.add_argument("--execute", action="store_true", help="actually run pending jobs")
    parser.add_argument("--resume", action="store_true", help="resume incomplete jobs")
    args = parser.parse_args()
    jobs = expand_config(args.config)
    statuses = [job_status(job) for job in jobs]
    for job, status in zip(jobs, statuses):
        print(f"[{status}] {job['output_dir'].relative_to(ROOT)}", flush=True)
        if status != "complete":
            print(subprocess.list2cmdline(command_for(job, status == "incomplete")), flush=True)
    print(f"{len(jobs)} jobs; {statuses.count('complete')} complete. "
          + ("Executing pending jobs." if args.execute else "Preview only; no training started."), flush=True)
    if not args.execute:
        return
    if "conflict" in statuses or ("incomplete" in statuses and not args.resume):
        parser.error("resolve conflicting output, or pass --resume for incomplete jobs")
    for job, status in zip(jobs, statuses):
        if status != "complete":
            subprocess.run(command_for(job, status == "incomplete"), check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
