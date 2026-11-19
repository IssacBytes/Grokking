import csv
import json
from pathlib import Path
import tempfile
import unittest
import sys

import pytest
import torch

from grokking import experiments, paths, train

from grokking.experiments import expand_config, job_status
from grokking.paths import ROOT


class ExperimentPlanTests(unittest.TestCase):
    def test_shared_baselines_make_24_unique_runs(self):
        replication = expand_config(ROOT / "configs/replication.json")
        extension = expand_config(ROOT / "configs/extension_init_scale.json")
        core = {job["output_dir"] for job in replication}
        extra = {job["output_dir"] for job in extension}
        self.assertEqual(len(core), 12)
        self.assertEqual(len(extra), 15)
        self.assertEqual(len(core & extra), 3)
        self.assertEqual(len(core | extra), 24)

    def test_completion_requires_matching_protocol_and_full_log(self):
        job = expand_config(ROOT / "configs/milestone2.json")[0]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            job.update(output_dir=directory, steps=200)
            saved = {k: v for k, v in job.items() if k != "output_dir"}
            saved.pop("init_scale")  # legacy alpha=1 records are supported
            (directory / "config.json").write_text(json.dumps(saved), encoding="utf-8")
            checkpoint = directory / "checkpoint.pt"
            torch.save({"step": 100}, checkpoint)
            with (directory / "metrics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows([["step", "test_accuracy"], [0, 0.01], [100, 0.5]])
            self.assertEqual(job_status(job), "incomplete")
            with (directory / "metrics.csv").open("a", newline="") as stream:
                csv.writer(stream).writerow([200, 1.0])
            self.assertEqual(job_status(job), "incomplete")
            torch.save({"step": 200}, checkpoint)
            self.assertEqual(job_status(job), "complete")
            checkpoint.write_bytes(b"damaged")
            self.assertEqual(job_status(job), "conflict")
            torch.save({"step": 200}, checkpoint)
            job["seed"] = 1
            self.assertEqual(job_status(job), "conflict")


@pytest.mark.parametrize("partial_tail", [True, False], ids=["partial-csv", "final-csv"])
def test_planner_executes_resume_after_interrupted_final_save(tmp_path, monkeypatch, partial_tail):
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps(dict(name="resume", steps=2, eval_every=1, device="cpu",
                                      seeds=[0], fractions=[0.01], init_scales=[1])))
    monkeypatch.setattr(paths, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    job, = expand_config(config)
    directory = job["output_dir"]
    save = train._save_checkpoint

    def interrupted_save(path, step, *args):
        if step == 2:
            raise RuntimeError("interrupted final save")
        save(path, step, *args)

    with monkeypatch.context() as patch:
        patch.setattr(train, "_save_checkpoint", interrupted_save)
        with pytest.raises(RuntimeError, match="interrupted final save"):
            train.run(train.TrainConfig(**job))
    metrics = directory / "metrics.csv"
    if partial_tail:
        lines = metrics.read_bytes().splitlines(keepends=True)
        metrics.write_bytes(b"".join(lines[:-1]) + b"2,incomplete")
    assert job_status(job) == "incomplete"
    monkeypatch.setattr(sys, "argv", ["experiments", "--config", str(config), "--execute", "--resume"])
    experiments.main()
    assert torch.load(directory / "checkpoint.pt", weights_only=True)["step"] == 2
    with metrics.open(newline="") as stream:
        assert [row["step"] for row in csv.DictReader(stream)] == ["0", "1", "2"]
    assert job_status(job) == "complete"


if __name__ == "__main__":
    unittest.main()
