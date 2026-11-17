import csv
import json
from pathlib import Path
import tempfile
import unittest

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
            (directory / "checkpoint.pt").write_bytes(b"presence check only")
            with (directory / "metrics.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerows([["step", "test_accuracy"], [0, 0.01], [100, 0.5]])
            self.assertEqual(job_status(job), "incomplete")
            with (directory / "metrics.csv").open("a", newline="") as stream:
                csv.writer(stream).writerow([200, 1.0])
            self.assertEqual(job_status(job), "complete")
            job["seed"] = 1
            self.assertEqual(job_status(job), "conflict")


if __name__ == "__main__":
    unittest.main()
