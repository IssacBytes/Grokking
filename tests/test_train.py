import csv
from pathlib import Path

import torch
import pytest

from grokking.model import GrokkingTransformer
from grokking.train import TrainConfig, make_optimizer_scheduler, metric_values, run


def test_equal_sign_logit_changes_only_114_class_result():
    logits = torch.zeros((1, 114))
    logits[0, 2] = 3
    logits[0, 113] = 4
    result = metric_values(logits, torch.tensor([2]))
    assert result["accuracy"] == 0
    assert result["accuracy_113"] == 1
    assert result["loss"] > result["loss_113"]


def test_warmup_starts_at_zero_and_reaches_base_rate_after_ten_scheduler_steps():
    model = GrokkingTransformer()
    optimizer, scheduler = make_optimizer_scheduler(model)
    assert optimizer.param_groups[0]["lr"] == 0
    for step in range(1, 11):
        optimizer.step()
        scheduler.step()
        assert abs(optimizer.param_groups[0]["lr"] - step * 0.0001) < 1e-10


def test_short_run_and_resume_reproduce_uninterrupted_weights(tmp_path: Path):
    x = torch.tensor([[1, 2, 113], [3, 4, 113], [5, 6, 113], [7, 8, 113]])
    y = torch.tensor([3, 7, 11, 15])
    splits = ((x[:2], y[:2]), (x[2:3], y[2:3]), (x[3:], y[3:]))
    complete = tmp_path / "complete"
    resumed = tmp_path / "resumed"
    run(TrainConfig(steps=2, device="cpu", output_dir=complete, eval_every=1), splits)
    run(TrainConfig(steps=1, device="cpu", output_dir=resumed, eval_every=1), splits)
    run(TrainConfig(steps=2, device="cpu", output_dir=resumed, eval_every=1, resume=True), splits)
    with (resumed / "metrics.csv").open(newline="") as f:
        assert [int(row["step"]) for row in csv.DictReader(f)] == [0, 1, 2]
    a = torch.load(complete / "checkpoint.pt", weights_only=False)["model"]
    b = torch.load(resumed / "checkpoint.pt", weights_only=False)["model"]
    for key in a:
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


def test_initialization_scale_preserves_paired_seed_and_zero_biases(tmp_path: Path):
    x = torch.tensor([[1, 2, 113]])
    y = torch.tensor([3])
    splits = ((x, y), (x, y), (x, y))
    states = []
    for alpha in (1.0, 2.0):
        directory = tmp_path / str(alpha)
        run(TrainConfig(steps=0, device="cpu", output_dir=directory, init_scale=alpha), splits)
        states.append(torch.load(directory / "checkpoint.pt", weights_only=False)["model"])
    for key in states[0]:
        torch.testing.assert_close(states[1][key], states[0][key] * 2, rtol=0, atol=0)
    assert torch.count_nonzero(states[1]["b_in"]) == 0
    assert torch.count_nonzero(states[1]["b_out"]) == 0


def test_resume_rejects_a_different_data_fraction(tmp_path: Path):
    x = torch.tensor([[1, 2, 113]])
    y = torch.tensor([3])
    splits = ((x, y), (x, y), (x, y))
    run(TrainConfig(steps=0, device="cpu", output_dir=tmp_path), splits)
    with pytest.raises(ValueError, match="resume cannot change fraction"):
        run(TrainConfig(steps=1, device="cpu", output_dir=tmp_path,
                        fraction=0.4, resume=True), splits)
