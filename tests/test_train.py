import csv
import json
from pathlib import Path

import torch
import pytest

import grokking.train as training
from grokking.analysis.summarize import summarize_runs
from grokking.experiments import job_status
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


@pytest.fixture
def tiny_splits():
    x = torch.tensor([[1, 2, 113], [3, 4, 113], [5, 6, 113], [7, 8, 113]])
    y = torch.tensor([3, 7, 11, 15])
    return ((x[:2], y[:2]), (x[2:3], y[2:3]), (x[3:], y[3:]))


DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))]


def assert_completed_run(directory, steps, eval_every):
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert config["steps"] == steps
    job = dict(config, steps=steps, eval_every=eval_every, output_dir=directory)
    assert job_status(job) == "complete"
    summary = summarize_runs(directory)[0]
    assert summary["last_step"] == summary["requested_steps"] == steps
    assert summary["budget_reached"] is True


@pytest.mark.parametrize("device", DEVICES)
def test_resume_discards_log_after_checkpoint(tmp_path, monkeypatch, tiny_splits, device):
    complete, resumed = tmp_path / "complete", tmp_path / "resumed"
    options = dict(steps=3, eval_every=1, device=device)
    run(TrainConfig(**options, output_dir=complete), tiny_splits)
    save = training._save_checkpoint

    def interrupt(path, step, *args):
        if step == 2:
            raise RuntimeError("interrupted after CSV append")
        return save(path, step, *args)

    with monkeypatch.context() as context:
        context.setattr(training, "_save_checkpoint", interrupt)
        with pytest.raises(RuntimeError, match="interrupted after CSV append"):
            run(TrainConfig(**options, output_dir=resumed), tiny_splits)
    assert torch.load(resumed / "checkpoint.pt", weights_only=False)["step"] == 1
    # Even an incomplete trailing write must not invalidate the committed prefix.
    with (resumed / "metrics.csv").open("a", encoding="utf-8") as stream:
        stream.write("3,partial")
    run(TrainConfig(**options, output_dir=resumed, resume=True), tiny_splits)
    with (resumed / "metrics.csv").open(newline="") as stream:
        assert [int(row["step"]) for row in csv.DictReader(stream)] == [0, 1, 2, 3]
    expected = torch.load(complete / "checkpoint.pt", weights_only=False)["model"]
    actual = torch.load(resumed / "checkpoint.pt", weights_only=False)["model"]
    for key in expected:
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    assert_completed_run(resumed, 3, 1)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("eval_every", [1, 2])
def test_resume_updates_budget_and_remains_retryable(
        tmp_path, monkeypatch, tiny_splits, device, eval_every):
    run(TrainConfig(steps=1, eval_every=eval_every, device=device,
                    output_dir=tmp_path), tiny_splits)
    original = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    options = dict(steps=2, eval_every=eval_every, device=device,
                   output_dir=tmp_path, resume=True)
    # Interrupt once more after resume preparation, before the next checkpoint.
    with monkeypatch.context() as context:
        def interrupt(*args, **kwargs):
            raise RuntimeError("interrupted during resumed training")
        context.setattr(torch.optim.AdamW, "step", interrupt)
        with pytest.raises(RuntimeError, match="interrupted during resumed training"):
            run(TrainConfig(**options), tiny_splits)
    updated = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    assert updated == dict(original, steps=2)
    run(TrainConfig(**options), tiny_splits)
    assert_completed_run(tmp_path, 2, eval_every)


def test_resume_rejects_budget_before_checkpoint_without_modifying_files(tmp_path, tiny_splits):
    run(TrainConfig(steps=2, eval_every=1, device="cpu", output_dir=tmp_path), tiny_splits)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="steps cannot be less than checkpoint step"):
        run(TrainConfig(steps=1, eval_every=1, device="cpu", output_dir=tmp_path,
                        resume=True), tiny_splits)
    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before
