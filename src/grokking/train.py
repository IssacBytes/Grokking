"""Train and evaluate the fixed-split modular-addition model."""

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.nn import functional as F

from grokking.data.grokking_data import make_split
from grokking.model import GrokkingTransformer
from grokking.paths import run_directory


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 40_000
    seed: int = 0
    fraction: float = 0.3
    device: str = "cuda"
    output_dir: Path | None = None
    eval_every: int = 100
    resume: bool = False
    init_scale: float = 1.0


def metric_values(logits: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    result = {}
    for suffix, chosen in (("", logits), ("_113", logits[:, :113])):
        log_probs = F.log_softmax(chosen.double(), dim=-1)
        result[f"accuracy{suffix}"] = (chosen.argmax(dim=-1) == labels).double().mean().item()
        result[f"loss{suffix}"] = F.nll_loss(log_probs, labels).item()
    return result


def make_optimizer_scheduler(model: GrokkingTransformer):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001, weight_decay=1,
        betas=(0.9, 0.98), eps=1e-8, amsgrad=False,
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min(step / 10, 1),
    )
    return optimizer, scheduler


@torch.no_grad()
def evaluate(model: GrokkingTransformer, splits) -> dict[str, float]:
    was_training = model.training
    model.eval()
    values = {}
    for name, (tokens, labels) in zip(("train", "val", "test"), splits):
        logits = model(tokens)
        for key, value in metric_values(logits, labels).items():
            values[f"{name}_{key}"] = value
    total = sum(parameter.detach().double().square().sum() for parameter in model.parameters())
    values["weight_norm"] = total.sqrt().item()
    model.train(was_training)
    return values


def _save_checkpoint(path, step, model, optimizer, scheduler):
    state = {
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "python_rng": random.getstate(),
    }
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def _record(path, row):
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _reconcile_metrics(path, checkpoint_step, eval_every, steps):
    """Keep only committed evaluations on the resumed run's logging schedule."""
    expected = list(range(0, checkpoint_step + 1, eval_every))
    if checkpoint_step == steps and expected[-1] != steps:
        expected.append(steps)
    rows = []
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames
        for step in expected:
            row = next(reader, None)
            if (row is None or row.get("step") != str(step)
                    or None in row or any(value is None for value in row.values())):
                raise ValueError("metrics do not contain the committed evaluation prefix")
            rows.append(row)
        # Ignore the uncommitted tail, including partially written CSV records.
        # An old off-schedule final evaluation is also omitted when extending.
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _write_config(path, metadata):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary.replace(path)


def run(config: TrainConfig, splits=None) -> Path:
    if config.steps < 0 or config.eval_every < 1:
        raise ValueError("steps must be nonnegative and eval_every must be positive")
    if not 0 < config.init_scale < float("inf"):
        raise ValueError("init_scale must be positive and finite")
    output_dir = (Path(config.output_dir) if config.output_dir is not None else
                  run_directory(config.fraction, config.seed, config.init_scale))
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    if splits is None:
        splits = make_split(config.fraction)
    splits = tuple((x.to(device), y.to(device)) for x, y in splits)
    model = GrokkingTransformer().to(device)
    if config.init_scale != 1:
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.mul_(config.init_scale)
    optimizer, scheduler = make_optimizer_scheduler(model)
    checkpoint_path = output_dir / "checkpoint.pt"
    metrics_path = output_dir / "metrics.csv"
    if config.resume:
        if not checkpoint_path.exists() or not metrics_path.exists():
            raise FileNotFoundError("resume requires checkpoint.pt and metrics.csv")
        saved_config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
        for key in ("seed", "fraction", "eval_every", "init_scale"):
            saved_value = saved_config.get(key, 1.0 if key == "init_scale" else None)
            if saved_value != getattr(config, key):
                raise ValueError(f"resume cannot change {key}: {saved_value} -> {getattr(config, key)}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        if config.steps < checkpoint["step"]:
            raise ValueError("steps cannot be less than checkpoint step")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        torch.set_rng_state(checkpoint["torch_rng"].cpu())
        if checkpoint["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint["cuda_rng"]])
        random.setstate(checkpoint["python_rng"])
        _reconcile_metrics(metrics_path, checkpoint["step"], config.eval_every, config.steps)
        saved_config["steps"] = config.steps
        _write_config(output_dir / "config.json", saved_config)
        start = checkpoint["step"] + 1
    else:
        if metrics_path.exists() or checkpoint_path.exists():
            raise FileExistsError("run output already exists; use --resume or another directory")
        metadata = asdict(config)
        metadata["output_dir"] = str(output_dir)
        metadata.update({"torch_version": torch.__version__, "cuda_version": torch.version.cuda,
                         "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None})
        _write_config(output_dir / "config.json", metadata)
        _record(metrics_path, {"step": 0, **evaluate(model, splits)})
        _save_checkpoint(checkpoint_path, 0, model, optimizer, scheduler)
        start = 1

    x_train, y_train = splits[0]
    model.train()
    for step in range(start, config.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x_train)
        loss = F.nll_loss(F.log_softmax(logits.double(), dim=-1), y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if step % config.eval_every == 0 or step == config.steps:
            row = {"step": step, **evaluate(model, splits)}
            _record(metrics_path, row)
            _save_checkpoint(checkpoint_path, step, model, optimizer, scheduler)
            print(f"step={step} train_acc={row['train_accuracy']:.4f} "
                  f"test_acc={row['test_accuracy']:.4f} test_loss={row['test_loss']:.6g}", flush=True)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=0.3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-scale", type=float, default=1.0)
    args = parser.parse_args()
    run(TrainConfig(**vars(args)))


if __name__ == "__main__":
    main()
