"""Threshold statistics independent of plotting and PyTorch."""

import math


def committed_rows(reader, checkpoint_step, eval_every, steps):
    """Read the scheduled evaluations covered by the checkpoint, leaving any tail unread."""
    expected = list(range(0, checkpoint_step + 1, eval_every))
    if checkpoint_step == steps and steps % eval_every:
        expected.append(steps)
    for step in expected:
        row = next(reader, None)
        if (row is None or row.get("step") != str(step) or None in row
                or not all(value is not None and math.isfinite(float(value)) for value in row.values())):
            raise ValueError(f"metrics missing or invalid at committed step {step}")
        yield row


def summarize(rows, suffix="") -> dict[str, int | None]:
    train_step = next((int(row["step"]) for row in rows
                       if float(row[f"train_accuracy{suffix}"]) >= 0.999), None)
    test_step = next((int(row["step"]) for row in rows
                      if float(row[f"test_accuracy{suffix}"]) >= 0.99), None)
    delay = test_step - train_step if train_step is not None and test_step is not None else None
    return {"train_step": train_step, "test_step": test_step, "delay": delay}
