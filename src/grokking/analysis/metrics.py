"""Threshold statistics independent of plotting and PyTorch."""


def summarize(rows, suffix="") -> dict[str, int | None]:
    train_step = next((int(row["step"]) for row in rows
                       if float(row[f"train_accuracy{suffix}"]) >= 0.999), None)
    test_step = next((int(row["step"]) for row in rows
                      if float(row[f"test_accuracy{suffix}"]) >= 0.99), None)
    delay = test_step - train_step if train_step is not None and test_step is not None else None
    return {"train_step": train_step, "test_step": test_step, "delay": delay}
