from grokking.analysis.metrics import summarize


def test_summary_uses_first_evaluated_crossing():
    rows = [
        {"step": 0, "train_accuracy": 0.01, "test_accuracy": 0.01},
        {"step": 100, "train_accuracy": 1.0, "test_accuracy": 0.10},
        {"step": 200, "train_accuracy": 1.0, "test_accuracy": 0.995},
        {"step": 300, "train_accuracy": 1.0, "test_accuracy": 1.0},
    ]
    assert summarize(rows) == {"train_step": 100, "test_step": 200, "delay": 100}


def test_summary_does_not_replace_missing_crossing_with_budget():
    rows = [
        {"step": 0, "train_accuracy": 0.01, "test_accuracy": 0.01},
        {"step": 40000, "train_accuracy": 1.0, "test_accuracy": 0.98},
    ]
    assert summarize(rows) == {"train_step": 40000, "test_step": None, "delay": None}
