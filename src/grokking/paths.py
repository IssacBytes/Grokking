"""Shared paths for this research checkout."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
REPORTS = ROOT / "reports"
MILESTONE2 = ROOT / "milestone2"
BASELINE_RUN = RESULTS / "replication/fraction_0.30/seed_0"
PAPER_PAGE = ROOT / "references/figures/nanda-page3-600.png"


def run_directory(fraction: float, seed: int, init_scale: float = 1.0) -> Path:
    """Alpha=1 is shared between replication and the initialization extension."""
    if init_scale == 1:
        return RESULTS / "replication" / f"fraction_{fraction:.2f}" / f"seed_{seed}"
    return (RESULTS / "extension_init_scale" / f"alpha_{init_scale:g}"
            / f"fraction_{fraction:.2f}" / f"seed_{seed}")
