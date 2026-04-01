from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BacktestConfig:
    seed: int = 7
    n_assets: int = 8
    n_steps: int = 756
    training_window: int = 252
    test_window: int = 63
    entry_z: float = 1.5
    exit_z: float = 0.35
    stop_z: float = 3.0
    transaction_cost_bps: float = 7.5
    top_k_pairs: int = 5
    min_correlation: float = 0.65
    max_half_life: float = 40.0


def load_config(path: str | Path) -> BacktestConfig:
    raw = json.loads(Path(path).read_text())
    return BacktestConfig(**raw)

