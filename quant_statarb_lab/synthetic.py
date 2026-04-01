from __future__ import annotations

import numpy as np
import pandas as pd


def generate_synthetic_prices(seed: int, n_assets: int, n_steps: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    market = rng.normal(0.0004, 0.009, n_steps)
    sectors = rng.normal(0.0, 0.005, (n_steps, 3))
    idio = rng.normal(0.0, 0.012, (n_steps, n_assets))

    returns = np.zeros((n_steps, n_assets))
    for asset in range(n_assets):
        sector_idx = asset % sectors.shape[1]
        beta_market = 0.8 + 0.35 * rng.random()
        beta_sector = 0.5 + 0.4 * rng.random()
        returns[:, asset] = beta_market * market + beta_sector * sectors[:, sector_idx] + idio[:, asset]

    # Inject a few controlled mean-reverting pair structures.
    pair_count = min(n_assets // 2, 3)
    for pair_idx in range(pair_count):
        left = pair_idx * 2
        right = left + 1
        residual = np.zeros(n_steps)
        shocks = rng.normal(0.0, 0.006, n_steps)
        for t in range(1, n_steps):
            residual[t] = 0.92 * residual[t - 1] + shocks[t]
        returns[:, right] = returns[:, left] + np.diff(np.r_[0.0, residual])

    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    columns = [f"Asset_{idx + 1:02d}" for idx in range(n_assets)]
    index = pd.date_range("2021-01-01", periods=n_steps, freq="B")
    return pd.DataFrame(prices, index=index, columns=columns)

