from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PairCandidate:
    left: str
    right: str
    correlation: float
    hedge_ratio: float
    half_life: float
    ar1_phi: float
    spread_mean: float
    spread_std: float
    score: float


def _safe_std(values: pd.Series) -> float:
    std = float(values.std(ddof=1))
    return std if std > 1e-8 else 1e-8


def estimate_hedge_ratio(left: pd.Series, right: pd.Series) -> float:
    x = np.asarray(left)
    y = np.asarray(right)
    denom = float(np.dot(x, x))
    if denom <= 1e-12:
        return 1.0
    return float(np.dot(x, y) / denom)


def compute_spread(left: pd.Series, right: pd.Series, hedge_ratio: float) -> pd.Series:
    return right - hedge_ratio * left


def estimate_ar1_phi(spread: pd.Series) -> float:
    lagged = spread.shift(1).dropna()
    current = spread.loc[lagged.index]
    x = lagged.to_numpy()
    y = current.to_numpy()
    x_mean = x.mean()
    y_mean = y.mean()
    denom = float(np.dot(x - x_mean, x - x_mean))
    if denom <= 1e-12:
        return 1.0
    phi = float(np.dot(x - x_mean, y - y_mean) / denom)
    return phi


def estimate_half_life(spread: pd.Series) -> float:
    lagged = spread.shift(1).dropna()
    delta = spread.diff().dropna()
    aligned = lagged.index.intersection(delta.index)
    x = lagged.loc[aligned].to_numpy()
    y = delta.loc[aligned].to_numpy()
    x_mean = x.mean()
    y_mean = y.mean()
    denom = float(np.dot(x - x_mean, x - x_mean))
    if denom <= 1e-12:
        return np.inf
    beta = float(np.dot(x - x_mean, y - y_mean) / denom)
    if beta >= 0:
        return np.inf
    return float(-np.log(2.0) / beta)


def screen_pairs(
    prices: pd.DataFrame,
    min_correlation: float,
    max_half_life: float,
    top_k: int,
) -> list[PairCandidate]:
    log_prices = np.log(prices.clip(lower=1e-6))
    candidates: list[PairCandidate] = []
    for left_name, right_name in combinations(log_prices.columns, 2):
        left = log_prices[left_name]
        right = log_prices[right_name]
        corr = float(left.corr(right))
        if not np.isfinite(corr) or corr < min_correlation:
            continue
        hedge_ratio = estimate_hedge_ratio(left, right)
        spread = compute_spread(left, right, hedge_ratio)
        spread_std = _safe_std(spread)
        phi = estimate_ar1_phi(spread)
        half_life = estimate_half_life(spread)
        if not np.isfinite(half_life) or half_life > max_half_life:
            continue
        reversion = max(0.0, 1.0 - min(abs(phi), 1.5))
        score = corr * reversion / (1.0 + half_life / 10.0) / spread_std
        candidates.append(
            PairCandidate(
                left=left_name,
                right=right_name,
                correlation=corr,
                hedge_ratio=hedge_ratio,
                half_life=half_life,
                ar1_phi=phi,
                spread_mean=float(spread.mean()),
                spread_std=spread_std,
                score=score,
            )
        )
    return sorted(candidates, key=lambda item: item.score, reverse=True)[:top_k]

