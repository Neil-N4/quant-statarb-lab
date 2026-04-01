from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import BacktestConfig
from .metrics import annualized_return, annualized_volatility, max_drawdown, sharpe_ratio
from .pairs import PairCandidate, compute_spread, screen_pairs
from .signals import SignalState, next_position


@dataclass(frozen=True)
class BacktestSummary:
    selected_pairs: list[tuple[pd.Timestamp, PairCandidate]]
    returns: pd.Series
    trade_count: int
    turnover: float
    metrics: dict[str, float]


def _pair_leg_return(
    returns: pd.DataFrame,
    candidate: PairCandidate,
    position: int,
) -> float:
    gross = 1.0 + abs(candidate.hedge_ratio)
    w_left = candidate.hedge_ratio / gross
    w_right = 1.0 / gross
    left_ret = float(returns[candidate.left])
    right_ret = float(returns[candidate.right])
    spread_return = right_ret * w_right - left_ret * w_left
    return position * spread_return


def run_backtest(prices: pd.DataFrame, config: BacktestConfig) -> BacktestSummary:
    asset_returns = prices.pct_change().fillna(0.0)
    strategy_returns: list[float] = []
    strategy_index: list[pd.Timestamp] = []
    selected_pairs: list[tuple[pd.Timestamp, PairCandidate]] = []
    trade_count = 0
    turnover = 0.0

    start = config.training_window
    while start + config.test_window <= len(prices):
        train = prices.iloc[start - config.training_window : start]
        test = prices.iloc[start : start + config.test_window]
        test_returns = asset_returns.loc[test.index]
        candidates = screen_pairs(
            train,
            min_correlation=config.min_correlation,
            max_half_life=config.max_half_life,
            top_k=config.top_k_pairs,
        )
        if not candidates:
            strategy_returns.extend([0.0] * len(test))
            strategy_index.extend(test.index.to_list())
            start += config.test_window
            continue

        candidate = candidates[0]
        selected_pairs.append((test.index[0], candidate))
        log_train = np.log(train[[candidate.left, candidate.right]].clip(lower=1e-6))
        spread_train = compute_spread(log_train[candidate.left], log_train[candidate.right], candidate.hedge_ratio)
        spread_mean = float(spread_train.mean())
        spread_std = max(float(spread_train.std(ddof=1)), 1e-8)

        state = SignalState(position=0)
        log_test = np.log(test[[candidate.left, candidate.right]].clip(lower=1e-6))
        for timestamp in test.index:
            prev_position = state.position
            pnl = _pair_leg_return(test_returns.loc[timestamp], candidate, prev_position)
            spread = compute_spread(
                log_test.loc[:timestamp, candidate.left],
                log_test.loc[:timestamp, candidate.right],
                candidate.hedge_ratio,
            ).iloc[-1]
            z_score = (float(spread) - spread_mean) / spread_std
            next_state = next_position(
                z_score=z_score,
                state=state,
                entry_z=config.entry_z,
                exit_z=config.exit_z,
                stop_z=config.stop_z,
            )
            turnover += abs(next_state.position - prev_position)
            if next_state.position != prev_position:
                trade_count += 1
            costs = abs(next_state.position - prev_position) * config.transaction_cost_bps / 10_000.0
            strategy_returns.append(pnl - costs)
            strategy_index.append(timestamp)
            state = next_state
        start += config.test_window

    returns = pd.Series(strategy_returns, index=pd.Index(strategy_index, name="date"), name="strategy_return")
    metrics = {
        "annualized_return": annualized_return(returns),
        "annualized_volatility": annualized_volatility(returns),
        "sharpe_ratio": sharpe_ratio(returns),
        "max_drawdown": max_drawdown(returns),
        "trade_count": float(trade_count),
        "turnover": turnover,
    }
    return BacktestSummary(
        selected_pairs=selected_pairs,
        returns=returns,
        trade_count=trade_count,
        turnover=turnover,
        metrics=metrics,
    )
