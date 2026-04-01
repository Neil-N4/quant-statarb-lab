from __future__ import annotations

import numpy as np
import pandas as pd


def compute_equity_curve(returns: pd.Series) -> pd.Series:
    return (1.0 + returns).cumprod()


def annualized_return(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.empty:
        return 0.0
    equity = compute_equity_curve(returns)
    total = float(equity.iloc[-1])
    years = max(len(returns) / periods_per_year, 1 / periods_per_year)
    return total ** (1.0 / years) - 1.0


def annualized_volatility(returns: pd.Series, periods_per_year: int = 252) -> float:
    return float(returns.std(ddof=1) * np.sqrt(periods_per_year)) if len(returns) > 1 else 0.0


def sharpe_ratio(returns: pd.Series, periods_per_year: int = 252) -> float:
    vol = annualized_volatility(returns, periods_per_year=periods_per_year)
    if vol <= 1e-12:
        return 0.0
    return annualized_return(returns, periods_per_year=periods_per_year) / vol


def max_drawdown(returns: pd.Series) -> float:
    equity = compute_equity_curve(returns)
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    return float(drawdown.min()) if not drawdown.empty else 0.0

