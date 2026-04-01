from quant_statarb_lab.backtest import run_backtest
from quant_statarb_lab.config import BacktestConfig
from quant_statarb_lab.synthetic import generate_synthetic_prices


def test_backtest_runs_and_emits_metrics() -> None:
    config = BacktestConfig(n_assets=6, n_steps=504, training_window=126, test_window=63)
    prices = generate_synthetic_prices(seed=11, n_assets=config.n_assets, n_steps=config.n_steps)
    summary = run_backtest(prices, config)
    assert not summary.returns.empty
    assert "sharpe_ratio" in summary.metrics
    assert summary.trade_count >= 0

