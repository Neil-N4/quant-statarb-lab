# Quant StatArb Lab

`quant-statarb-lab` is a standalone statistical arbitrage research project built to be interview-defensible rather than flashy. It includes synthetic market generation, pair screening, spread-based signals, walk-forward backtesting, risk controls, and reporting.

## What This Project Demonstrates

- Pair selection from a broader universe instead of hard-coding a single trade.
- Hedge ratio estimation using regression on log prices.
- Mean-reversion diagnostics using AR(1) persistence and half-life estimation.
- Walk-forward evaluation to reduce in-sample overfitting.
- Transaction-cost-aware spread trading logic with stop rules.
- Reproducible outputs and tests.

## Repo Layout

```text
quant_statarb_lab/
  backtest.py      Walk-forward strategy engine
  cli.py           Command-line entrypoint
  config.py        Config schema and loading
  metrics.py       Strategy evaluation metrics
  pairs.py         Screening and mean-reversion diagnostics
  reporting.py     Markdown report generation
  signals.py       Spread z-score signal logic
  synthetic.py     Synthetic universe generator
tests/
configs/
```

## Quickstart

```bash
cd /Users/neilnair/Documents/Playground/quant-statarb-lab
python3 -m pip install -e ".[dev]"
quant-statarb --config configs/demo.json --output-dir outputs/demo
pytest -q
```

## Methodology

1. Generate a synthetic equity universe with common market, sector, and idiosyncratic shocks.
2. Inject a few intentionally cointegrated relationships so screening has something real to find.
3. Rank pair candidates using:
   - correlation of log prices
   - spread volatility sanity checks
   - AR(1) persistence
   - estimated half-life
4. Run a walk-forward backtest:
   - choose the best training-window pair
   - freeze its hedge ratio over the next test segment
   - enter when spread z-score exceeds the threshold
   - exit on mean reversion or stop condition
5. Compute performance statistics and export a short markdown report.

## Resume Framing

This is a stronger resume project than a toy trading bot because it shows research discipline and systems thinking. A concise bullet could be:

> Built a Python statistical arbitrage research framework for pair selection, spread-based signal generation, and walk-forward backtesting with transaction costs and risk controls; evaluated mean-reverting synthetic and real-data-ready universes using Sharpe, drawdown, and turnover metrics.

## Extending To Real Data

The project is intentionally structured so a real data adapter can replace the synthetic loader. The next obvious step is a `market_data.py` module for Polygon, Alpaca, or yfinance, while keeping the rest of the pipeline unchanged.

