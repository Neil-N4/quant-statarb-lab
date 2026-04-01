from __future__ import annotations

import argparse

from .backtest import run_backtest
from .config import load_config
from .reporting import build_report, write_outputs
from .synthetic import generate_synthetic_prices


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Quant StatArb Lab demo backtest.")
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    parser.add_argument("--output-dir", default="outputs/demo", help="Directory for artifacts.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    prices = generate_synthetic_prices(
        seed=config.seed,
        n_assets=config.n_assets,
        n_steps=config.n_steps,
    )
    summary = run_backtest(prices=prices, config=config)
    write_outputs(args.output_dir, summary)
    print(build_report(summary))


if __name__ == "__main__":
    main()

