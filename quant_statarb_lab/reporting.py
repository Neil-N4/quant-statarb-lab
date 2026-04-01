from __future__ import annotations

from pathlib import Path

import pandas as pd

from .backtest import BacktestSummary


def build_report(summary: BacktestSummary) -> str:
    lines = [
        "# Quant StatArb Lab Report",
        "",
        "## Performance",
        "",
    ]
    for name, value in summary.metrics.items():
        if name in {"trade_count", "turnover"}:
            lines.append(f"- {name}: {value:.0f}" if name == "trade_count" else f"- {name}: {value:.2f}")
        else:
            lines.append(f"- {name}: {value:.4f}")
    lines.extend(["", "## Selected Pairs", ""])
    if not summary.selected_pairs:
        lines.append("- No eligible pairs were found.")
    else:
        for timestamp, candidate in summary.selected_pairs:
            lines.append(
                f"- {timestamp.date()}: {candidate.left} / {candidate.right} | "
                f"corr={candidate.correlation:.3f}, hedge={candidate.hedge_ratio:.3f}, "
                f"half_life={candidate.half_life:.2f}"
            )
    return "\n".join(lines) + "\n"


def write_outputs(output_dir: str | Path, summary: BacktestSummary) -> None:
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    summary.returns.to_frame().to_csv(path / "strategy_returns.csv")
    pd.DataFrame(
        [
            {
                "rebalance_date": timestamp,
                "left": candidate.left,
                "right": candidate.right,
                "correlation": candidate.correlation,
                "hedge_ratio": candidate.hedge_ratio,
                "half_life": candidate.half_life,
                "score": candidate.score,
            }
            for timestamp, candidate in summary.selected_pairs
        ]
    ).to_csv(path / "selected_pairs.csv", index=False)
    (path / "report.md").write_text(build_report(summary))

