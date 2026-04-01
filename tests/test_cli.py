from pathlib import Path

from quant_statarb_lab.cli import main


def test_cli_writes_outputs(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "config.json"
    config_path.write_text(
        '{"seed": 1, "n_assets": 6, "n_steps": 400, "training_window": 126, "test_window": 63, '
        '"entry_z": 1.4, "exit_z": 0.25, "stop_z": 2.8, "transaction_cost_bps": 5.0, '
        '"top_k_pairs": 4, "min_correlation": 0.55, "max_half_life": 40.0}'
    )
    out_dir = tmp_path / "artifacts"
    monkeypatch.setattr("sys.argv", ["quant-statarb", "--config", str(config_path), "--output-dir", str(out_dir)])
    main()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "strategy_returns.csv").exists()
