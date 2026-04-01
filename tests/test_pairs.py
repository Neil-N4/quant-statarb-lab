import pandas as pd

from quant_statarb_lab.pairs import estimate_half_life, screen_pairs
from quant_statarb_lab.synthetic import generate_synthetic_prices


def test_screen_pairs_finds_candidates() -> None:
    prices = generate_synthetic_prices(seed=4, n_assets=6, n_steps=400)
    candidates = screen_pairs(prices, min_correlation=0.6, max_half_life=50.0, top_k=3)
    assert candidates
    top = candidates[0]
    assert top.correlation >= 0.6
    assert top.half_life < 50.0


def test_half_life_positive_for_mean_reverting_series() -> None:
    spread = pd.Series([0.0, 1.0, 0.3, 0.8, 0.2, 0.5, 0.1, 0.25])
    half_life = estimate_half_life(spread)
    assert half_life > 0.0

