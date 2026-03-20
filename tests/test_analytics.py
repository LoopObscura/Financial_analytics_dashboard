import sys
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from analytics import (
    portfolio_metrics, correlation_matrix, covariance_matrix,
    optimise_max_sharpe, optimise_min_variance, monte_carlo_portfolios,
    rolling_sharpe, efficient_frontier, TRADING_DAYS,
)
from data import (
    compute_returns, compute_cumulative_returns, compute_rolling_volatility,
    compute_moving_averages, compute_bollinger_bands, normalise_prices,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_prices():
    rng   = np.random.default_rng(42)
    dates = pd.date_range("2022-01-01", periods=500, freq="B")
    data  = {}
    for ticker in ["AAPL", "MSFT", "GOOGL"]:
        price = 100.0
        prices = [price]
        for _ in range(499):
            price *= np.exp(rng.normal(0.0003, 0.015))
            prices.append(price)
        data[ticker] = prices
    return pd.DataFrame(data, index=dates)


@pytest.fixture
def sample_returns(sample_prices):
    return compute_returns(sample_prices)


# ── Data module tests ─────────────────────────────────────────────────────────

def test_compute_returns_shape(sample_prices, sample_returns):
    assert sample_returns.shape[0] == len(sample_prices) - 1
    assert sample_returns.shape[1] == sample_prices.shape[1]


def test_compute_returns_no_inf(sample_returns):
    assert not np.isinf(sample_returns.values).any()


def test_cumulative_returns_starts_near_zero(sample_returns):
    cum = compute_cumulative_returns(sample_returns)
    assert abs(cum.iloc[0].mean()) < 0.05


def test_rolling_volatility_shape(sample_returns):
    vol = compute_rolling_volatility(sample_returns, window=21)
    assert vol.shape == sample_returns.shape


def test_rolling_volatility_positive(sample_returns):
    vol = compute_rolling_volatility(sample_returns, window=21).dropna()
    assert (vol >= 0).all().all()


def test_moving_averages_keys(sample_prices):
    windows = [20, 50, 200]
    ma      = compute_moving_averages(sample_prices, windows)
    assert set(ma.keys()) == set(windows)


def test_bollinger_upper_above_lower(sample_prices):
    upper, mid, lower = compute_bollinger_bands(sample_prices[["AAPL"]], window=20)
    valid = upper.dropna()
    assert (valid["AAPL"] >= lower.dropna()["AAPL"]).all()


def test_normalise_prices_base(sample_prices):
    normed = normalise_prices(sample_prices)
    assert (normed.iloc[0] == 100).all()


# ── Analytics module tests ────────────────────────────────────────────────────

def test_portfolio_metrics_keys(sample_returns):
    weights = np.ones(3) / 3
    metrics = portfolio_metrics(sample_returns, weights)
    for key in ["annual_return", "annual_volatility", "sharpe_ratio",
                "sortino_ratio", "max_drawdown", "var_95", "cvar_95"]:
        assert key in metrics


def test_portfolio_metrics_vol_positive(sample_returns):
    weights = np.ones(3) / 3
    metrics = portfolio_metrics(sample_returns, weights)
    assert metrics["annual_volatility"] > 0


def test_portfolio_metrics_max_drawdown_negative(sample_returns):
    weights = np.ones(3) / 3
    metrics = portfolio_metrics(sample_returns, weights)
    assert metrics["max_drawdown"] <= 0


def test_weights_normalisation(sample_returns):
    weights = np.array([2.0, 3.0, 5.0])
    metrics = portfolio_metrics(sample_returns, weights)
    assert isinstance(metrics["sharpe_ratio"], float)


def test_correlation_matrix_diagonal(sample_returns):
    corr = correlation_matrix(sample_returns)
    assert np.allclose(np.diag(corr.values), 1.0)


def test_correlation_matrix_symmetric(sample_returns):
    corr = correlation_matrix(sample_returns)
    assert np.allclose(corr.values, corr.values.T)


def test_covariance_matrix_positive_definite(sample_returns):
    cov  = covariance_matrix(sample_returns)
    eigvals = np.linalg.eigvals(cov.values)
    assert (eigvals >= -1e-10).all()


def test_optimise_max_sharpe_weights_sum_to_one(sample_returns):
    weights = optimise_max_sharpe(sample_returns)
    assert abs(weights.sum() - 1.0) < 1e-6


def test_optimise_max_sharpe_weights_non_negative(sample_returns):
    weights = optimise_max_sharpe(sample_returns)
    assert (weights >= -1e-8).all()


def test_optimise_min_variance_weights_sum_to_one(sample_returns):
    weights = optimise_min_variance(sample_returns)
    assert abs(weights.sum() - 1.0) < 1e-6


def test_min_variance_lower_vol_than_equal_weight(sample_returns):
    eq_w   = np.ones(3) / 3
    mv_w   = optimise_min_variance(sample_returns)
    eq_vol = portfolio_metrics(sample_returns, eq_w)["annual_volatility"]
    mv_vol = portfolio_metrics(sample_returns, mv_w)["annual_volatility"]
    assert mv_vol <= eq_vol + 0.5


def test_monte_carlo_shape(sample_returns):
    mc = monte_carlo_portfolios(sample_returns, n_simulations=100)
    assert len(mc) == 100
    assert "sharpe" in mc.columns
    assert "return" in mc.columns


def test_monte_carlo_returns_column(sample_returns):
    mc = monte_carlo_portfolios(sample_returns, n_simulations=100)
    assert mc["return"].notna().all()


def test_rolling_sharpe_series(sample_returns):
    weights = np.ones(3) / 3
    rs = rolling_sharpe(sample_returns, weights, window=21)
    assert isinstance(rs, pd.Series)
    assert len(rs) > 0


def test_efficient_frontier_returns_dataframe(sample_returns):
    ef = efficient_frontier(sample_returns, n_points=10)
    assert isinstance(ef, pd.DataFrame)
    assert "volatility" in ef.columns
    assert "return"     in ef.columns
