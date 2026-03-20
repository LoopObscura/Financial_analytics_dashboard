import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional

TRADING_DAYS = 252
RISK_FREE_RATE_ANNUAL = 0.065  # approximate 10-year Indian G-Sec / US T-bill blend


def portfolio_metrics(
    returns: pd.DataFrame,
    weights: np.ndarray,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
) -> Dict[str, float]:
    weights = np.array(weights)
    weights = weights / weights.sum()

    port_return_daily = returns @ weights
    ann_return = port_return_daily.mean() * TRADING_DAYS
    ann_vol    = port_return_daily.std()  * np.sqrt(TRADING_DAYS)
    sharpe     = (ann_return - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    cum_return = (1 + port_return_daily).cumprod()
    rolling_max = cum_return.cummax()
    drawdown    = (cum_return - rolling_max) / rolling_max
    max_dd      = drawdown.min()

    downside_returns = port_return_daily[port_return_daily < 0]
    sortino_vol      = downside_returns.std() * np.sqrt(TRADING_DAYS)
    sortino          = (ann_return - risk_free_rate) / sortino_vol if sortino_vol > 0 else 0.0

    var_95  = np.percentile(port_return_daily, 5)
    cvar_95 = port_return_daily[port_return_daily <= var_95].mean()

    return {
        "annual_return":    round(ann_return   * 100, 2),
        "annual_volatility":round(ann_vol      * 100, 2),
        "sharpe_ratio":     round(sharpe,              3),
        "sortino_ratio":    round(sortino,             3),
        "max_drawdown":     round(max_dd        * 100, 2),
        "var_95":           round(var_95        * 100, 2),
        "cvar_95":          round(cvar_95       * 100, 2),
        "calmar_ratio":     round(ann_return / abs(max_dd), 3) if max_dd != 0 else 0.0,
    }


def covariance_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.cov() * TRADING_DAYS


def correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    return returns.corr()


# ── Mean-Variance Optimisation ───────────────────────────────────────────────

def _neg_sharpe(weights, returns, risk_free_rate):
    m = portfolio_metrics(returns, weights, risk_free_rate)
    return -m["sharpe_ratio"]


def _portfolio_vol(weights, cov_matrix):
    return np.sqrt(weights @ cov_matrix @ weights * TRADING_DAYS)


def _portfolio_return(weights, mean_returns):
    return (mean_returns * weights).sum() * TRADING_DAYS


def optimise_max_sharpe(
    returns: pd.DataFrame,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    n = len(returns.columns)
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bounds      = [weight_bounds] * n
    x0          = np.ones(n) / n

    result = minimize(
        _neg_sharpe, x0,
        args=(returns, risk_free_rate),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    return result.x if result.success else x0


def optimise_min_variance(
    returns: pd.DataFrame,
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    n      = len(returns.columns)
    cov    = returns.cov().values * TRADING_DAYS
    bounds = [weight_bounds] * n
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    x0     = np.ones(n) / n

    result = minimize(
        _portfolio_vol, x0,
        args=(cov,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-9},
    )
    return result.x if result.success else x0


def efficient_frontier(
    returns: pd.DataFrame,
    n_points: int = 60,
    weight_bounds: Tuple[float, float] = (0.0, 1.0),
) -> pd.DataFrame:
    n          = len(returns.columns)
    cov        = returns.cov().values * TRADING_DAYS
    mean_ret   = returns.mean().values * TRADING_DAYS
    target_rets = np.linspace(mean_ret.min(), mean_ret.max(), n_points)

    frontier_vols    = []
    frontier_returns = []

    for target in target_rets:
        constraints = [
            {"type": "eq", "fun": lambda w: w.sum() - 1},
            {"type": "eq", "fun": lambda w, t=target: _portfolio_return(w, returns.mean()) - t},
        ]
        result = minimize(
            _portfolio_vol, np.ones(n) / n,
            args=(cov,),
            method="SLSQP",
            bounds=[weight_bounds] * n,
            constraints=constraints,
            options={"maxiter": 500},
        )
        if result.success:
            frontier_vols.append(np.sqrt(result.fun) * 100)
            frontier_returns.append(target * 100)

    return pd.DataFrame({
        "volatility": frontier_vols,
        "return":     frontier_returns,
    })


def monte_carlo_portfolios(
    returns: pd.DataFrame,
    n_simulations: int = 3000,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n   = len(returns.columns)

    results = []
    for _ in range(n_simulations):
        w = rng.dirichlet(np.ones(n))
        m = portfolio_metrics(returns, w, risk_free_rate)
        results.append({
            "return":     m["annual_return"],
            "volatility": m["annual_volatility"],
            "sharpe":     m["sharpe_ratio"],
            **{f"w_{c}": round(w[i], 4) for i, c in enumerate(returns.columns)},
        })

    return pd.DataFrame(results)


def rolling_sharpe(
    returns: pd.DataFrame,
    weights: np.ndarray,
    window: int = 63,
    risk_free_rate: float = RISK_FREE_RATE_ANNUAL,
) -> pd.Series:
    port_returns = returns @ weights
    rf_daily     = risk_free_rate / TRADING_DAYS

    rolling_mean = port_returns.rolling(window).mean()
    rolling_std  = port_returns.rolling(window).std()
    return ((rolling_mean - rf_daily) / rolling_std * np.sqrt(TRADING_DAYS)).dropna()


def benchmark_comparison(
    port_returns: pd.Series,
    benchmark_ticker: str = "SPY",
    start: str = None,
    end: str = None,
) -> Dict:
    import yfinance as yf
    bm_raw  = yf.download(benchmark_ticker, start=start, end=end,
                          progress=False, auto_adjust=True)["Close"]
    bm_ret  = bm_raw.pct_change().dropna()
    aligned = port_returns.align(bm_ret, join="inner")
    p, b    = aligned[0], aligned[1]

    beta  = np.cov(p, b)[0, 1] / np.var(b)
    alpha = (p.mean() - beta * b.mean()) * TRADING_DAYS

    return {
        "beta":              round(beta,  3),
        "alpha_annualised":  round(alpha * 100, 2),
        "correlation":       round(p.corr(b), 3),
    }
