# Financial Market Analytics Dashboard

An interactive financial analytics platform built on real-time market data from Yahoo Finance. The system provides institutional-grade portfolio analytics — price analysis, return decomposition, rolling risk metrics, mean-variance optimisation, and Monte Carlo simulation — through a multi-tab Streamlit dashboard.

All data is fetched live. No static datasets. No synthetic approximations.

---

## Overview

The dashboard allows users to select any combination of stocks from curated universes (Indian large-cap, US tech, US finance, global ETFs) or enter custom tickers, configure a date range, and immediately receive a full analytical suite covering individual security analysis and multi-asset portfolio construction.

Portfolio optimisation implements the Markowitz mean-variance framework with analytical solutions for the maximum Sharpe ratio and minimum variance portfolios, alongside a Monte Carlo simulation that plots the full opportunity set across the risk-return plane.

---

## Architecture

```
market-analytics/
├── src/
│   ├── data.py          # Yahoo Finance ingestion, return computation, technical indicators
│   ├── analytics.py     # Portfolio metrics, MVO optimisation, Monte Carlo, rolling risk
│   └── charts.py        # Plotly chart builders for all visualisation types
├── dashboard/
│   └── app.py           # Streamlit multi-tab application
├── tests/
│   └── test_analytics.py # 23-test pytest suite
├── requirements.txt
└── README.md
```

### Component Breakdown

**`src/data.py`**
Wraps `yfinance` with a clean interface for multi-ticker OHLCV download. Computes simple returns, log returns, cumulative returns, rolling volatility, moving averages (any window), and Bollinger Bands. Provides ticker display name mappings and preset stock universes.

**`src/analytics.py`**
Implements all quantitative finance calculations independently of the UI layer. Portfolio metrics include annualised return, annualised volatility, Sharpe ratio, Sortino ratio, Calmar ratio, maximum drawdown, VaR (95%, 99%), and CVaR. Optimisation uses `scipy.optimize.minimize` with SLSQP for analytical MVO. Monte Carlo generates 500–5,000 random portfolios using Dirichlet weight sampling.

**`src/charts.py`**
Stateless chart factory functions returning Plotly `Figure` objects. Covers: normalised price chart, candlestick, Bollinger Bands, returns histogram, cumulative returns, rolling volatility, correlation heatmap, efficient frontier with Monte Carlo scatter, drawdown chart, portfolio weights donut, and rolling Sharpe ratio.

**`dashboard/app.py`**
Five-tab Streamlit application with full sidebar configuration. All heavy computations are cached with `st.cache_data` (15-minute TTL). Tabs: Price Analysis, Returns & Volatility, Correlation, Portfolio Optimisation, Risk Metrics.

---

## Features

### Price Analysis
- Normalised price performance (base 100) across all selected stocks
- Candlestick chart for individual securities with configurable period
- Bollinger Bands (configurable window and standard deviation multiplier)
- Moving averages overlay (20D, 50D, 100D, 200D)
- Cumulative return chart

### Returns & Volatility
- Daily return distribution histogram
- Rolling 21-day annualised volatility
- Full return statistics table: annualised return, volatility, skewness, kurtosis, best/worst day, positive day ratio

### Correlation
- Colour-coded correlation heatmap
- Annualised covariance matrix
- Most and least correlated pairs (diversification insight)

### Portfolio Optimisation
- Four weight modes: Custom (slider-based), Equal Weight, Max Sharpe, Min Variance
- Full portfolio metrics panel: return, volatility, Sharpe, Sortino, max drawdown, Calmar
- Portfolio weights donut chart
- Drawdown chart
- Efficient frontier with Monte Carlo scatter (colour-coded by Sharpe ratio)
- Strategy comparison table (Your Portfolio vs Max Sharpe vs Min Variance vs Equal Weight)

### Risk Metrics
- Rolling 63-day Sharpe ratio
- VaR and CVaR at 95% and 99% confidence for individual stocks and portfolio
- Dollar VaR calculator (enter portfolio value, get dollar risk)
- Full risk metrics table per stock

---

## Stock Universes

| Universe | Examples |
|----------|---------|
| Indian Large Cap | RELIANCE.NS, TCS.NS, HDFCBANK.NS, INFY.NS, ICICIBANK.NS |
| US Tech | AAPL, MSFT, GOOGL, AMZN, NVDA, META, TSLA |
| US Finance | JPM, BAC, GS, MS, BLK |
| Global ETFs | SPY, QQQ, GLD, TLT, EEM |

Custom tickers from any Yahoo Finance-supported exchange can be added directly in the sidebar. Use `.NS` suffix for NSE-listed Indian stocks (e.g. `WIPRO.NS`).

---

## Quantitative Methods

| Metric | Method |
|--------|--------|
| Annualised Return | Mean daily return × 252 |
| Annualised Volatility | Daily std × √252 |
| Sharpe Ratio | (Ann. Return − Rf) / Ann. Vol |
| Sortino Ratio | (Ann. Return − Rf) / Downside deviation |
| Max Drawdown | Peak-to-trough decline in cumulative NAV |
| Calmar Ratio | Ann. Return / |Max Drawdown| |
| VaR 95% | 5th percentile of daily return distribution |
| CVaR 95% | Mean of returns below VaR threshold |
| Portfolio Optimisation | Markowitz MVO via SLSQP (scipy) |
| Efficient Frontier | Target-return constrained minimum variance |
| Monte Carlo | Dirichlet-sampled random weight portfolios |

---

## Requirements

- Python 3.9+
- Internet connection (live data fetch)

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/market-analytics.git
cd market-analytics

python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Run

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`.

1. Select a stock universe and pick 2–10 stocks
2. Set a date range (2+ years recommended for optimisation)
3. Navigate tabs to explore analysis
4. In Portfolio Optimisation, switch between Custom / Equal / Max Sharpe / Min Variance modes

## Tests

```bash
pytest tests/ -v
```

23 tests covering return computation, volatility, correlation, covariance, portfolio metrics, optimisation correctness, Monte Carlo simulation, and efficient frontier generation.

---

## License

MIT License. See [LICENSE](LICENSE) for full terms.
