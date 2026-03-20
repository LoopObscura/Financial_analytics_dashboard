import sys
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from data import (
    fetch_price_data, compute_returns, compute_log_returns,
    compute_cumulative_returns, compute_rolling_volatility,
    compute_moving_averages, compute_bollinger_bands, normalise_prices,
    PRESET_UNIVERSES, get_display_name,
)
from analytics import (
    portfolio_metrics, covariance_matrix, correlation_matrix,
    optimise_max_sharpe, optimise_min_variance, efficient_frontier,
    monte_carlo_portfolios, rolling_sharpe, RISK_FREE_RATE_ANNUAL,
)
from charts import (
    price_chart, candlestick_chart, bollinger_chart, returns_histogram,
    cumulative_returns_chart, rolling_volatility_chart, correlation_heatmap,
    efficient_frontier_chart, drawdown_chart, weights_donut, rolling_sharpe_chart,
)

st.set_page_config(
    page_title="Financial Market Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 700; }
    [data-testid="stMetricLabel"] { font-size: 0.78rem; color: #6B7280; }
    .block-container { padding-top: 1.5rem; }
    h1 { font-size: 1.6rem !important; }
    h2 { font-size: 1.2rem !important; border-bottom: 1px solid #E5E7EB; padding-bottom: 4px; }
</style>
""", unsafe_allow_html=True)


@st.cache_data(ttl=900, show_spinner=False)
def load_prices(tickers, start_str, end_str):
    return fetch_price_data(
        tickers,
        datetime.strptime(start_str, "%Y-%m-%d"),
        datetime.strptime(end_str,   "%Y-%m-%d"),
    )


@st.cache_data(ttl=900, show_spinner=False)
def load_mc(returns_json, n_sims):
    returns = pd.read_json(returns_json)
    return monte_carlo_portfolios(returns, n_simulations=n_sims)


with st.sidebar:
    st.title("Market Analytics")
    st.markdown("---")

    universe_name = st.selectbox("Stock Universe", list(PRESET_UNIVERSES.keys()), index=0)
    universe      = PRESET_UNIVERSES[universe_name]

    custom_input = st.text_input(
        "Add custom tickers (comma-separated)",
        placeholder="e.g. WIPRO.NS, ADANIENT.NS",
        help="Use .NS suffix for NSE-listed Indian stocks",
    )
    if custom_input:
        extras = [t.strip().upper() for t in custom_input.split(",") if t.strip()]
        universe = list(dict.fromkeys(universe + extras))

    selected_tickers = st.multiselect(
        "Select stocks", universe,
        default=universe[:5],
        format_func=get_display_name,
    )

    st.markdown("---")
    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start date", value=datetime.today() - timedelta(days=730))
    with col2:
        end_date = st.date_input("End date", value=datetime.today())

    st.markdown("---")
    st.caption(f"Risk-free rate: {RISK_FREE_RATE_ANNUAL*100:.1f}% p.a.")
    n_mc_sims = st.slider("Monte Carlo simulations", 500, 5000, 2000, step=500)


if len(selected_tickers) < 2:
    st.warning("Select at least 2 stocks to enable all features.")
    st.stop()

if start_date >= end_date:
    st.error("Start date must be before end date.")
    st.stop()

with st.spinner("Fetching market data from Yahoo Finance..."):
    prices = load_prices(
        selected_tickers,
        start_date.strftime("%Y-%m-%d"),
        end_date.strftime("%Y-%m-%d"),
    )

if prices.empty or len(prices) < 30:
    st.error("Insufficient data returned. Try a wider date range or different tickers.")
    st.stop()

valid_tickers = [t for t in selected_tickers if t in prices.columns and prices[t].notna().sum() > 20]
prices        = prices[valid_tickers].dropna(how="all")
display_names = {t: get_display_name(t) for t in valid_tickers}

returns     = compute_returns(prices)
log_returns = compute_log_returns(prices)
cum_returns = compute_cumulative_returns(returns)
rolling_vol = compute_rolling_volatility(returns, window=21)
corr_mat    = correlation_matrix(returns)

# Flatten any MultiIndex columns/index yfinance may produce
if isinstance(corr_mat.columns, pd.MultiIndex):
    corr_mat.columns = corr_mat.columns.get_level_values(-1)
if isinstance(corr_mat.index, pd.MultiIndex):
    corr_mat.index = corr_mat.index.get_level_values(-1)

st.title("Financial Market Analytics Dashboard")
st.caption(
    f"Live data via Yahoo Finance  ·  {len(prices)} trading days  ·  "
    f"{start_date.strftime('%d %b %Y')} – {end_date.strftime('%d %b %Y')}"
)

st.markdown("## Market Summary")
kpi_cols = st.columns(len(valid_tickers))

for i, ticker in enumerate(valid_tickers):
    col_data     = prices[ticker].dropna()
    total_return = (col_data.iloc[-1] / col_data.iloc[0] - 1) * 100
    daily_ret    = returns[ticker].dropna()
    ann_vol      = daily_ret.std() * np.sqrt(252) * 100
    last_price   = col_data.iloc[-1]
    day_chg      = daily_ret.iloc[-1] * 100 if len(daily_ret) > 0 else 0

    with kpi_cols[i]:
        st.metric(
            label=display_names[ticker],
            value=f"{last_price:,.2f}",
            delta=f"{day_chg:+.2f}% today",
        )
        st.caption(f"Total: **{total_return:+.1f}%** | Vol: **{ann_vol:.1f}%**")

st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Price Analysis",
    "Returns & Volatility",
    "Correlation",
    "Portfolio Optimisation",
    "Risk Metrics",
])


# ── TAB 1 ─────────────────────────────────────────────────────────────────────

with tab1:
    c1, c2 = st.columns([3, 1])
    with c2:
        normalise      = st.checkbox("Normalise to 100", value=True)
        show_ma        = st.checkbox("Show moving averages", value=False)
        ma_windows_sel = st.multiselect("MA windows", [20, 50, 100, 200], default=[20, 50]) if show_ma else []

    ma_dict = None
    if show_ma and ma_windows_sel:
        all_ma  = compute_moving_averages(prices, ma_windows_sel)
        ma_dict = all_ma if not normalise else None

    st.plotly_chart(price_chart(prices, normalise=normalise, ma_windows=ma_dict, display_names=display_names))
    st.markdown("## Cumulative Returns")
    st.plotly_chart(cumulative_returns_chart(cum_returns, display_names=display_names))

    st.markdown("## Candlestick — Single Stock")
    candle_ticker = st.selectbox("Select stock", valid_tickers, format_func=get_display_name, key="candle")
    candle_period = st.select_slider("Period", ["1mo", "3mo", "6mo", "1y", "2y"], value="6mo")
    st.plotly_chart(candlestick_chart(candle_ticker, candle_period))

    st.markdown("## Bollinger Bands")
    bb_ticker  = st.selectbox("Select stock", valid_tickers, format_func=get_display_name, key="bb")
    bb_window  = st.slider("Window", 10, 50, 20)
    upper, mid, lower = compute_bollinger_bands(prices[[bb_ticker]], window=bb_window)
    st.plotly_chart(bollinger_chart(prices[[bb_ticker]], upper, mid, lower, display_names))


# ── TAB 2 ─────────────────────────────────────────────────────────────────────

with tab2:
    st.markdown("## Daily Returns Distribution")
    st.plotly_chart(returns_histogram(returns, display_names=display_names))

    st.markdown("## Rolling 21-Day Volatility (Annualised)")
    st.plotly_chart(rolling_volatility_chart(rolling_vol, display_names=display_names, window=21))

    st.markdown("## Return Statistics")
    stats_rows = []
    for ticker in valid_tickers:
        r = returns[ticker].dropna()
        stats_rows.append({
            "Stock":             display_names[ticker],
            "Ann. Return (%)":   round(r.mean() * 252 * 100, 2),
            "Ann. Vol (%)":      round(r.std()  * np.sqrt(252) * 100, 2),
            "Skewness":          round(float(r.skew()), 3),
            "Kurtosis":          round(float(r.kurt()), 3),
            "Best Day (%)":      round(r.max() * 100, 2),
            "Worst Day (%)":     round(r.min() * 100, 2),
            "Positive Days (%)": round((r > 0).mean() * 100, 1),
        })
    st.dataframe(pd.DataFrame(stats_rows).set_index("Stock"))


# ── TAB 3 ─────────────────────────────────────────────────────────────────────

with tab3:
    st.markdown("## Return Correlation Matrix")
    st.plotly_chart(correlation_heatmap(corr_mat, display_names=display_names))

    st.markdown("## Covariance Matrix (Annualised)")
    cov_mat     = covariance_matrix(returns)
    cov_labels  = [display_names[t] for t in cov_mat.columns]
    cov_display = cov_mat.copy()
    cov_display.columns = cov_labels
    cov_display.index   = cov_labels
    st.dataframe(cov_display.round(6))

    st.markdown("## Correlation Insight")
    corr_plain         = corr_mat.copy()
    corr_plain.index   = list(corr_mat.index)
    corr_plain.columns = list(corr_mat.columns)

    mask = np.triu(np.ones(corr_plain.shape, dtype=bool), k=1)
    rows, cols, vals = [], [], []
    for r_idx, row in enumerate(corr_plain.index):
        for c_idx, col in enumerate(corr_plain.columns):
            if mask[r_idx, c_idx]:
                rows.append(display_names.get(row, row))
                cols.append(display_names.get(col, col))
                vals.append(round(corr_plain.iloc[r_idx, c_idx], 4))

    pairs = pd.DataFrame({"Stock A": rows, "Stock B": cols, "Correlation": vals})
    pairs = pairs.sort_values("Correlation", ascending=False).reset_index(drop=True)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Most correlated pairs")
        st.dataframe(pairs.head(5), hide_index=True)
    with c2:
        st.caption("Least correlated pairs (diversification)")
        st.dataframe(pairs.tail(5), hide_index=True)


# ── TAB 4 ─────────────────────────────────────────────────────────────────────

with tab4:
    st.markdown("## Portfolio Weight Configuration")

    weight_mode = st.radio(
        "Weight method",
        ["Custom (manual)", "Equal Weight", "Max Sharpe", "Min Variance"],
        horizontal=True,
    )

    n_assets = len(valid_tickers)

    if weight_mode == "Equal Weight":
        weights = np.ones(n_assets) / n_assets
    elif weight_mode == "Max Sharpe":
        with st.spinner("Optimising for maximum Sharpe ratio..."):
            weights = optimise_max_sharpe(returns)
    elif weight_mode == "Min Variance":
        with st.spinner("Optimising for minimum variance..."):
            weights = optimise_min_variance(returns)
    else:
        st.caption("Adjust weights below (they will be normalised to 100%)")
        raw_weights = []
        slider_cols = st.columns(min(n_assets, 5))
        for i, ticker in enumerate(valid_tickers):
            with slider_cols[i % 5]:
                w = st.slider(
                    display_names[ticker],
                    min_value=0, max_value=100, value=int(100 / n_assets),
                    key=f"w_{ticker}",
                )
                raw_weights.append(w)
        total   = sum(raw_weights)
        weights = np.array(raw_weights) / total if total > 0 else np.ones(n_assets) / n_assets

    weights = weights / weights.sum()
    metrics = portfolio_metrics(returns, weights)

    st.markdown("---")
    st.markdown("## Portfolio Metrics")
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Annual Return",     f"{metrics['annual_return']:.2f}%")
    m2.metric("Annual Volatility", f"{metrics['annual_volatility']:.2f}%")
    m3.metric("Sharpe Ratio",      f"{metrics['sharpe_ratio']:.3f}")
    m4.metric("Sortino Ratio",     f"{metrics['sortino_ratio']:.3f}")
    m5.metric("Max Drawdown",      f"{metrics['max_drawdown']:.2f}%")
    m6.metric("Calmar Ratio",      f"{metrics['calmar_ratio']:.3f}")

    c1, c2 = st.columns([1, 2])
    with c1:
        st.plotly_chart(weights_donut(weights, valid_tickers, display_names))
        weight_table = pd.DataFrame({
            "Stock":  [display_names[t] for t in valid_tickers],
            "Weight": [f"{w*100:.1f}%" for w in weights],
        })
        st.dataframe(weight_table, hide_index=True)
    with c2:
        st.plotly_chart(drawdown_chart(returns, weights))

    st.markdown("## Efficient Frontier")
    with st.spinner("Running Monte Carlo simulation and computing efficient frontier..."):
        mc_df       = load_mc(returns.to_json(), n_mc_sims)
        frontier_df = efficient_frontier(returns, n_points=50)
        ms_w        = optimise_max_sharpe(returns)
        mv_w        = optimise_min_variance(returns)
        ms_metrics  = portfolio_metrics(returns, ms_w)
        mv_metrics  = portfolio_metrics(returns, mv_w)

    st.plotly_chart(efficient_frontier_chart(frontier_df, mc_df, ms_metrics, mv_metrics, metrics))

    st.markdown("## Optimised Portfolio Comparison")
    comp = pd.DataFrame([
        {"Strategy": "Your Portfolio", **metrics},
        {"Strategy": "Max Sharpe",     **ms_metrics},
        {"Strategy": "Min Variance",   **mv_metrics},
        {"Strategy": "Equal Weight",   **portfolio_metrics(returns, np.ones(n_assets) / n_assets)},
    ]).set_index("Strategy")
    st.dataframe(comp)


# ── TAB 5 ─────────────────────────────────────────────────────────────────────

with tab5:
    st.markdown("## Rolling Sharpe Ratio (63-Day)")
    rs = rolling_sharpe(returns, weights, window=63)
    st.plotly_chart(rolling_sharpe_chart(rs))

    st.markdown("## Value at Risk & CVaR")
    var_cols = st.columns(n_assets)
    for i, ticker in enumerate(valid_tickers):
        r    = returns[ticker].dropna()
        var  = np.percentile(r, 5) * 100
        cvar = r[r <= np.percentile(r, 5)].mean() * 100
        with var_cols[i]:
            st.metric(f"{display_names[ticker]} VaR 95%", f"{var:.2f}%")
            st.caption(f"CVaR (Expected Shortfall): {cvar:.2f}%")

    st.markdown("---")
    port_ret = returns @ weights

    st.markdown("## Portfolio VaR")
    pv1, pv2, pv3, pv4 = st.columns(4)
    pv1.metric("VaR 95% (Daily)",  f"{np.percentile(port_ret, 5)*100:.2f}%")
    pv2.metric("VaR 99% (Daily)",  f"{np.percentile(port_ret, 1)*100:.2f}%")
    pv3.metric("CVaR 95% (Daily)", f"{port_ret[port_ret <= np.percentile(port_ret, 5)].mean()*100:.2f}%")
    pv4.metric("CVaR 99% (Daily)", f"{port_ret[port_ret <= np.percentile(port_ret, 1)].mean()*100:.2f}%")

    investment = st.number_input("Portfolio value (USD)", min_value=1000, value=100000, step=1000)
    st.caption(
        f"At ${investment:,.0f} invested → "
        f"95% VaR = **${abs(np.percentile(port_ret, 5))*investment:,.0f}** per day  |  "
        f"99% VaR = **${abs(np.percentile(port_ret, 1))*investment:,.0f}** per day"
    )

    st.markdown("## Individual Stock Risk Table")
    risk_rows = []
    for ticker in valid_tickers:
        r   = returns[ticker].dropna()
        var = np.percentile(r, 5)
        risk_rows.append({
            "Stock":             display_names[ticker],
            "Ann. Vol (%)":      round(r.std() * np.sqrt(252) * 100, 2),
            "VaR 95% (%)":       round(var * 100, 2),
            "CVaR 95% (%)":      round(r[r <= var].mean() * 100, 2),
            "VaR 99% (%)":       round(np.percentile(r, 1) * 100, 2),
            "Max Daily Loss (%)":round(r.min() * 100, 2),
            "Max Daily Gain (%)":round(r.max() * 100, 2),
        })
    st.dataframe(pd.DataFrame(risk_rows).set_index("Stock"))

st.markdown("---")
st.caption("Data sourced from Yahoo Finance via yfinance. For informational purposes only — not investment advice.")