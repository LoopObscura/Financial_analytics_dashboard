import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from typing import Dict, List, Optional

PALETTE = [
    "#2563EB", "#DC2626", "#16A34A", "#D97706", "#7C3AED",
    "#0891B2", "#BE185D", "#65A30D", "#EA580C", "#6366F1",
]

FILL_COLORS = [
    "rgba(37,99,235,0.08)",
    "rgba(220,38,38,0.08)",
    "rgba(22,163,74,0.08)",
    "rgba(217,119,6,0.08)",
    "rgba(124,58,237,0.08)",
    "rgba(8,145,178,0.08)",
    "rgba(190,24,93,0.08)",
    "rgba(101,163,13,0.08)",
    "rgba(234,88,12,0.08)",
    "rgba(99,102,241,0.08)",
]

LAYOUT_DEFAULTS = dict(
    template="plotly_white",
    font=dict(family="Inter, sans-serif", size=12),
    margin=dict(l=40, r=20, t=50, b=40),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    hovermode="x unified",
)


def _apply_defaults(fig: go.Figure, title: str = "") -> go.Figure:
    fig.update_layout(title=dict(text=title, font=dict(size=15, color="#111827")),
                      **LAYOUT_DEFAULTS)
    return fig


# ── Price Charts ─────────────────────────────────────────────────────────────

def price_chart(
    prices: pd.DataFrame,
    normalise: bool = True,
    ma_windows: Optional[Dict[int, pd.DataFrame]] = None,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    fig   = go.Figure()
    data  = prices / prices.iloc[0] * 100 if normalise else prices
    names = display_names or {}

    for i, col in enumerate(data.columns):
        fig.add_trace(go.Scatter(
            x=data.index, y=data[col],
            name=names.get(col, col),
            line=dict(color=PALETTE[i % len(PALETTE)], width=2),
            hovertemplate="%{y:.2f}<extra>" + names.get(col, col) + "</extra>",
        ))

    if ma_windows and not normalise and len(prices.columns) == 1:
        ticker = prices.columns[0]
        for w, ma_df in ma_windows.items():
            fig.add_trace(go.Scatter(
                x=ma_df.index, y=ma_df[ticker],
                name=f"{w}D MA", line=dict(dash="dash", width=1.2),
                opacity=0.7,
            ))

    ylabel = "Indexed Price (Base = 100)" if normalise else "Price"
    fig.update_yaxes(title_text=ylabel)
    return _apply_defaults(fig, "Price Performance" + (" (Normalised)" if normalise else ""))


def candlestick_chart(ticker: str, period: str = "6mo") -> go.Figure:
    import yfinance as yf
    df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
    if df.empty:
        return go.Figure()

    fig = go.Figure(go.Candlestick(
        x=df.index,
        open=df["Open"].squeeze(),
        high=df["High"].squeeze(),
        close=df["Close"].squeeze(),
        low=df["Low"].squeeze(),
        name=ticker,
        increasing_line_color="#16A34A",
        decreasing_line_color="#DC2626",
    ))
    fig.update_layout(xaxis_rangeslider_visible=False)
    return _apply_defaults(fig, f"{ticker} — Candlestick")


def bollinger_chart(
    prices: pd.DataFrame,
    upper: pd.DataFrame,
    mid: pd.DataFrame,
    lower: pd.DataFrame,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    fig   = go.Figure()
    names = display_names or {}
    col   = prices.columns[0]
    label = names.get(col, col)

    fig.add_trace(go.Scatter(
        x=upper.index, y=upper[col], name="Upper Band",
        line=dict(color="#94A3B8", dash="dot", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=lower.index, y=lower[col], name="Lower Band",
        fill="tonexty", fillcolor="rgba(148,163,184,0.15)",
        line=dict(color="#94A3B8", dash="dot", width=1),
    ))
    fig.add_trace(go.Scatter(
        x=mid.index, y=mid[col], name="20D MA",
        line=dict(color="#D97706", dash="dash", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=prices.index, y=prices[col], name=label,
        line=dict(color="#2563EB", width=2),
    ))
    return _apply_defaults(fig, f"{label} — Bollinger Bands (20D, ±2σ)")


# ── Returns ──────────────────────────────────────────────────────────────────

def returns_histogram(
    returns: pd.DataFrame,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    fig   = go.Figure()
    names = display_names or {}

    for i, col in enumerate(returns.columns):
        fig.add_trace(go.Histogram(
            x=returns[col] * 100,
            name=names.get(col, col),
            opacity=0.65,
            nbinsx=60,
            marker_color=PALETTE[i % len(PALETTE)],
        ))

    fig.update_layout(barmode="overlay")
    fig.update_xaxes(title_text="Daily Return (%)")
    fig.update_yaxes(title_text="Frequency")
    return _apply_defaults(fig, "Distribution of Daily Returns")


def cumulative_returns_chart(
    cum_returns: pd.DataFrame,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    fig   = go.Figure()
    names = display_names or {}

    for i, col in enumerate(cum_returns.columns):
        fig.add_trace(go.Scatter(
            x=cum_returns.index,
            y=cum_returns[col] * 100,
            name=names.get(col, col),
            line=dict(color=PALETTE[i % len(PALETTE)], width=2),
            hovertemplate="%{y:.1f}%<extra>" + names.get(col, col) + "</extra>",
        ))

    fig.add_hline(y=0, line_dash="dash", line_color="#9CA3AF", line_width=1)
    fig.update_yaxes(title_text="Cumulative Return (%)")
    return _apply_defaults(fig, "Cumulative Returns")


def rolling_volatility_chart(
    rolling_vol: pd.DataFrame,
    display_names: Optional[Dict[str, str]] = None,
    window: int = 21,
) -> go.Figure:
    fig   = go.Figure()
    names = display_names or {}

    for i, col in enumerate(rolling_vol.columns):
        fig.add_trace(go.Scatter(
            x=rolling_vol.index,
            y=rolling_vol[col] * 100,
            name=names.get(col, col),
            line=dict(color=PALETTE[i % len(PALETTE)], width=2),
            fill="tozeroy",
            fillcolor=FILL_COLORS[i % len(FILL_COLORS)],
        ))

    fig.update_yaxes(title_text="Annualised Volatility (%)")
    return _apply_defaults(fig, f"Rolling {window}D Volatility (Annualised)")


# ── Correlation ──────────────────────────────────────────────────────────────

def correlation_heatmap(
    corr_matrix: pd.DataFrame,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    names  = display_names or {}
    labels = [names.get(c, c) for c in corr_matrix.columns]

    fig = go.Figure(go.Heatmap(
        z=corr_matrix.values,
        x=labels,
        y=labels,
        colorscale="RdYlGn",
        zmid=0,
        zmin=-1, zmax=1,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorbar=dict(title="Correlation"),
    ))
    fig.update_layout(height=420)
    return _apply_defaults(fig, "Return Correlation Matrix")


# ── Portfolio ─────────────────────────────────────────────────────────────────

def efficient_frontier_chart(
    frontier_df: pd.DataFrame,
    mc_df: pd.DataFrame,
    max_sharpe_point: Dict,
    min_vol_point: Dict,
    current_point: Optional[Dict] = None,
) -> go.Figure:
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=mc_df["volatility"], y=mc_df["return"],
        mode="markers",
        marker=dict(
            color=mc_df["sharpe"], colorscale="Viridis",
            size=4, opacity=0.5,
            colorbar=dict(title="Sharpe", thickness=12),
        ),
        name="Simulated Portfolios",
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<extra></extra>",
    ))

    if not frontier_df.empty:
        fig.add_trace(go.Scatter(
            x=frontier_df["volatility"], y=frontier_df["return"],
            mode="lines", name="Efficient Frontier",
            line=dict(color="#111827", width=2.5),
        ))

    fig.add_trace(go.Scatter(
        x=[max_sharpe_point["annual_volatility"]],
        y=[max_sharpe_point["annual_return"]],
        mode="markers", name="Max Sharpe",
        marker=dict(color="#DC2626", size=14, symbol="star"),
        hovertemplate="Max Sharpe<br>Return: %{y:.1f}%<br>Vol: %{x:.1f}%<extra></extra>",
    ))

    fig.add_trace(go.Scatter(
        x=[min_vol_point["annual_volatility"]],
        y=[min_vol_point["annual_return"]],
        mode="markers", name="Min Variance",
        marker=dict(color="#2563EB", size=12, symbol="diamond"),
        hovertemplate="Min Variance<br>Return: %{y:.1f}%<br>Vol: %{x:.1f}%<extra></extra>",
    ))

    if current_point:
        fig.add_trace(go.Scatter(
            x=[current_point["annual_volatility"]],
            y=[current_point["annual_return"]],
            mode="markers", name="Your Portfolio",
            marker=dict(color="#16A34A", size=13, symbol="circle"),
            hovertemplate="Your Portfolio<br>Return: %{y:.1f}%<br>Vol: %{x:.1f}%<extra></extra>",
        ))

    fig.update_xaxes(title_text="Annualised Volatility (%)")
    fig.update_yaxes(title_text="Annualised Return (%)")
    return _apply_defaults(fig, "Efficient Frontier — Mean-Variance Optimisation")


def drawdown_chart(
    returns: pd.DataFrame,
    weights: np.ndarray,
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    port_returns = returns @ weights
    cum          = (1 + port_returns).cumprod()
    rolling_max  = cum.cummax()
    drawdown     = (cum - rolling_max) / rolling_max * 100

    fig = go.Figure(go.Scatter(
        x=drawdown.index, y=drawdown,
        fill="tozeroy",
        fillcolor="rgba(220,38,38,0.15)",
        line=dict(color="#DC2626", width=1.5),
        name="Drawdown",
        hovertemplate="%{y:.2f}%<extra></extra>",
    ))
    fig.update_yaxes(title_text="Drawdown (%)")
    return _apply_defaults(fig, "Portfolio Drawdown")


def weights_donut(
    weights: np.ndarray,
    tickers: List[str],
    display_names: Optional[Dict[str, str]] = None,
) -> go.Figure:
    names  = display_names or {}
    labels = [names.get(t, t) for t in tickers]
    w      = np.array(weights)
    mask   = w > 0.001

    fig = go.Figure(go.Pie(
        labels=[l for l, m in zip(labels, mask) if m],
        values=[v * 100 for v, m in zip(w, mask) if m],
        hole=0.45,
        marker=dict(colors=PALETTE[:mask.sum()]),
        textinfo="label+percent",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))
    fig.update_layout(showlegend=False, height=320)
    return _apply_defaults(fig, "Portfolio Weights")


def rolling_sharpe_chart(rolling_sharpe_series: pd.Series) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=rolling_sharpe_series.index,
        y=rolling_sharpe_series,
        line=dict(color="#7C3AED", width=2),
        fill="tozeroy",
        fillcolor="rgba(124,58,237,0.1)",
        name="Rolling Sharpe",
        hovertemplate="%{y:.2f}<extra></extra>",
    ))
    fig.add_hline(y=1, line_dash="dash", line_color="#9CA3AF",
                  annotation_text="Sharpe = 1")
    fig.update_yaxes(title_text="Sharpe Ratio")
    return _apply_defaults(fig, "Rolling 63D Sharpe Ratio")