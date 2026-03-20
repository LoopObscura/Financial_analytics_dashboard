import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings("ignore")

TRADING_DAYS_PER_YEAR = 252

PRESET_UNIVERSES = {
    "Indian Large Cap": [
        "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
        "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BAJFINANCE.NS", "KOTAKBANK.NS",
    ],
    "US Tech": [
        "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META", "TSLA", "AMD", "INTC", "ORCL",
    ],
    "US Finance": [
        "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "AXP", "SCHW", "USB",
    ],
    "Global ETFs": [
        "SPY", "QQQ", "EEM", "VTI", "IWM", "GLD", "TLT", "HYG", "VWO", "ARKK",
    ],
}

TICKER_DISPLAY_NAMES = {
    "RELIANCE.NS": "Reliance",  "TCS.NS": "TCS",       "HDFCBANK.NS": "HDFC Bank",
    "INFY.NS": "Infosys",       "ICICIBANK.NS": "ICICI", "HINDUNILVR.NS": "HUL",
    "ITC.NS": "ITC",            "SBIN.NS": "SBI",       "BAJFINANCE.NS": "Bajaj Finance",
    "KOTAKBANK.NS": "Kotak",    "AAPL": "Apple",        "MSFT": "Microsoft",
    "GOOGL": "Alphabet",        "AMZN": "Amazon",       "NVDA": "NVIDIA",
    "META": "Meta",             "TSLA": "Tesla",        "AMD": "AMD",
    "INTC": "Intel",            "ORCL": "Oracle",       "JPM": "JPMorgan",
    "BAC": "Bank of America",   "WFC": "Wells Fargo",   "GS": "Goldman Sachs",
    "MS": "Morgan Stanley",     "C": "Citigroup",       "BLK": "BlackRock",
    "SPY": "S&P 500 ETF",       "QQQ": "NASDAQ ETF",    "GLD": "Gold ETF",
}


def get_display_name(ticker: str) -> str:
    return TICKER_DISPLAY_NAMES.get(ticker, ticker)


def fetch_price_data(
    tickers: List[str],
    start: datetime,
    end: datetime,
    price_col: str = "Close",
) -> pd.DataFrame:
    raw = yf.download(
        tickers,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw[price_col]
    else:
        prices = raw[[price_col]].rename(columns={price_col: tickers[0]})

    prices = prices.dropna(how="all")
    prices.index = pd.to_datetime(prices.index)
    prices = prices[sorted(prices.columns)]
    return prices


def fetch_ticker_info(ticker: str) -> Dict:
    try:
        info = yf.Ticker(ticker).info
        return {
            "name":        info.get("longName", ticker),
            "sector":      info.get("sector", "N/A"),
            "market_cap":  info.get("marketCap"),
            "pe_ratio":    info.get("trailingPE"),
            "dividend":    info.get("dividendYield"),
            "52w_high":    info.get("fiftyTwoWeekHigh"),
            "52w_low":     info.get("fiftyTwoWeekLow"),
            "currency":    info.get("currency", "USD"),
        }
    except Exception:
        return {}


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna()


def compute_cumulative_returns(returns: pd.DataFrame) -> pd.DataFrame:
    return (1 + returns).cumprod() - 1


def compute_rolling_volatility(
    returns: pd.DataFrame,
    window: int = 21,
) -> pd.DataFrame:
    return returns.rolling(window).std() * np.sqrt(TRADING_DAYS_PER_YEAR)


def compute_moving_averages(
    prices: pd.DataFrame,
    windows: List[int] = [20, 50, 200],
) -> Dict[int, pd.DataFrame]:
    return {w: prices.rolling(w).mean() for w in windows}


def compute_bollinger_bands(
    prices: pd.DataFrame,
    window: int = 20,
    n_std: float = 2.0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    mid   = prices.rolling(window).mean()
    std   = prices.rolling(window).std()
    upper = mid + n_std * std
    lower = mid - n_std * std
    return upper, mid, lower


def normalise_prices(prices: pd.DataFrame) -> pd.DataFrame:
    return prices / prices.iloc[0] * 100
