"""Price loading. Real data comes from a CSV you provide or from Yahoo Finance
(optional `yfinance`). `synthetic_prices` exists only for the offline demo and tests."""
from __future__ import annotations
import numpy as np
import pandas as pd


def load_csv(path: str) -> pd.DataFrame:
    """CSV with a 'Date' column and one column of close prices per ticker."""
    df = pd.read_csv(path, parse_dates=["Date"]).set_index("Date").sort_index()
    return df.dropna(how="all").ffill().dropna()


def load_yahoo(tickers: list[str], period: str = "2y") -> pd.DataFrame:
    import yfinance as yf  # optional dependency
    df = yf.download(tickers, period=period, auto_adjust=True, progress=False)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0])
    return df.dropna(how="all").ffill().dropna()


def synthetic_prices(tickers: list[str], days: int = 504, seed: int = 0) -> pd.DataFrame:
    """Correlated geometric Brownian motion. NOT market data: demo/tests only."""
    rng = np.random.default_rng(seed)
    n = len(tickers)
    base = 0.5 * np.ones((n, n)) + 0.5 * np.eye(n)          # pairwise correlation 0.5
    vols = np.linspace(0.15, 0.45, n) / np.sqrt(252)
    cov = base * np.outer(vols, vols)
    rets = rng.multivariate_normal(np.full(n, 0.0003), cov, size=days)
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range("2025-01-01", periods=days)
    return pd.DataFrame(prices, index=idx, columns=tickers)
