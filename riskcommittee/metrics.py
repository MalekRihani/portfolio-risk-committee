"""Deterministic risk metrics. Agents call these as tools; the LLM never computes numbers."""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def portfolio_returns(returns: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    w = pd.Series(weights).reindex(returns.columns).fillna(0.0)
    return returns @ (w / w.sum())


def annual_volatility(r: pd.Series) -> float:
    return float(r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def annual_return(r: pd.Series) -> float:
    return float((1 + r).prod() ** (TRADING_DAYS / len(r)) - 1)


def sharpe(r: pd.Series, risk_free: float = 0.0) -> float:
    vol = annual_volatility(r)
    return float((annual_return(r) - risk_free) / vol) if vol > 0 else 0.0


def max_drawdown(r: pd.Series) -> float:
    wealth = (1 + r).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def historical_var(r: pd.Series, level: float = 0.95) -> float:
    """1-day historical Value-at-Risk, returned as a positive loss fraction."""
    return float(-np.quantile(r, 1 - level))


def expected_shortfall(r: pd.Series, level: float = 0.95) -> float:
    cutoff = np.quantile(r, 1 - level)
    return float(-r[r <= cutoff].mean())


def risk_contributions(returns: pd.DataFrame, weights: dict[str, float]) -> dict[str, float]:
    """Share of portfolio variance coming from each asset (sums to 1)."""
    w = pd.Series(weights).reindex(returns.columns).fillna(0.0)
    w = w / w.sum()
    cov = returns.cov().values
    port_var = float(w.values @ cov @ w.values)
    contrib = w.values * (cov @ w.values) / port_var
    return dict(zip(returns.columns, map(float, contrib)))


def high_correlation_pairs(returns: pd.DataFrame, threshold: float = 0.8) -> list[tuple[str, str, float]]:
    c = returns.corr()
    cols = list(c.columns)
    return [(a, b, float(c.loc[a, b])) for i, a in enumerate(cols) for b in cols[i + 1:]
            if c.loc[a, b] >= threshold]
