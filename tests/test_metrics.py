import numpy as np
import pandas as pd
import pytest
from riskcommittee import metrics as m


def test_constant_returns():
    r = pd.Series([0.001] * 252)
    assert m.annual_volatility(r) == pytest.approx(0.0, abs=1e-12)
    assert m.annual_return(r) == pytest.approx(1.001 ** 252 - 1)
    assert m.max_drawdown(r) == 0.0


def test_drawdown_known_path():
    r = pd.Series([0.10, -0.50, 0.20])   # 1 -> 1.1 -> 0.55 -> 0.66
    assert m.max_drawdown(r) == pytest.approx(-0.5)


def test_var_and_es_order():
    r = pd.Series(np.random.default_rng(1).normal(0, 0.01, 5000))
    var, es = m.historical_var(r), m.expected_shortfall(r)
    assert 0.014 < var < 0.019          # normal 95% quantile ~1.645 sigma
    assert es > var


def test_risk_contributions_sum_to_one():
    rets = pd.DataFrame(np.random.default_rng(2).normal(0, 0.01, (500, 3)), columns=list("ABC"))
    rc = m.risk_contributions(rets, {"A": 0.5, "B": 0.3, "C": 0.2})
    assert sum(rc.values()) == pytest.approx(1.0)


def test_correlated_pairs():
    x = np.random.default_rng(3).normal(0, 0.01, 500)
    rets = pd.DataFrame({"A": x, "B": x * 2, "C": np.random.default_rng(4).normal(0, 0.01, 500)})
    pairs = m.high_correlation_pairs(rets, 0.8)
    assert [(a, b) for a, b, _ in pairs] == [("A", "B")]
