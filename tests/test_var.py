import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from riskmonitor import var


def test_historical_var_is_lagged_quantile():
    r = pd.Series(np.linspace(-0.05, 0.05, 101))
    v = var.historical_var(r, alpha=0.99, window=101)
    # first value is NaN until a full window exists, and it is shifted one day
    assert v.iloc[:101].isna().all()
    r2 = pd.concat([r, pd.Series([0.0])], ignore_index=True)
    v2 = var.historical_var(r2, alpha=0.99, window=101)
    assert v2.iloc[101] == pytest.approx(-r.quantile(0.01))


def test_no_look_ahead():
    """A crash on day t must not change the VaR for day t."""
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 400))
    shocked = r.copy()
    shocked.iloc[300] = -0.5
    for fn in (var.historical_var, var.parametric_var, var.ewma_var):
        assert fn(r).iloc[300] == pytest.approx(fn(shocked).iloc[300])
        assert fn(r).iloc[301] != pytest.approx(fn(shocked).iloc[301])


def test_parametric_matches_formula():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.001, 0.02, 300))
    v = var.parametric_var(r, alpha=0.99, window=250)
    window = r.iloc[49:299]
    expected = norm.ppf(0.99) * window.std() - window.mean()
    assert v.iloc[299] == pytest.approx(expected)


def test_ewma_reacts_faster_than_historical():
    calm = np.random.default_rng(2).normal(0, 0.01, 300)
    wild = np.random.default_rng(3).normal(0, 0.04, 20)
    r = pd.Series(np.concatenate([calm, wild]))
    assert var.ewma_var(r).iloc[-1] > 2 * var.historical_var(r).iloc[-1]


def test_compute_all_columns():
    r = pd.Series(np.random.default_rng(4).normal(0, 0.01, 300))
    cols = set(var.compute_all(r).columns)
    assert cols == {"hist_95", "param_95", "ewma_95", "hist_99", "param_99", "ewma_99"}


def test_expected_shortfall_is_at_least_var():
    """ES averages the losses beyond the VaR to make sure it is never smaller than the VaR"""
    rng = np.random.default_rng(3)
    r = pd.Series(rng.standard_t(df=3, size=600) * 0.01)
    es = var.historical_es(r).dropna()
    v = var.historical_var(r).dropna()
    assert (es >= v - 1e-12).all()
    assert (es > v).any()


def test_expected_shortfall_no_look_ahead():
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0, 0.01, 400))
    shocked = r.copy()
    shocked.iloc[300] = -0.5
    assert var.historical_es(r).iloc[300] == pytest.approx(var.historical_es(shocked).iloc[300])
    assert var.historical_es(shocked).iloc[301] > var.historical_es(r).iloc[301]
