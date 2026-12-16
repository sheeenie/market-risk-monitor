import numpy as np
import pandas as pd
import pytest

from riskmonitor import backtest as bt


def test_kupiec_accepts_expected_rate_and_rejects_far_off():
    lr, p = bt.kupiec_pof(n=1000, x=10, p=0.01)
    assert lr == pytest.approx(0, abs=1e-9) and p == pytest.approx(1)
    _, p_bad = bt.kupiec_pof(n=1000, x=30, p=0.01)
    assert p_bad < 0.001


def test_kupiec_handles_zero_exceptions():
    lr, p = bt.kupiec_pof(n=250, x=0, p=0.01)
    assert lr == pytest.approx(-2 * 250 * np.log(0.99))
    assert 0 < p < 1


def test_christoffersen_detects_clustering():
    spread = pd.Series([i % 50 == 0 for i in range(1000)])
    clustered = pd.Series([400 <= i < 420 for i in range(1000)])
    assert bt.christoffersen_independence(spread)[1] > 0.05
    assert bt.christoffersen_independence(clustered)[1] < 0.001


@pytest.mark.parametrize(
    "x,zone", [(0, "green"), (4, "green"), (5, "yellow"), (9, "yellow"), (10, "red")]
)
def test_basel_zones(x, zone):
    assert bt.basel_zone(x) == zone


def test_exceptions_count_losses_beyond_var():
    r = pd.Series([-0.05, -0.01, 0.02, -0.03])
    v = pd.Series([0.04, 0.04, 0.04, 0.04])
    assert bt.exceptions(r, v).tolist() == [True, False, False, False]


def test_good_model_not_rejected_bad_model_rejected():
    rng = np.random.default_rng(7)
    r = pd.Series(rng.normal(0, 0.01, 2000))
    good = pd.Series(0.01 * 2.326, index=r.index)  # true 99% quantile of N(0, 1%)
    bad = pd.Series(0.01 * 1.0, index=r.index)  # far too small
    assert bt.backtest(r, good, 0.99).verdict() == "not rejected"
    assert bt.backtest(r, bad, 0.99).verdict() == "rejected: breaches too often"
