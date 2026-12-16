import numpy as np
import pandas as pd
import pytest

from riskmonitor import anomalies, events, var


def test_crash_is_flagged_as_stock_specific(synthetic_prices):
    r = synthetic_prices.returns()
    v = var.historical_var(r["STK"])
    flags = anomalies.flag_days(r["STK"], synthetic_prices.volume["STK"], v, r["MKT"])
    crash = flags.iloc[699]  # returns start one day after prices
    assert crash["var_breach"] and crash["big_move"] and crash["stock_specific"]
    assert crash["volume_spike"]
    assert not crash["market_wide"]
    # a normal day should not be flagged
    assert flags["flagged"].mean() < 0.1


def test_event_study_recovers_beta_and_abnormal_return(synthetic_prices):
    r = synthetic_prices.returns()
    crash_day = r.index[699]
    res = events.event_study(r["STK"], r["MKT"], crash_day, window=(0, 0))
    assert res.beta == pytest.approx(1.5, abs=0.15)
    assert res.day0_abnormal == pytest.approx(-0.20 - res.alpha - res.beta * r["MKT"].iloc[699])
    assert res.t_stat < -10 and res.p_value < 1e-6


def test_event_study_returns_none_without_history(synthetic_prices):
    r = synthetic_prices.returns()
    assert events.event_study(r["STK"], r["MKT"], r.index[50]) is None


def test_explain_flags_matches_nearby_events():
    idx = pd.bdate_range("2025-01-01", periods=10)
    flagged = pd.DataFrame({"return": np.zeros(10)}, index=idx)
    ev = pd.DataFrame({"date": [idx[3]], "label": ["earnings"]})
    out = events.explain_flags(flagged, ev, tolerance_days=1)
    assert out["event"].tolist() == ["", "", "earnings", "earnings", "earnings", "", "", "", "", ""]


def test_events_csv_parses():
    ev = events.load_events(events.EVENTS_CSV, "NVDA")
    assert {"date", "label", "timing"} <= set(ev.columns)
    assert len(ev) > 0
