"""Synthetic data so the tests never touch the network and always give the same answer."""

import numpy as np
import pandas as pd
import pytest

from riskmonitor.data import Prices


@pytest.fixture
def synthetic_prices() -> Prices:
    """800 business days. Stock = 1.5 x market + noise, with one big stock-specific crash."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2022-01-03", periods=800)
    m = rng.normal(0.0004, 0.01, len(idx))
    s = 1.5 * m + rng.normal(0, 0.01, len(idx))
    s[700] = -0.20  # stock-only crash on day 700
    close = pd.DataFrame(
        {"STK": 100 * np.cumprod(1 + s), "MKT": 100 * np.cumprod(1 + m)}, index=idx
    )
    vol = pd.DataFrame({"STK": rng.lognormal(15, 0.2, len(idx)), "MKT": 1e6}, index=idx)
    vol.iloc[700, 0] *= 20  # volume spike on the crash day
    return Prices(close=close, volume=vol)
