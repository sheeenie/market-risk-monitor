"""Flag days when the stock behaved unusually, and say *why* it looks unusual.

Each flag is a simple, explainable rule. No black-box model on purpose: in a
bank, a flag you cannot explain to a risk manager is a flag nobody acts on.

Flags (all use only information up to the day before, except the day's own move):
- var_breach:     the loss was bigger than that morning's VaR.
- big_move:       |return| > 3 x EWMA volatility (a "3-sigma day").
- volume_spike:   log volume more than 3 standard deviations above its 20-day average.
- stock_specific: the move *not* explained by the market (benchmark) was > 3 sigma.
                  This is the one that points at company news rather than macro news.
- market_wide:    the benchmark itself had a 3-sigma day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .var import ewma_volatility

Z_THRESHOLD = 3.0
VOLUME_WINDOW = 20
BETA_WINDOW = 60


def rolling_beta(stock: pd.Series, market: pd.Series, window: int = BETA_WINDOW) -> pd.Series:
    """beta = cov(stock, market) / var(market) over the last `window` days (shifted: no look-ahead)."""
    cov = stock.rolling(window).cov(market)
    var = market.rolling(window).var()
    return (cov / var).shift(1).rename("beta")


def abnormal_returns(
    stock: pd.Series, market: pd.Series, window: int = BETA_WINDOW
) -> pd.DataFrame:
    """Split each day's return into a market part (beta * market return) and an abnormal part."""
    beta = rolling_beta(stock, market, window)
    ar = stock - beta * market
    ar_sigma = ar.rolling(window).std().shift(1)
    return pd.DataFrame({"beta": beta, "abnormal_return": ar, "abnormal_z": ar / ar_sigma})


def flag_days(
    stock_ret: pd.Series,
    volume: pd.Series,
    var: pd.Series,
    market_ret: pd.Series | None = None,
    z: float = Z_THRESHOLD,
) -> pd.DataFrame:
    """One row per day with the numbers behind each flag, the flags, and a `reasons` string."""
    df = pd.DataFrame({"return": stock_ret, "var": var})
    df["ewma_vol"] = ewma_volatility(stock_ret)
    df["return_z"] = df["return"] / df["ewma_vol"]

    logv = np.log(volume.replace(0, np.nan)).reindex(df.index)
    mu = logv.rolling(VOLUME_WINDOW).mean().shift(1)
    sd = logv.rolling(VOLUME_WINDOW).std().shift(1)
    df["volume_z"] = (logv - mu) / sd

    df["var_breach"] = -df["return"] > df["var"]
    df["big_move"] = df["return_z"].abs() > z
    df["volume_spike"] = df["volume_z"] > z

    if market_ret is not None:
        mkt = market_ret.reindex(df.index)
        df = df.join(abnormal_returns(df["return"], mkt))
        df["market_return"] = mkt
        df["market_z"] = mkt / ewma_volatility(mkt)
        df["market_wide"] = df["market_z"].abs() > z
        df["stock_specific"] = (df["abnormal_z"].abs() > z) & ~df["market_wide"]
    else:
        df["market_wide"] = False
        df["stock_specific"] = False

    flag_cols = ["var_breach", "big_move", "volume_spike", "stock_specific", "market_wide"]
    df["flagged"] = df[flag_cols].any(axis=1)
    df["reasons"] = df[flag_cols].apply(
        lambda row: ", ".join(c for c in flag_cols if row[c]), axis=1
    )
    return df


def flagged_only(flags: pd.DataFrame) -> pd.DataFrame:
    return flags[flags["flagged"]]
