"""Value-at-Risk (VaR), three ways.

Definition used here: the 1-day VaR at confidence level alpha (say 99%) is the
loss L such that, on a normal day, P(loss > L) = 1 - alpha. With alpha = 99%,
you expect losses to exceed the VaR on about 1 day in 100.

VaR is reported as a positive number (a loss of 4.2% is VaR = 0.042).

No look-ahead: the VaR for day t is computed only from returns up to day t-1.
That is what you would have known that morning, and it is what makes the
backtest honest. Every function below shifts by one day for that reason.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

DEFAULT_WINDOW = 250  # about one trading year
EWMA_LAMBDA = 0.94  # RiskMetrics (J.P. Morgan, 1996) value for daily data


def historical_var(
    returns: pd.Series, alpha: float = 0.99, window: int = DEFAULT_WINDOW
) -> pd.Series:
    """Historical simulation: the (1 - alpha) quantile of the last `window` returns.

    No assumption about the shape of the distribution. Weakness: every day in the
    window counts equally, so it reacts slowly when the market suddenly changes,
    and a crash stays in the number for exactly `window` days, then drops out.
    """
    q = returns.rolling(window).quantile(1 - alpha)
    return (-q).shift(1).rename(f"hist_{int(alpha * 100)}")


def next_day_historical_var(
    returns: pd.Series, alpha: float = 0.99, window: int = DEFAULT_WINDOW
) -> float:
    """VaR for the *next* trading day, from the last `window` returns including today's."""
    return float(-returns.dropna().iloc[-window:].quantile(1 - alpha))


def parametric_var(
    returns: pd.Series, alpha: float = 0.99, window: int = DEFAULT_WINDOW
) -> pd.Series:
    """Variance-covariance (normal) VaR: VaR = z * sigma - mu.

    Assumes returns are normally distributed. Stock returns have fatter tails
    than a normal distribution, so this usually *underestimates* extreme losses.
    The backtest will show that.
    """
    z = norm.ppf(alpha)
    mu = returns.rolling(window).mean()
    sigma = returns.rolling(window).std()
    return (z * sigma - mu).shift(1).rename(f"param_{int(alpha * 100)}")


def ewma_volatility(
    returns: pd.Series, lam: float = EWMA_LAMBDA, seed_window: int = 30
) -> pd.Series:
    """Exponentially weighted volatility: sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * r_{t-1}^2.

    Recent days weigh more, so the estimate reacts within days when volatility
    jumps. The returned value for day t uses returns up to t-1 only.
    """
    r = returns.to_numpy(dtype=float)
    var = np.full(len(r), np.nan)
    if len(r) <= seed_window:
        return pd.Series(var, index=returns.index, name="ewma_vol")
    var[seed_window] = np.var(r[:seed_window])
    for t in range(seed_window + 1, len(r)):
        var[t] = lam * var[t - 1] + (1 - lam) * r[t - 1] ** 2
    return pd.Series(np.sqrt(var), index=returns.index, name="ewma_vol")


def ewma_var(returns: pd.Series, alpha: float = 0.99, lam: float = EWMA_LAMBDA) -> pd.Series:
    """EWMA VaR: z * sigma_t, with sigma_t from `ewma_volatility` (mean assumed zero)."""
    return (norm.ppf(alpha) * ewma_volatility(returns, lam)).rename(f"ewma_{int(alpha * 100)}")


def historical_es(
    returns: pd.Series, alpha: float = 0.99, window: int = DEFAULT_WINDOW
) -> pd.Series:
    """Expected Shortfall (ES): the average loss on the days that were worse than the VaR.

    while VaR says "1 day in 100 is worse than X", ES answers "how bad, on average,
    are those days?". Basel's newer rules (FRTB) use ES at 97.5% instead of VaR.
    Same window and one-day shift as `historical_var`, so no look-ahead
    """

    def tail_mean(x: np.ndarray) -> float:
        cutoff = np.quantile(x, 1 - alpha)
        return float(
            -x[x <= cutoff].mean()
        )  # returns average of the days at or below cutoff (1st-percentile return, aka. VaR line)

    es = returns.rolling(window).apply(
        tail_mean, raw=True
    )  # rolling(window) looks at last 250 days
    return es.shift(1).rename(f"es_{int(alpha * 100)}")


METHODS = {
    "hist": historical_var,
    "param": parametric_var,
    "ewma": ewma_var,
}


def compute_all(returns: pd.Series, alphas: tuple[float, ...] = (0.95, 0.99)) -> pd.DataFrame:
    """All methods at all confidence levels, one column each (e.g. hist_99, ewma_95)."""
    cols = [fn(returns, alpha=a) for a in alphas for fn in METHODS.values()]
    return pd.concat(cols, axis=1)
