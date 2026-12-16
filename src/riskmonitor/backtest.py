"""Backtesting: was the VaR right as often as it claimed to be?

An *exception* (or *breach*) is a day when the actual loss was larger than that
morning's VaR. A 99% VaR should be breached on about 1% of days.

Three checks, from simplest to strictest:
1. Count: exceptions vs expected (n * (1 - alpha)).
2. Kupiec POF test: is the exception *rate* statistically different from 1 - alpha?
3. Christoffersen independence test: do exceptions *cluster* (a breach today
   making a breach tomorrow more likely)? A good model's breaches are spread out.
Plus the Basel "traffic light" zones regulators use for 99% VaR over 250 days.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd
from scipy.stats import chi2


def exceptions(returns: pd.Series, var: pd.Series) -> pd.Series:
    """True on days where the loss (-return) exceeded the VaR. Days without a VaR are dropped."""
    both = pd.concat([returns.rename("r"), var.rename("var")], axis=1).dropna()
    return (-both["r"] > both["var"]).rename("exception")


def _xlogy(x: float, y: float) -> float:
    """x * log(y), with 0 * log(0) = 0 (the limit), so the tests work with zero exceptions."""
    return 0.0 if x == 0 else x * math.log(y)


def kupiec_pof(n: int, x: int, p: float) -> tuple[float, float]:
    """Kupiec (1995) proportion-of-failures likelihood-ratio test.

    H0: the true exception probability is p. Returns (LR statistic, p-value).
    LR ~ chi-squared with 1 degree of freedom under H0. p-value < 0.05 means
    "reject: the model breaches too often (or too rarely)".
    """
    if n == 0:
        return float("nan"), float("nan")
    phat = x / n
    log_l0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    log_l1 = _xlogy(n - x, 1 - phat) + _xlogy(x, phat)
    lr = -2 * (log_l0 - log_l1)
    return lr, float(chi2.sf(lr, df=1))


def christoffersen_independence(exc: pd.Series) -> tuple[float, float]:
    """Christoffersen (1998) test that today's breach does not depend on yesterday's.

    Counts transitions n_ij = number of days in state i followed by state j
    (0 = no breach, 1 = breach), then compares a model where P(breach) depends
    on yesterday with one where it does not. Returns (LR, p-value), chi-squared 1 df.
    """
    e = exc.astype(int).to_numpy()
    if len(e) < 2:
        return float("nan"), float("nan")
    prev, curr = e[:-1], e[1:]
    n00 = int(((prev == 0) & (curr == 0)).sum())
    n01 = int(((prev == 0) & (curr == 1)).sum())
    n10 = int(((prev == 1) & (curr == 0)).sum())
    n11 = int(((prev == 1) & (curr == 1)).sum())
    if n01 + n11 == 0 or n00 + n10 == 0:
        return 0.0, 1.0  # no breaches at all (or only breaches): nothing to cluster
    pi0 = n01 / (n00 + n01) if n00 + n01 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_l0 = _xlogy(n00 + n10, 1 - pi) + _xlogy(n01 + n11, pi)
    log_l1 = _xlogy(n00, 1 - pi0) + _xlogy(n01, pi0) + _xlogy(n10, 1 - pi1) + _xlogy(n11, pi1)
    lr = -2 * (log_l0 - log_l1)
    return lr, float(chi2.sf(lr, df=1))


def basel_zone(exceptions_last_250: int) -> str:
    """Basel Committee traffic light for a 99% VaR over 250 days: green 0-4, yellow 5-9, red 10+."""
    if exceptions_last_250 <= 4:
        return "green"
    if exceptions_last_250 <= 9:
        return "yellow"
    return "red"


@dataclass
class BacktestResult:
    model: str
    alpha: float
    days: int
    exceptions: int
    expected: float
    exception_rate: float
    kupiec_lr: float
    kupiec_p: float
    christoffersen_lr: float
    christoffersen_p: float
    exceptions_last_250: int
    basel_zone: str | None  # only defined for 99% VaR

    def verdict(self) -> str:
        """Plain-English summary used in reports."""
        if self.kupiec_p < 0.05:
            direction = "too often" if self.exceptions > self.expected else "too rarely"
            return f"rejected: breaches {direction}"
        if self.christoffersen_p < 0.05:
            return "rejected: breaches cluster"
        return "not rejected"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["verdict"] = self.verdict()
        return d


def backtest(returns: pd.Series, var: pd.Series, alpha: float, model: str = "") -> BacktestResult:
    exc = exceptions(returns, var)
    n, x = len(exc), int(exc.sum())
    p = 1 - alpha
    k_lr, k_p = kupiec_pof(n, x, p)
    c_lr, c_p = christoffersen_independence(exc)
    last = int(exc.iloc[-250:].sum())
    return BacktestResult(
        model=model or str(var.name),
        alpha=alpha,
        days=n,
        exceptions=x,
        expected=n * p,
        exception_rate=x / n if n else float("nan"),
        kupiec_lr=k_lr,
        kupiec_p=k_p,
        christoffersen_lr=c_lr,
        christoffersen_p=c_p,
        exceptions_last_250=last,
        basel_zone=basel_zone(last) if abs(alpha - 0.99) < 1e-9 else None,
    )


def backtest_all(returns: pd.Series, var_table: pd.DataFrame) -> pd.DataFrame:
    """Backtest every column of a `var.compute_all` table. Column names end in the level, e.g. _99."""
    rows = []
    for col in var_table.columns:
        alpha = int(col.rsplit("_", 1)[1]) / 100
        rows.append(backtest(returns, var_table[col], alpha, model=col).to_dict())
    return pd.DataFrame(rows).set_index("model")
