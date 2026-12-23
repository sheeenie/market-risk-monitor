"""Compare several stocks side by side: which one is riskier, and on which measure?

Two rules keep the comparison fair:

1. Same day for everyone. Prices are cut at the last day that every stock has, so
   one stock is never judged on fresher data than another.
2. No made-up "risk score". Each measure answers a different question, so each gets
   its own row and its own answer. When they disagree, that is worth knowing.

Every number is a fact from facts.py, so it matches the single-stock report.
"""

from __future__ import annotations

import pandas as pd

from .data import Prices, load_prices
from .facts import Facts
from .pipeline import analyse

# fact name -> row label. For all of these, further from zero means riskier.
MEASURES = {
    "es_99_hist": "99% Expected Shortfall",
    "var_99_hist": "99% VaR, historical",
    "var_99_ewma": "99% VaR, EWMA",
    "ewma_vol_annual": "Volatility, annualised",
    "beta": "Beta to benchmark",
    "drawdown": "Drawdown from 1y high",
}
# short names for `mrm compare --by`
SORT_KEYS = {
    "es": "es_99_hist",
    "var": "var_99_hist",
    "ewma": "var_99_ewma",
    "vol": "ewma_vol_annual",
    "beta": "beta",
    "drawdown": "drawdown",
}
MIN_DAYS = 300  # 250 for the first VaR, plus some days to judge it on
TIE = 0.05  # values within 5% of the highest are called a tie, not a winner


def _cut(prices: Prices, day: pd.Timestamp) -> Prices:
    return Prices(close=prices.close.loc[:day], volume=prices.volume.loc[:day])


def compare(
    tickers: list[str],
    benchmark: str = "QQQ",
    start: str = "2022-01-01",
    offline: bool = False,
    by: str = "es",
    prices: dict[str, Prices] | None = None,
) -> dict[str, Facts]:
    """Facts per ticker, all for the same day, riskiest first by the `by` measure."""
    tickers = list(dict.fromkeys(t.upper() for t in tickers))  # drop repeats, keep order
    benchmark = benchmark.upper()
    if benchmark in tickers:
        raise ValueError(f"{benchmark} is the benchmark, so it cannot also be compared.")
    if len(tickers) < 2:
        raise ValueError("Give at least two different tickers, for example: NVDA AMD")

    if prices is None:
        prices = {t: load_prices([t, benchmark], start=start, offline=offline) for t in tickers}
    for t in tickers:
        days = len(prices[t].close[[t, benchmark]].dropna())
        if days < MIN_DAYS:
            raise ValueError(f"{t} has {days} days of prices; at least {MIN_DAYS} are needed.")

    last_day = min(prices[t].close[[t, benchmark]].dropna().index[-1] for t in tickers)
    facts = {t: analyse(t, benchmark, prices=_cut(prices[t], last_day)).facts for t in tickers}
    key = SORT_KEYS[by]
    return dict(sorted(facts.items(), key=lambda kv: abs(kv[1][key].value), reverse=True))


def riskiest(facts: dict[str, Facts], measure: str) -> str:
    """The ticker with the highest risk on `measure`, or a tie if others are within 5%."""
    size = {t: abs(f[measure].value) for t, f in facts.items()}
    top = max(size.values())
    close = [t for t, v in size.items() if v >= top * (1 - TIE)]
    return close[0] if len(close) == 1 else "tie: " + ", ".join(close)


def comparison_table(facts: dict[str, Facts]) -> pd.DataFrame:
    """One row per measure, one column per ticker, and who is riskiest on that row."""
    rows = {}
    for name, label in MEASURES.items():
        rows[label] = {t: f[name].render() for t, f in facts.items()}
        rows[label]["riskiest"] = riskiest(facts, name)
    # These judge the VaR model, not the stock, so nobody is "riskiest" here.
    rows["VaR breaches / expected"] = {
        t: f"{f['backtest_exceptions'].render()} / {f['backtest_expected'].render()}"
        for t, f in facts.items()
    } | {"riskiest": "-"}
    rows["Basel zone, last 250 days"] = {t: f["basel_zone"].render() for t, f in facts.items()} | {
        "riskiest": "-"
    }
    return pd.DataFrame.from_dict(rows, orient="index")
