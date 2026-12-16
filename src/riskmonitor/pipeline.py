"""Glue: run every step for one ticker and return the pieces. Used by the CLI and by `watch`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import anomalies, backtest, events, var
from .data import Prices, load_prices
from .facts import Facts, build_facts


@dataclass
class Analysis:
    ticker: str
    benchmark: str
    prices: Prices
    returns: pd.Series
    var_table: pd.DataFrame
    backtests: pd.DataFrame
    flags: pd.DataFrame
    flagged: pd.DataFrame  # flagged days with matched events
    event_results: pd.DataFrame
    facts: Facts


def analyse(
    ticker: str = "NVDA",
    benchmark: str = "QQQ",
    start: str = "2022-01-01",
    offline: bool = False,
    events_csv: Path = events.EVENTS_CSV,
    prices: Prices | None = None,
) -> Analysis:
    prices = prices or load_prices([ticker, benchmark], start=start, offline=offline)
    rets = prices.returns()
    r, m = rets[ticker].dropna(), rets[benchmark].dropna()

    var_table = var.compute_all(r)
    bts = backtest.backtest_all(r, var_table)
    flags = anomalies.flag_days(r, prices.volume[ticker], var_table["hist_99"], m)
    flags = flags.dropna(subset=["var"])  # the first year has no VaR yet

    ev = (
        events.load_events(events_csv, ticker)
        if events_csv.exists()
        else pd.DataFrame(columns=["date", "ticker", "label", "category"])
    )
    flagged = events.explain_flags(anomalies.flagged_only(flags), ev)
    ev_res = events.study_all(r, m, ev) if not ev.empty else pd.DataFrame()

    facts = build_facts(ticker, benchmark, prices.close[ticker], flags, var_table, bts)
    return Analysis(ticker, benchmark, prices, r, var_table, bts, flags, flagged, ev_res, facts)
