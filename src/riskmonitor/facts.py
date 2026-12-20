"""
contains single source of truth for every number in the risk note

This computes each fact, gives it a name and a format. The programme never writes a
number: it writes {placeholders} like {var_99_hist}, and 'render' swaps in the
value formatted here. So a number in the note is always one this file produced.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .var import historical_es


@dataclass(frozen=True)
class Fact:
    value: object
    kind: str  # pct, pct_signed, money, int, num, date, text
    meaning: str

    def render(self) -> str:
        v = self.value
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "n/a"
        match self.kind:
            case "pct":
                return f"{v * 100:.2f}%"
            case "pct_signed":
                return f"{v * 100:+.2f}%"
            case "money":
                return f"${v:,.2f}"
            case "int":
                return f"{int(v)}"
            case "num":
                return f"{v:.2f}"
            case "date":
                return pd.Timestamp(v).strftime("%Y-%m-%d")
            case _:
                return str(v)


Facts = dict[str, Fact]


def build_facts(
    ticker: str,
    benchmark: str,
    close: pd.Series,
    flags: pd.DataFrame,
    var_table: pd.DataFrame,
    backtests: pd.DataFrame,
) -> Facts:
    """Collect the facts for the latest day in `flags`."""
    day = flags.index[-1]
    row = flags.loc[day]
    vt = var_table.loc[day]
    bt = backtests.loc["hist_99"]
    last_year = close.loc[:day].iloc[-252:]
    recent = flags.iloc[-20:]

    def f(value, kind, meaning):
        return Fact(value, kind, meaning)

    return {
        "ticker": f(ticker, "text", "the stock"),
        "benchmark": f(benchmark, "text", "the market benchmark used to separate market moves"),
        "asof_date": f(day, "date", "the trading day this note is about"),
        "close_price": f(float(close.loc[day]), "money", "closing price that day"),
        "day_return": f(float(row["return"]), "pct_signed", "the stock's return that day"),
        "market_return": f(
            float(row.get("market_return", float("nan"))),
            "pct_signed",
            "the benchmark's return that day",
        ),
        "abnormal_return": f(
            float(row.get("abnormal_return", float("nan"))),
            "pct_signed",
            "the part of the stock's move not explained by the market (beta-adjusted)",
        ),
        "beta": f(
            float(row.get("beta", float("nan"))),
            "num",
            "how much the stock typically moves per 1% market move (last 60 days)",
        ),
        "var_99_hist": f(float(vt["hist_99"]), "pct", "99% one-day VaR, historical simulation"),
        "var_99_ewma": f(float(vt["ewma_99"]), "pct", "99% one-day VaR, EWMA volatility"),
        "var_99_param": f(float(vt["param_99"]), "pct", "99% one-day VaR, normal distribution"),
        "es_99_hist": f(
            float(historical_es(flags["return"]).loc[day]),
            "pct",
            "99% Expected Shortfall: average loss on the days worse than the 99% VaR",
        ),
        "var_95_hist": f(float(vt["hist_95"]), "pct", "95% one-day VaR, historical simulation"),
        "ewma_vol_annual": f(
            float(row["ewma_vol"]) * math.sqrt(252), "pct", "current volatility, annualised"
        ),
        "breach_today": f(
            "yes" if bool(row["var_breach"]) else "no",
            "text",
            "did the loss exceed the 99% historical VaR",
        ),
        "flags_today": f(row["reasons"] or "none", "text", "which anomaly rules fired that day"),
        "exceptions_250": f(
            int(bt["exceptions_last_250"]),
            "int",
            "99% historical VaR breaches in the last 250 trading days",
        ),
        "expected_250": f(2.5, "num", "breaches expected in 250 days if the 99% VaR is right"),
        "basel_zone": f(bt["basel_zone"], "text", "Basel traffic-light zone (green/yellow/red)"),
        "backtest_days": f(int(bt["days"]), "int", "trading days in the full backtest"),
        "backtest_exceptions": f(
            int(bt["exceptions"]), "int", "99% historical VaR breaches over the full backtest"
        ),
        "backtest_expected": f(
            float(bt["expected"]),
            "num",
            "breaches expected over the full backtest if the VaR is right",
        ),
        "backtest_verdict": f(
            bt["verdict"],
            "text",
            "Kupiec + Christoffersen verdict on the 99% historical VaR, full backtest",
        ),
        "kupiec_p": f(
            float(bt["kupiec_p"]), "num", "Kupiec test p-value, full backtest (below 0.05 = reject)"
        ),
        "drawdown": f(
            float(close.loc[day] / last_year.max() - 1),
            "pct_signed",
            "distance from the highest close in the last year",
        ),
        "return_20d": f(
            float(close.loc[day] / close.loc[:day].iloc[-21] - 1),
            "pct_signed",
            "return over the last 20 trading days",
        ),
        "flagged_days_20": f(
            int(recent["flagged"].sum()),
            "int",
            "days with at least one anomaly flag in the last 20 trading days",
        ),
    }


def facts_table(facts: Facts) -> str:
    """Markdown table of every fact, for the report appendix (so a reviewer can check each number)."""
    lines = ["| fact | value | meaning |", "|---|---|---|"]
    lines += [f"| `{k}` | {v.render()} | {v.meaning} |" for k, v in facts.items()]
    return "\n".join(lines)
