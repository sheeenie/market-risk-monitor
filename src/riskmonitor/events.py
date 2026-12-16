"""Event study: how much did a piece of news move the stock, beyond what the market did?

Method (the standard "market model" event study from finance research):
1. Estimation window: about one year of normal days *before* the event, ending
   10 trading days before it so the news itself does not leak in.
   Fit  r_stock = a + b * r_market + e  by ordinary least squares (OLS).
2. Event window: e.g. the day before to the day after the event (-1, +1).
   Expected return = a + b * r_market. Abnormal return AR = actual - expected.
3. Cumulative abnormal return CAR = sum of AR over the event window.
   t-stat = CAR / (sigma_e * sqrt(days in window)). |t| > 1.96 is significant at 5%.

The event list lives in data/events.csv and is curated by hand: date, label,
category and a source URL for every row.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

EVENTS_CSV = Path("data/events.csv")


@dataclass
class EventResult:
    date: str
    label: str
    category: str
    alpha: float
    beta: float
    resid_sigma: float
    car: float
    t_stat: float
    p_value: float
    day0_return: float
    day0_abnormal: float

    def to_dict(self) -> dict:
        return asdict(self)


def load_events(path: Path = EVENTS_CSV, ticker: str | None = None) -> pd.DataFrame:
    ev = pd.read_csv(path, parse_dates=["date"], comment="#")
    if ticker:
        ev = ev[ev["ticker"].str.upper().isin([ticker.upper(), "*"])]
    return ev.sort_values("date").reset_index(drop=True)


def event_study(
    stock: pd.Series,
    market: pd.Series,
    event_date: pd.Timestamp,
    label: str = "",
    category: str = "",
    est_len: int = 250,
    gap: int = 10,
    window: tuple[int, int] = (-1, 1),
) -> EventResult | None:
    """Run one market-model event study. Returns None if there is not enough history."""
    both = pd.concat([stock.rename("s"), market.rename("m")], axis=1).dropna()
    # first trading day on or after the event date (news after the close hits the next day)
    pos = both.index.searchsorted(pd.Timestamp(event_date))
    if pos >= len(both):
        return None
    est_end = pos - gap
    est_start = est_end - est_len
    lo, hi = pos + window[0], pos + window[1]
    if est_start < 0 or hi >= len(both):
        return None

    est = both.iloc[est_start:est_end]
    b, a = np.polyfit(est["m"], est["s"], 1)  # OLS slope and intercept
    resid = est["s"] - (a + b * est["m"])
    sigma = float(resid.std(ddof=2))  # 2 parameters estimated

    ev = both.iloc[lo : hi + 1]
    ar = ev["s"] - (a + b * ev["m"])
    car = float(ar.sum())
    t_stat = car / (sigma * np.sqrt(len(ev)))
    p = float(2 * student_t.sf(abs(t_stat), df=len(est) - 2))
    day0 = both.iloc[pos]
    return EventResult(
        date=both.index[pos].strftime("%Y-%m-%d"),
        label=label,
        category=category,
        alpha=float(a),
        beta=float(b),
        resid_sigma=sigma,
        car=car,
        t_stat=float(t_stat),
        p_value=p,
        day0_return=float(day0["s"]),
        day0_abnormal=float(day0["s"] - (a + b * day0["m"])),
    )


def study_all(stock: pd.Series, market: pd.Series, events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, e in events.iterrows():
        date = e["date"]
        # news released after the US close can only move the price on the next trading day
        if str(e.get("timing", "")).strip() == "after_close":
            date = date + pd.offsets.BDay(1)
        res = event_study(stock, market, date, e.get("label", ""), e.get("category", ""))
        if res is not None:
            rows.append(res.to_dict())
    return pd.DataFrame(rows)


def explain_flags(
    flagged: pd.DataFrame, events: pd.DataFrame, tolerance_days: int = 1
) -> pd.DataFrame:
    """Attach the nearest known event (within +/- `tolerance_days` trading days) to each flagged day.

    Flagged days with no event are the interesting ones: either news you have not
    logged yet, or the market moving for reasons nobody wrote down.
    """
    out = flagged.copy()
    labels = []
    for day in out.index:
        near = [
            e["label"]
            for _, e in events.iterrows()
            # business days between the two dates, so a Friday event matches the Monday move
            if abs(np.busday_count(e["date"].date(), day.date())) <= tolerance_days
        ]
        labels.append("; ".join(near))
    out["event"] = labels
    return out
