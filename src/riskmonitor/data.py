"""Load daily prices and volumes from Yahoo Finance (via yfinance), with a local CSV cache.

Why a cache: every run downloads the same history again. Saving it lets you
re-run offline and makes a result reproducible (you can say exactly which data
produced which number).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

CACHE_DIR = Path("data/cache")


@dataclass
class Prices:
    """Daily close prices and volumes, one column per ticker, indexed by date."""

    close: pd.DataFrame
    volume: pd.DataFrame

    def returns(self) -> pd.DataFrame:
        """Simple daily returns: r_t = P_t / P_{t-1} - 1.

        We use simple (not log) returns because a VaR is a statement about the
        percentage you can lose on a position, and that is a simple return.
        """
        return self.close.pct_change().dropna(how="all")


def drop_unfinished_day(close: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Drop today's row if the US market has not closed yet.

    During trading hours Yahoo returns a row for today with the *latest* price as
    "Close". Treating that as a daily close would mix a half day into a daily
    model. The regular session ends 16:00 New York time; we wait until 16:30.
    """
    now = now or pd.Timestamp.now(tz="America/New_York")
    last = pd.Timestamp(close.index[-1]).date()
    if last == now.date() and (now.hour, now.minute) < (16, 30):
        return close.iloc[:-1]
    return close


def _cache_path(tickers: list[str], start: str) -> Path:
    return CACHE_DIR / f"{'_'.join(sorted(tickers))}_{start}.csv"


def load_prices(
    tickers: list[str],
    start: str = "2022-01-01",
    end: str | None = None,
    offline: bool = False,
) -> Prices:
    """Download adjusted daily prices for `tickers`, or read them from the cache if `offline`.

    Prices are *adjusted* (auto_adjust=True) so stock splits and dividends do not
    show up as fake crashes. NVIDIA's 10-for-1 split in June 2024 would otherwise
    look like a -90% day.
    """
    path = _cache_path(tickers, start)
    if offline:
        if not path.exists():
            raise FileNotFoundError(f"No cached data at {path}. Run once without --offline.")
        raw = pd.read_csv(path, header=[0, 1], index_col=0, parse_dates=True)
    else:
        import yfinance as yf  # imported here so tests never need the network

        raw = yf.download(
            tickers, start=start, end=end, auto_adjust=True, progress=False, group_by="column"
        )
        if raw is None or raw.empty:
            raise RuntimeError(f"Yahoo Finance returned no data for {tickers}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw.to_csv(path)

    raw.index = pd.to_datetime(raw.index)
    close = drop_unfinished_day(raw["Close"][tickers].astype(float)).dropna(how="all")
    volume = raw["Volume"][tickers].astype(float).loc[close.index]
    return Prices(close=close, volume=volume)
