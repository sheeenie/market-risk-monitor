"""Near-real-time watch: poll intraday prices and headlines during the trading day.

Every `interval` seconds:
1. Download today's 5-minute bars (Yahoo delays these by up to ~15 minutes).
2. Compute the move since yesterday's close and compare it with today's 99% VaR
   (computed from daily data, so it is fixed for the day, as in a real bank).
3. Fetch headlines; print and store any new ones.
4. Print an ALERT when the intraday loss is past the VaR, or past half of it.
Everything is appended to data/watch/<TICKER>.jsonl so you can replay the day:
which headline came out, and what the price did in the next minutes.
"""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path

from . import news

WATCH_DIR = Path("data/watch")


def intraday_move(ticker: str, prev_close: float) -> tuple[str, float, float] | None:
    """(timestamp, last price, return since previous close) from today's 5-minute bars."""
    import yfinance as yf

    bars = yf.download(ticker, period="1d", interval="5m", auto_adjust=True, progress=False)
    if bars is None or bars.empty:
        return None
    last = float(bars["Close"][ticker].dropna().iloc[-1])
    ts = bars.index[-1].isoformat()
    return ts, last, last / prev_close - 1


def check_once(ticker: str, prev_close: float, var_99: float, watch_dir: Path = WATCH_DIR) -> dict:
    move = intraday_move(ticker, prev_close)
    heads = news.fetch_headlines(ticker)
    new = news.store_headlines(ticker, heads)
    record = {
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "var_99": var_99,
        "new_headlines": [h["title"] for h in heads[:new]] if new else [],
    }
    if move:
        ts, last, ret = move
        level = "BREACH" if -ret > var_99 else "WARNING" if -ret > var_99 / 2 else "ok"
        record.update({"bar_time": ts, "price": last, "return_since_close": ret, "level": level})
    watch_dir.mkdir(parents=True, exist_ok=True)
    with (watch_dir / f"{ticker.upper()}.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def run(
    ticker: str, prev_close: float, var_99: float, interval: int = 300, once: bool = False
) -> None:
    print(
        f"Watching {ticker}: previous close {prev_close:.2f}, 99% VaR {var_99:.2%}. Ctrl-C to stop."
    )
    while True:
        rec = check_once(ticker, prev_close, var_99)
        if "return_since_close" in rec:
            flag = "" if rec["level"] == "ok" else f"  <-- {rec['level']}"
            print(
                f"[{rec['bar_time']}] {rec['price']:.2f} ({rec['return_since_close']:+.2%}){flag}"
            )
        for h in rec["new_headlines"]:
            print(f"    NEWS: {h}")
        if once:
            return
        time.sleep(interval)
