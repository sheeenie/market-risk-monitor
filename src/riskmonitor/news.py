"""Collect news headlines and keep your own history of them.

Yahoo Finance only returns the most recent headlines (roughly the last 10-20),
not an archive. So the tool *saves* every headline it sees to
data/news/<TICKER>.jsonl. Run `mrm news` (or `mrm watch`) regularly and you build
a dated news log you can line up against price moves later.

Headlines are UNTRUSTED input: anyone can write a headline. They are shown to
the AI as quoted data, and the note's guardrails (no digits allowed in AI text)
mean a number inside a headline can never end up in the risk note.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

NEWS_DIR = Path("data/news")


def fetch_headlines(ticker: str) -> list[dict]:
    """Latest headlines from Yahoo Finance as plain dicts: id, time (UTC ISO), title, provider, url."""
    import yfinance as yf

    out = []
    for item in yf.Ticker(ticker).news or []:
        c = item.get("content", item)
        out.append(
            {
                "id": item.get("id") or c.get("id"),
                "time": c.get("pubDate") or c.get("displayTime"),
                "title": (c.get("title") or "").strip(),
                "provider": (c.get("provider") or {}).get("displayName", ""),
                "url": (c.get("canonicalUrl") or {}).get("url", ""),
            }
        )
    return [h for h in out if h["id"] and h["title"]]


def store_headlines(ticker: str, headlines: list[dict], news_dir: Path = NEWS_DIR) -> int:
    """Append headlines not already stored. Returns how many were new."""
    news_dir.mkdir(parents=True, exist_ok=True)
    path = news_dir / f"{ticker.upper()}.jsonl"
    seen = {h["id"] for h in load_headlines(ticker, news_dir)}
    new = [h for h in headlines if h["id"] not in seen]
    with path.open("a", encoding="utf-8") as f:
        for h in new:
            f.write(json.dumps(h, ensure_ascii=False) + "\n")
    return len(new)


def load_headlines(ticker: str, news_dir: Path = NEWS_DIR) -> list[dict]:
    path = news_dir / f"{ticker.upper()}.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def headlines_between(
    ticker: str, start: pd.Timestamp, end: pd.Timestamp, news_dir: Path = NEWS_DIR
) -> list[dict]:
    """Stored headlines published between `start` and `end` (inclusive, UTC dates)."""
    rows = []
    for h in load_headlines(ticker, news_dir):
        ts = pd.Timestamp(h["time"]).tz_localize(None) if h.get("time") else None
        if ts is not None and start <= ts.normalize() <= end:
            rows.append(h)
    return sorted(rows, key=lambda h: h["time"], reverse=True)
