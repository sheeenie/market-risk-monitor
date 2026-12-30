"""Check command-line input before the program uses it.

Tickers and the start date become part of file names (data/news/NVDA.jsonl).
Unchecked, a "ticker" such as ../../x would make the program write outside its
own folders. This is called path traversal. We list what is allowed and reject
the rest, because a list of everything bad is never complete.
"""

from __future__ import annotations

import argparse
import re
from datetime import date

# Letters and digits, plus the symbols Yahoo uses: BRK-B, 0700.HK, ^GSPC, EURUSD=X
TICKER = re.compile(r"[A-Za-z0-9^][A-Za-z0-9.=-]{0,14}")


def ticker(text: str) -> str:
    """Return the ticker in capitals, or stop with a clear message."""
    if not TICKER.fullmatch(text):
        raise argparse.ArgumentTypeError(f"{text!r} is not a valid ticker, for example: NVDA")
    return text.upper()


def start_date(text: str) -> str:
    """Return the date as YYYY-MM-DD, or stop with a clear message."""
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not a valid date, for example: 2022-01-01"
        ) from None
