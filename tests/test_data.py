import pandas as pd

from riskmonitor.data import drop_unfinished_day


def _frame(last_day: str) -> pd.DataFrame:
    idx = pd.bdate_range(end=last_day, periods=3)
    return pd.DataFrame({"X": [1.0, 2.0, 3.0]}, index=idx)


def test_drops_today_while_market_open():
    now = pd.Timestamp("2026-12-16 10:40", tz="America/New_York")
    assert len(drop_unfinished_day(_frame("2026-12-16"), now)) == 2


def test_keeps_today_after_close_and_past_days():
    after = pd.Timestamp("2026-12-16 17:00", tz="America/New_York")
    assert len(drop_unfinished_day(_frame("2026-12-16"), after)) == 3
    morning = pd.Timestamp("2026-12-17 10:00", tz="America/New_York")
    assert len(drop_unfinished_day(_frame("2026-12-16"), morning)) == 3
