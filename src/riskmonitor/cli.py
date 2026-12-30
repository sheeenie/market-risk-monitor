"""Command-line interface: `mrm <command>`. Run `mrm --help` for the list."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .inputs import start_date, ticker


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--ticker", type=ticker, default="NVDA")
    _history(p)


def _history(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--benchmark", type=ticker, default="QQQ", help="market index ETF to compare against"
    )
    p.add_argument(
        "--start", type=start_date, default="2022-01-01", help="first date of price history"
    )
    p.add_argument("--offline", action="store_true", help="use cached prices, no download")


def cmd_run(a: argparse.Namespace) -> None:
    from . import news
    from .note import write_note
    from .pipeline import analyse
    from .report import write_report

    an = analyse(a.ticker, a.benchmark, a.start, a.offline)
    heads = []
    if not a.offline:
        try:
            news.store_headlines(a.ticker, news.fetch_headlines(a.ticker))
        except Exception as e:  # news is nice-to-have; never block the report
            print(f"(could not fetch headlines: {e})")
    day = an.flags.index[-1]
    heads = news.headlines_between(a.ticker, day - pd.Timedelta(days=3), day + pd.Timedelta(days=1))
    note = write_note(an.facts, heads, use_llm=not a.no_llm)
    path = write_report(
        a.ticker, an.facts, note, an.backtests, an.flagged, an.event_results, an.flags
    )
    print(f"Report written: {path}  (note by {note.source}, status DRAFT)")


def cmd_backtest(a: argparse.Namespace) -> None:
    from .pipeline import analyse

    an = analyse(a.ticker, a.benchmark, a.start, a.offline)
    cols = [
        "days",
        "exceptions",
        "expected",
        "kupiec_p",
        "christoffersen_p",
        "basel_zone",
        "verdict",
    ]
    with pd.option_context(
        "display.width", 160, "display.max_columns", None, "display.float_format", "{:.3f}".format
    ):
        print(an.backtests[cols])


def cmd_flags(a: argparse.Namespace) -> None:
    from .pipeline import analyse

    an = analyse(a.ticker, a.benchmark, a.start, a.offline)
    cols = ["return", "market_return", "abnormal_return", "var", "reasons", "event"]
    with pd.option_context(
        "display.width",
        160,
        "display.max_columns",
        None,
        "display.max_colwidth",
        60,
        "display.float_format",
        "{:+.3f}".format,
    ):
        print(an.flagged[cols].tail(a.last))


def cmd_events(a: argparse.Namespace) -> None:
    from .pipeline import analyse

    an = analyse(a.ticker, a.benchmark, a.start, a.offline)
    if an.event_results.empty:
        print("No events in data/events.csv with enough price history.")
        return
    cols = ["date", "label", "beta", "day0_return", "day0_abnormal", "car", "t_stat", "p_value"]
    with pd.option_context(
        "display.width", 160, "display.max_colwidth", 45, "display.float_format", "{:.3f}".format
    ):
        print(an.event_results[cols].to_string(index=False))


def cmd_compare(a: argparse.Namespace) -> None:
    from .compare import MEASURES, SORT_KEYS, compare, comparison_table
    from .report import write_comparison

    try:
        facts = compare(a.tickers, a.benchmark, a.start, a.offline, a.by)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"mrm compare: {e}") from None
    day = next(iter(facts.values()))["asof_date"].render()
    print(f"Risk comparison for {day}, benchmark {a.benchmark.upper()}")
    print(f"Riskiest first, by: {MEASURES[SORT_KEYS[a.by]]}\n")
    print(comparison_table(facts).to_string())
    path = write_comparison(facts, a.benchmark.upper(), MEASURES[SORT_KEYS[a.by]])
    print(f"\nReport written: {path}")


def cmd_news(a: argparse.Namespace) -> None:
    from . import news

    heads = news.fetch_headlines(a.ticker)
    new = news.store_headlines(a.ticker, heads)
    for h in heads:
        print(f"{h['time']}  {h['title']}  ({h['provider']})")
    print(f"\n{new} new headline(s) saved to data/news/{a.ticker.upper()}.jsonl")


def cmd_watch(a: argparse.Namespace) -> None:
    from . import watch
    from .pipeline import analyse

    an = analyse(a.ticker, a.benchmark, a.start, a.offline)
    prev_close = float(an.prices.close[a.ticker].dropna().iloc[-1])
    from .var import next_day_historical_var

    var_next = next_day_historical_var(an.returns, 0.99)
    watch.run(a.ticker, prev_close, var_next, a.interval, a.once)


def cmd_approve(a: argparse.Namespace) -> None:
    from .report import approve

    path = Path(a.report)
    if not path.exists():
        path = Path("reports") / a.report
    approve(path, a.by, a.comment)
    print(f"Approved {path.name} by {a.by}. Logged in reports/approvals.jsonl")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mrm", description="Market-risk monitor")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="full daily run: VaR, backtest, flags, events, AI note, report")
    _common(p)
    p.add_argument("--no-llm", action="store_true", help="use the template note instead of Claude")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("backtest", help="backtest table for every VaR model")
    _common(p)
    p.set_defaults(func=cmd_backtest)

    p = sub.add_parser("flags", help="recent unusual days and the reasons")
    _common(p)
    p.add_argument("--last", type=int, default=20)
    p.set_defaults(func=cmd_flags)

    p = sub.add_parser("events", help="event study for every row in data/events.csv")
    _common(p)
    p.set_defaults(func=cmd_events)

    p = sub.add_parser("compare", help="compare the risk of two or more stocks side by side")
    p.add_argument("tickers", type=ticker, nargs="+", help="for example: NVDA AMD")
    _history(p)
    p.add_argument(
        "--by",
        choices=["es", "var", "ewma", "vol", "beta", "drawdown"],
        default="es",
        help="measure to sort by, riskiest first (default: Expected Shortfall)",
    )
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("news", help="fetch and store the latest headlines")
    p.add_argument("--ticker", type=ticker, default="NVDA")
    p.set_defaults(func=cmd_news)

    p = sub.add_parser("watch", help="poll intraday price and headlines vs today's VaR")
    _common(p)
    p.add_argument("--interval", type=int, default=300, help="seconds between checks")
    p.add_argument("--once", action="store_true", help="check once and exit")
    p.set_defaults(func=cmd_watch)

    p = sub.add_parser("approve", help="human sign-off on a DRAFT report")
    p.add_argument("report", help="report file name or path")
    p.add_argument("--by", required=True, help="who is approving")
    p.add_argument("--comment", default="")
    p.set_defaults(func=cmd_approve)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
