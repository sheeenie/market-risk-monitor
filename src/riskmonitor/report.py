"""Write the daily report (Markdown + chart) and handle human approval.

Human in the loop: every report is created with `status: DRAFT`. Nothing marks
it as reviewed except a person running `mrm approve <file> --by <name>`, which
records who approved it and when in reports/approvals.jsonl (an audit trail).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed (works in Docker and CI)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .compare import comparison_table  # noqa: E402
from .facts import Facts, facts_table  # noqa: E402
from .note import Note, render  # noqa: E402

REPORTS_DIR = Path("reports")


def plot_var(flags: pd.DataFrame, ticker: str, path: Path, days: int = 250) -> None:
    """Daily returns vs minus the 99% VaR, breaches in red."""
    d = flags.iloc[-days:]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(d.index, d["return"] * 100, width=1.0, color="#9aa5b1", label="daily return")
    ax.plot(d.index, -d["var"] * 100, color="#2f5b8f", lw=1.5, label="-VaR 99% (historical)")
    br = d[d["var_breach"]]
    ax.scatter(br.index, br["return"] * 100, color="#c0392b", zorder=3, s=18, label="VaR breach")
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("%")
    ax.set_title(f"{ticker}: daily returns vs 99% VaR, last {days} trading days")
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    """Small Markdown table without extra dependencies."""
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx.date()) if isinstance(idx, pd.Timestamp) else str(idx)]
        for v in row:
            if v is None or (isinstance(v, float) and pd.isna(v)):
                cells.append("–")
            else:
                cells.append(floatfmt.format(v) if isinstance(v, float) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    ticker: str,
    facts: Facts,
    note: Note,
    backtests: pd.DataFrame,
    flagged: pd.DataFrame,
    events: pd.DataFrame,
    flags: pd.DataFrame,
    reports_dir: Path = REPORTS_DIR,
) -> Path:
    day = facts["asof_date"].render()
    path = reports_dir / f"{ticker}_{day}.md"
    chart = reports_dir / f"{ticker}_{day}_var.png"
    plot_var(flags, ticker, chart)

    bt_cols = [
        "days",
        "exceptions",
        "expected",
        "kupiec_p",
        "christoffersen_p",
        "basel_zone",
        "verdict",
    ]
    recent = flagged.iloc[-15:][["return", "var", "return_z", "volume_z", "reasons", "event"]]
    md = f"""---
ticker: {ticker}
date: {day}
status: DRAFT
note_source: {note.source}
generated_at: {datetime.now(UTC).isoformat(timespec="seconds")}
---

# {ticker} market-risk note, {day}

> **DRAFT.** Numbers are computed by code; the wording was written by `{note.source}`.
> A person must review it and run `mrm approve {path.name} --by <name>`.

{render(note, facts)}

![VaR chart]({chart.name})

## VaR backtest (all models)

{_md_table(backtests[bt_cols])}

## Recently flagged days

`event` is filled when a day lines up with an entry in `data/events.csv`. Empty = unexplained so far.

{_md_table(recent)}

## Event study (data/events.csv)

{_md_table(events.set_index("date")[["label", "beta", "day0_return", "car", "t_stat", "p_value"]]) if not events.empty else "_No events with enough history._"}

## Appendix: every number in this note

{facts_table(facts)}
"""
    if note.errors:
        md += "\n## LLM check log\n\n" + "\n".join(f"- {e}" for e in note.errors) + "\n"
    path.write_text(md, encoding="utf-8")
    return path


def plot_comparison(facts: dict[str, Facts], path: Path) -> None:
    """VaR and Expected Shortfall side by side for each stock."""
    x = range(len(facts))
    fig, ax = plt.subplots(figsize=(10, 4))
    for shift, name, color, label in (
        (-0.2, "var_99_hist", "#2f5b8f", "99% VaR (historical)"),
        (0.2, "es_99_hist", "#c0392b", "99% Expected Shortfall"),
    ):
        heights = [f[name].value * 100 for f in facts.values()]
        bars = ax.bar([i + shift for i in x], heights, width=0.38, color=color, label=label)
        ax.bar_label(bars, fmt="%.1f", fontsize=8)
    ax.set_xticks(list(x), list(facts))
    ax.set_ylabel("loss, %")
    ax.set_title("How bad is a bad day? One-day loss estimates per stock")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_comparison(
    facts: dict[str, Facts], benchmark: str, sorted_by: str, reports_dir: Path = REPORTS_DIR
) -> Path:
    """Save the `mrm compare` table and a chart. Same stocks + same day = same file name."""
    day = next(iter(facts.values()))["asof_date"].render()
    path = reports_dir / f"compare_{'-'.join(sorted(facts))}_{day}.md"
    reports_dir.mkdir(parents=True, exist_ok=True)
    chart = path.with_suffix(".png")
    plot_comparison(facts, chart)
    table = comparison_table(facts).rename_axis("measure")
    md = f"""# Risk comparison, {day}

{len(facts)} stocks against the benchmark {benchmark}, riskiest first by: {sorted_by}.
Every number is computed by code from daily prices.

{_md_table(table)}

![VaR and Expected Shortfall per stock]({chart.name})

## How to read it

- **VaR**: a loss this size or worse is expected on about 1 trading day in 100.
- **Expected Shortfall**: the average loss on the days worse than the VaR.
- **Volatility**: how much the price swings, scaled to a year.
- **Beta**: how much the stock tends to move when the benchmark moves 1%.
- **Drawdown**: how far the price is below its highest close of the past year.
- **VaR breaches and Basel zone** judge the historical VaR model, not the stock.
- **riskiest** says "tie" when values are within 5% of the highest.

This describes past risk. It is not a forecast or investment advice.
"""
    path.write_text(md, encoding="utf-8")
    return path


def approve(report: Path, by: str, comment: str = "", reports_dir: Path = REPORTS_DIR) -> None:
    text = report.read_text(encoding="utf-8")
    if "status: DRAFT" not in text:
        raise ValueError(f"{report.name} is not a draft (already approved?)")
    now = datetime.now(UTC).isoformat(timespec="seconds")
    text = text.replace(
        "status: DRAFT", f"status: APPROVED\napproved_by: {by}\napproved_at: {now}", 1
    )
    text = text.replace("> **DRAFT.**", f"> **Approved by {by} at {now}.**", 1)
    report.write_text(text, encoding="utf-8")
    with (reports_dir / "approvals.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"report": report.name, "by": by, "at": now, "comment": comment}) + "\n")
