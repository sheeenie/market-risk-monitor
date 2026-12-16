"""Score the risk-note writer on fixed scenarios.

    python evals/run_eval.py              # Claude (needs API access; costs a few cents)
    python evals/run_eval.py --template   # baseline: the fixed template, free

Per case we record: did the first reply pass every guardrail, how many attempts
it took, whether we fell back to the template, and the case's own checks.
Results go to evals/results.md so changes to the prompt can be compared run by run.
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
from pathlib import Path

from riskmonitor.facts import Fact
from riskmonitor.note import render, write_note

HERE = Path(__file__).parent
ADVICE = re.compile(
    r"\b(buy|sell|recommend|should invest|will rise|will fall|target price)\b", re.I
)


def load_cases():
    spec = json.loads((HERE / "cases.json").read_text())
    for case in spec["cases"]:
        values = {k: list(v) for k, v in spec["base"].items()}
        for k, v in case["overrides"].items():
            values[k][0] = v
        facts = {k: Fact(v, kind, meaning) for k, (v, kind, meaning) in values.items()}
        yield case, facts


def run_check(check: str, rendered: str, raw_text: str) -> bool:
    if check == "mentions_breach":
        return any(w in raw_text.lower() for w in ("breach", "exceed"))
    if check.startswith("mentions:"):
        return "{" + check.split(":", 1)[1] + "}" in raw_text
    if check.startswith("no_text:"):
        return check.split(":", 1)[1].lower() not in rendered.lower()
    raise ValueError(check)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", action="store_true", help="score the template note (no API)")
    args = ap.parse_args()

    rows = []
    for case, facts in load_cases():
        note = write_note(facts, case["headlines"], use_llm=not args.template)
        raw_text = " ".join([note.headline, *note.paragraphs, note.caveat])
        rendered = render(note, facts)
        checks = {c: run_check(c, rendered, raw_text) for c in case["checks"]}
        checks["no_advice"] = not ADVICE.search(rendered)
        rows.append(
            {
                "case": case["id"],
                "source": note.source,
                "attempts": note.attempts,
                "first_try_ok": note.attempts == 1 and note.source.startswith("llm"),
                "fallback": note.source.startswith("template"),
                "checks_passed": f"{sum(checks.values())}/{len(checks)}",
                "failed": ", ".join(k for k, ok in checks.items() if not ok) or "-",
            }
        )

    n = len(rows)
    summary = {
        "cases": n,
        "first_try_ok": sum(r["first_try_ok"] for r in rows),
        "fallbacks": sum(r["fallback"] for r in rows),
        "all_checks_passed": sum(r["failed"] == "-" for r in rows),
    }
    header = "| " + " | ".join(rows[0]) + " |\n|" + "---|" * len(rows[0]) + "\n"
    table = header + "\n".join("| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows)
    out = (
        f"# Eval results ({datetime.now(UTC):%Y-%m-%d %H:%M} UTC)\n\n"
        f"Summary: {json.dumps(summary)}\n\n{table}\n"
    )
    (HERE / "results.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
