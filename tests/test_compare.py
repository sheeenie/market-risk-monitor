import numpy as np
import pandas as pd
import pytest

from riskmonitor.cli import main
from riskmonitor.compare import MEASURES, SORT_KEYS, compare, comparison_table, riskiest
from riskmonitor.data import Prices
from riskmonitor.facts import Fact


@pytest.fixture
def two_stocks() -> dict[str, Prices]:
    """WILD makes exactly twice CALM's move every day, so it must be riskier on everything."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2022-01-03", periods=600)
    m = rng.normal(0, 0.01, len(idx))
    calm = m + rng.normal(0, 0.005, len(idx))

    def prices(name: str, r: np.ndarray) -> Prices:
        close = pd.DataFrame(
            {name: 100 * np.cumprod(1 + r), "MKT": 100 * np.cumprod(1 + m)}, index=idx
        )
        return Prices(close=close, volume=pd.DataFrame(1e6, index=idx, columns=close.columns))

    return {"CALM": prices("CALM", calm), "WILD": prices("WILD", 2 * calm)}


def test_riskier_stock_comes_first_with_double_the_risk(two_stocks):
    facts = compare(["CALM", "WILD"], "MKT", prices=two_stocks)
    assert list(facts) == ["WILD", "CALM"]
    for name in ("es_99_hist", "var_99_hist", "var_99_ewma", "beta"):
        assert facts["WILD"][name].value == pytest.approx(2 * facts["CALM"][name].value)
    assert (comparison_table(facts)["riskiest"].iloc[: len(MEASURES)] == "WILD").all()


def test_all_stocks_are_judged_on_the_same_day(two_stocks):
    """If one stock is missing the latest days, the other must not use them either."""
    p = two_stocks["CALM"]
    two_stocks["CALM"] = Prices(close=p.close.iloc[:-5], volume=p.volume.iloc[:-5])
    facts = compare(["WILD", "CALM"], "MKT", prices=two_stocks)
    assert {f["asof_date"].value for f in facts.values()} == {p.close.index[-6]}


def test_measures_can_disagree():
    def facts(es, beta):
        return {"es_99_hist": Fact(es, "pct", ""), "beta": Fact(beta, "num", "")}

    f = {"A": facts(0.10, 1.0), "B": facts(0.05, 2.0)}
    assert riskiest(f, "es_99_hist") == "A"
    assert riskiest(f, "beta") == "B"
    assert set(SORT_KEYS.values()) == set(MEASURES)


def test_near_equal_values_are_a_tie_and_drawdown_uses_its_size():
    f = {
        "A": {"v": Fact(0.1555, "pct", ""), "drawdown": Fact(-0.40, "pct_signed", "")},
        "B": {"v": Fact(0.1553, "pct", ""), "drawdown": Fact(-0.20, "pct_signed", "")},
    }
    assert riskiest(f, "v") == "tie: A, B"
    assert riskiest(f, "drawdown") == "A"  # -40% is the deeper fall


def test_bad_input_gives_a_clear_error(two_stocks):
    with pytest.raises(ValueError, match="at least two"):
        compare(["CALM", "calm"], "MKT", prices=two_stocks)
    with pytest.raises(ValueError, match="benchmark"):
        compare(["CALM", "MKT"], "MKT", prices=two_stocks)
    short = two_stocks["CALM"]
    two_stocks["CALM"] = Prices(close=short.close.iloc[:100], volume=short.volume.iloc[:100])
    with pytest.raises(ValueError, match="100 days"):
        compare(["CALM", "WILD"], "MKT", prices=two_stocks)


def test_command_prints_and_saves_the_table(two_stocks, monkeypatch, capsys, tmp_path):
    monkeypatch.chdir(tmp_path)  # reports/ is created here, not in the project
    monkeypatch.setattr("riskmonitor.compare.load_prices", lambda t, **kw: two_stocks[t[0]])
    main(["compare", "calm", "wild", "--benchmark", "mkt", "--by", "beta"])
    out = capsys.readouterr().out
    assert "Beta to benchmark" in out
    assert out.index("WILD") < out.index("CALM")

    (report,) = (tmp_path / "reports").glob("compare_CALM-WILD_*.md")
    text = report.read_text()
    assert "| measure | WILD | CALM | riskiest |" in text
    assert report.with_suffix(".png").exists() and report.with_suffix(".png").name in text
