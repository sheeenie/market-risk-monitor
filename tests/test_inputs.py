import argparse

import pytest

from riskmonitor.cli import main
from riskmonitor.inputs import start_date, ticker


def test_accepts_real_tickers():
    for name in ["NVDA", "BRK-B", "0700.HK", "^GSPC", "EURUSD=X"]:
        assert ticker(name) == name
    assert ticker("nvda") == "NVDA"


def test_rejects_unsafe_tickers():
    for name in ["../../x", "/tmp/x", "a/b", "a\\b", "..", "", "NVDA\n", "A" * 16]:
        with pytest.raises(argparse.ArgumentTypeError):
            ticker(name)


def test_start_must_be_a_date():
    assert start_date("2022-01-01") == "2022-01-01"
    for text in ["../../x", "2022-13-01", "yesterday"]:
        with pytest.raises(argparse.ArgumentTypeError):
            start_date(text)


@pytest.mark.parametrize(
    "args",
    [
        ["run", "--ticker", "../../x"],
        ["news", "--ticker", "../../x"],
        ["compare", "NVDA", "../../x"],
        ["run", "--benchmark", "../../x"],
        ["run", "--start", "../../x"],
    ],
)
def test_commands_stop_before_doing_anything(args, capsys):
    with pytest.raises(SystemExit) as stop:
        main(args)
    assert stop.value.code == 2
    assert "is not a valid" in capsys.readouterr().err
