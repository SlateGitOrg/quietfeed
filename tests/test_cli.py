import re

import pytest
from typer.testing import CliRunner

from quietfeed.cli import app

runner = CliRunner()


def clean(text: str) -> str:
    text = re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", text)
    return "\n".join(" ".join(line.split()) for line in text.splitlines())


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    path = tmp_path_factory.mktemp("qf") / "data"
    assert runner.invoke(app, ["generate", "--out", str(path), "--sample-day", "2"]).exit_code == 0
    assert runner.invoke(app, ["fit", "--data", str(path)]).exit_code == 0
    return path


def test_generate_reports_and_writes_files(workdir):
    names = {p.name for p in workdir.iterdir()}
    assert {"data.npz", "meta.json", "holidays.yaml", "baseline.json", "sample.csv"} <= names
    assert (workdir / "sample.csv").read_text().splitlines()[1].startswith("288,")


def test_delays_table_shows_the_gap_marker(workdir):
    result = runner.invoke(app, ["delays", "-d", str(workdir), "-s", "fw-03", "-s", "badge-07"])
    assert result.exit_code == 0
    lines = clean(result.output).splitlines()
    assert lines[0] == "source business hours median worst case worst start"
    assert lines[1].startswith("fw-03 5 min 5 min 5 min")
    assert lines[2].endswith("Fri 18:00 gap>24h")


def test_delays_rejects_unknown_source(workdir):
    result = runner.invoke(app, ["delays", "-d", str(workdir), "-s", "nope-01"])
    assert result.exit_code != 0


def test_scan_writes_identical_jsonl_twice(workdir):
    first = runner.invoke(app, ["scan", "-d", str(workdir)])
    body = (workdir / "alerts.jsonl").read_bytes()
    second = runner.invoke(app, ["scan", "-d", str(workdir)])
    assert clean(first.output).startswith("8 alerts")
    assert first.output == second.output
    assert (workdir / "alerts.jsonl").read_bytes() == body


def test_scan_without_calendar_adds_holiday_alerts(workdir, tmp_path):
    out = tmp_path / "plain.jsonl"
    result = runner.invoke(app, ["scan", "-d", str(workdir), "--no-calendar", "--out", str(out)])
    assert result.exit_code == 0
    assert int(clean(result.output).split()[0]) > 8


def test_evaluate_table(workdir):
    result = runner.invoke(app, ["evaluate", "-d", str(workdir)])
    assert result.exit_code == 0
    text = clean(result.output)
    assert "quietfeed flat 1 h flat 24 h" in text
    assert "6. dc-02 clock 2 h behind 120 min missed missed" in text
    assert "false alerts (total) 0 618 0" in text
