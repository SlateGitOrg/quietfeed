"""Command line: generate, fit, delays, scan, evaluate."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Annotated

import typer

from . import gen
from .alerts import to_jsonl
from .baseline import Baseline
from .baseline import fit as fit_baseline
from .evaluate import evaluate as run_evaluation
from .evaluate import render
from .scan import run_scan
from .silence import DEFAULT_ALPHA, delay_report, render_delays
from .timeline import EVAL_START_DAY, day_start, load_holidays

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    rich_markup_mode=None,
    pretty_exceptions_enable=False,
    help="Log-source silence detection with per-feed delays from an hour-of-week baseline.",
)

DataDir = Annotated[Path, typer.Option("--data", "-d", help="Dataset directory.")]
CalendarOpt = Annotated[
    Path | None,
    typer.Option("--calendar", help="Holiday YAML (default: <data>/holidays.yaml if present)."),
]
NoCalendar = Annotated[bool, typer.Option("--no-calendar", help="Ignore the holiday calendar.")]


def _holidays(data: Path, calendar: Path | None, no_calendar: bool) -> frozenset[dt.date]:
    if no_calendar:
        return frozenset()
    path = calendar or data / "holidays.yaml"
    return load_holidays(path) if path.exists() else frozenset()


def _baseline(data: Path, path: Path | None) -> Baseline:
    return Baseline.load(path or data / "baseline.json")


@app.command()
def generate(
    seed: Annotated[int, typer.Option(help="Generator seed.")] = 7,
    out: Annotated[Path, typer.Option(help="Output directory.")] = Path("data"),
    sample_day: Annotated[
        int | None, typer.Option(help="Also write this day's counts as sample.csv.")
    ] = None,
) -> None:
    """Write the synthetic 6-week dataset (counts, lag samples, incidents, holiday calendar)."""
    ds = gen.generate(seed)
    gen.save(ds, out)
    if sample_day is not None:
        gen.write_sample_csv(ds, out / "sample.csv", sample_day)
    typer.echo(f"wrote {ds.counts.size} count cells for {len(ds.names)} sources to {out}")


@app.command()
def fit(
    data: DataDir = Path("data"),
    calendar: CalendarOpt = None,
    no_calendar: NoCalendar = False,
    out: Annotated[
        Path | None, typer.Option(help="Baseline JSON (default <data>/baseline.json).")
    ] = None,
) -> None:
    """Fit the hour-of-week negative-binomial baseline on weeks 1-4."""
    ds = gen.load(data)
    base = fit_baseline(ds, _holidays(data, calendar, no_calendar))
    target = out or data / "baseline.json"
    base.save(target)
    typer.echo(f"fitted {len(base.sources)} sources on {base.train_buckets} buckets -> {target}")


@app.command()
def delays(
    data: DataDir = Path("data"),
    baseline: Annotated[Path | None, typer.Option(help="Baseline JSON.")] = None,
    source: Annotated[
        list[str] | None, typer.Option("--source", "-s", help="Only these sources (repeatable).")
    ] = None,
    alpha: Annotated[float, typer.Option(help="Silence probability threshold.")] = DEFAULT_ALPHA,
) -> None:
    """Per-source detection delay for every start bucket of the week."""
    base = _baseline(data, baseline)
    names = source or sorted(base.sources)
    unknown = [n for n in names if n not in base.sources]
    if unknown:
        raise typer.BadParameter(f"unknown source(s): {', '.join(unknown)}")
    typer.echo(render_delays([delay_report(base.sources[n], alpha) for n in names]))


@app.command()
def scan(
    data: DataDir = Path("data"),
    baseline: Annotated[Path | None, typer.Option(help="Baseline JSON.")] = None,
    calendar: CalendarOpt = None,
    no_calendar: NoCalendar = False,
    from_day: Annotated[int, typer.Option(help="First day to scan (1-based).")] = EVAL_START_DAY,
    alpha: Annotated[float, typer.Option(help="Silence probability threshold.")] = DEFAULT_ALPHA,
    out: Annotated[
        Path | None, typer.Option(help="JSONL output (default <data>/alerts.jsonl).")
    ] = None,
) -> None:
    """Scan the data from --from-day and write the alert lifecycle as JSONL."""
    ds = gen.load(data)
    alerts = run_scan(
        ds,
        _baseline(data, baseline),
        _holidays(data, calendar, no_calendar),
        day_start(from_day),
        alpha,
    )
    target = out or data / "alerts.jsonl"
    target.write_text(to_jsonl(alerts, ds.start_date), encoding="utf-8")
    typer.echo(f"{len(alerts)} alerts -> {target}")


@app.command()
def evaluate(
    data: DataDir = Path("data"),
    baseline: Annotated[Path | None, typer.Option(help="Baseline JSON.")] = None,
    calendar: CalendarOpt = None,
    no_calendar: NoCalendar = False,
) -> None:
    """Compare quietfeed with flat 1 h and 24 h rules on the evaluation weeks."""
    ds = gen.load(data)
    ev = run_evaluation(
        ds,
        _baseline(data, baseline),
        _holidays(data, calendar, no_calendar),
        day_start(EVAL_START_DAY),
    )
    typer.echo(render(ev))
