"""Match alerts to injected incidents; report detection delay and false alerts."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable
from dataclasses import dataclass

from .alerts import Alert
from .baseline import Baseline
from .compare import flat_silence
from .gen import Dataset, Incident
from .scan import run_scan
from .timeline import BUCKET_MINUTES, BUCKETS_PER_HOUR, BUCKETS_PER_WEEK

GRACE_BUCKETS = BUCKETS_PER_HOUR  # an alert may open this long after an incident ends
METHODS = ("quietfeed", "flat-1h", "flat-24h")

_PRIMARY = {"outage": "silence", "collector-down": "partial", "clock-skew": "skew"}
_ACCEPTED = {
    "outage": {"silence", "partial"},
    "collector-down": {"partial"},
    "clock-skew": {"skew"},
}


@dataclass
class Evaluation:
    incidents: list[Incident]
    delays: dict[str, dict[int, int | None]]  # method -> incident id -> buckets (None = missed)
    false_alerts: dict[str, list[Alert]]
    source_weeks: int

    def false_count(self, method: str) -> int:
        return len(self.false_alerts[method])

    def false_by_type(self, method: str) -> dict[str, int]:
        out: dict[str, int] = {}
        for a in self.false_alerts[method]:
            out[a.type] = out.get(a.type, 0) + 1
        return dict(sorted(out.items()))


def _matches(alert: Alert, inc: Incident, total: int) -> bool:
    end = total if inc.end is None else inc.end + GRACE_BUCKETS
    return (
        alert.source == inc.source
        and alert.type in _ACCEPTED[inc.kind]
        and inc.start < alert.opened <= end
    )


def match_alerts(
    alerts: list[Alert], incidents: list[Incident], total: int
) -> tuple[dict[int, int | None], list[Alert]]:
    """Detection delay (buckets) per incident from the first alert of its primary type, and
    the alerts that match no incident.
    """
    delays: dict[int, int | None] = {inc.id: None for inc in incidents}
    false: list[Alert] = []
    for a in alerts:
        hit = [inc for inc in incidents if _matches(a, inc, total)]
        if not hit:
            false.append(a)
            continue
        inc = hit[0]
        if a.type == _PRIMARY[inc.kind]:
            delay = a.opened - inc.start
            if delays[inc.id] is None or delay < delays[inc.id]:
                delays[inc.id] = delay
    return delays, false


def evaluate(
    ds: Dataset,
    baseline: Baseline,
    holidays: Iterable[dt.date] = (),
    start_bucket: int | None = None,
) -> Evaluation:
    start = baseline.train_buckets if start_bucket is None else start_bucket
    total = ds.counts.shape[1]
    streams = {
        "quietfeed": run_scan(ds, baseline, holidays, start),
        "flat-1h": flat_silence(ds, "flat-1h", start),
        "flat-24h": flat_silence(ds, "flat-24h", start),
    }
    delays, false = {}, {}
    for method, alerts in streams.items():
        delays[method], false[method] = match_alerts(alerts, ds.incidents, total)
    weeks = max(1, round((total - start) / BUCKETS_PER_WEEK))
    return Evaluation(ds.incidents, delays, false, len(ds.names) * weeks)


def _fmt(buckets: int | None) -> str:
    if buckets is None:
        return "missed"
    return f"{buckets * BUCKET_MINUTES} min"


def render(ev: Evaluation) -> str:
    header = ("", "quietfeed", "flat 1 h", "flat 24 h")
    rows = [header]
    for inc in ev.incidents:
        rows.append(
            (f"{inc.id}. {inc.label}",) + tuple(_fmt(ev.delays[m][inc.id]) for m in METHODS)
        )
    rows.append(("false alerts (total)",) + tuple(str(ev.false_count(m)) for m in METHODS))
    rows.append(
        ("false alerts per source-week",)
        + tuple(f"{ev.false_count(m) / ev.source_weeks:.3f}" for m in METHODS)
    )
    widths = [max(len(r[c]) for r in rows) for c in range(4)]
    lines = []
    for r in rows:
        lines.append(
            "  ".join([r[0].ljust(widths[0])] + [r[c].rjust(widths[c]) for c in range(1, 4)])
        )
    return "\n".join(lines)
