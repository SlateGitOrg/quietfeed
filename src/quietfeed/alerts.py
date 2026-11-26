"""Alert lifecycle: one open alert per (source, type), closed on sustained recovery."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass, field

from .timeline import timestamp

RECOVERY_BUCKETS = 3


@dataclass
class Alert:
    """`opened` and `closed` are bucket indices: the time at the END of the deciding bucket."""

    source: str
    type: str
    opened: int
    closed: int | None = None
    detail: dict = field(default_factory=dict)


class AlertTracker:
    """State machine for one (source, type) stream.

    `step` is called once per time unit with whether the detector fires, whether the unit
    counts as recovered, and an info dict. An alert opens on the first fire while none is
    open (and not within `refractory` units of the last close, which lets a sliding window
    flush). It closes after `needed` consecutive recovered units.
    """

    def __init__(
        self,
        source: str,
        type_: str,
        needed: int = RECOVERY_BUCKETS,
        summarise: Callable[[list[dict]], dict] | None = None,
        refractory: int = 0,
    ) -> None:
        self.source = source
        self.type = type_
        self.needed = needed
        self.refractory = refractory
        self._summarise = summarise or (lambda infos: {})
        self._open: Alert | None = None
        self._infos: list[dict] = []
        self._ok_run = 0
        self._quiet_until = 0
        self._done: list[Alert] = []

    def step(self, end: int, fire: bool, ok: bool, info: dict | None = None) -> None:
        alert = self._open
        if alert is None:
            if fire and end >= self._quiet_until:
                self._open = Alert(self.source, self.type, end)
                self._infos = [info or {}]
                self._ok_run = 0
            return
        if fire:
            self._infos.append(info or {})
        self._ok_run = self._ok_run + 1 if ok else 0
        if self._ok_run >= self.needed:
            alert.closed = end
            alert.detail = self._summarise(self._infos)
            self._done.append(alert)
            self._open = None
            self._quiet_until = end + self.refractory

    def finish(self) -> list[Alert]:
        """Alerts so far; one still open is returned with closed=None."""
        out = list(self._done)
        if self._open is not None:
            self._open.detail = self._summarise(self._infos)
            out.append(self._open)
        return out


def sort_alerts(alerts: list[Alert]) -> list[Alert]:
    """Total order: (opened, source, type, closed)."""
    return sorted(
        alerts, key=lambda a: (a.opened, a.source, a.type, -1 if a.closed is None else a.closed)
    )


def to_jsonl(alerts: list[Alert], start_date: dt.date) -> str:
    lines = []
    for a in sort_alerts(alerts):
        record = {
            "source": a.source,
            "type": a.type,
            "opened": timestamp(start_date, a.opened),
            "opened_bucket": a.opened,
            "closed": None if a.closed is None else timestamp(start_date, a.closed),
            "closed_bucket": a.closed,
            "detail": a.detail,
        }
        lines.append(json.dumps(record, sort_keys=True, separators=(",", ":")))
    return "".join(line + "\n" for line in lines)
