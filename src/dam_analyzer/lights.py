"""Light schedule (lights-on / lights-off clock times) and ZT conversion."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import time as dtime
from typing import Iterable

import numpy as np
import pandas as pd

from .dam_io import MonitorData

MINUTES_PER_DAY = 24 * 60


def _minute_of_day(t: dtime) -> int:
    return t.hour * 60 + t.minute


@dataclass(frozen=True)
class LightSchedule:
    """Daily light cycle given as clock times (24 h cycle).

    ZT0 is lights-on. Photoperiods other than 12:12 (e.g. 14:10) are supported.
    """

    lights_on: dtime
    lights_off: dtime

    def __post_init__(self) -> None:
        if self.photoperiod_minutes <= 0:
            raise ValueError("lights_on and lights_off must be different times")

    @property
    def photoperiod_minutes(self) -> int:
        return (_minute_of_day(self.lights_off) - _minute_of_day(self.lights_on)) % MINUTES_PER_DAY

    @property
    def label(self) -> str:
        light_h = self.photoperiod_minutes / 60
        dark_h = 24 - light_h
        fmt = lambda h: f"{h:.1f}".rstrip("0").rstrip(".")
        return f"LD {fmt(light_h)}:{fmt(dark_h)}"

    def zt_hours(self, index: pd.DatetimeIndex) -> np.ndarray:
        """Zeitgeber time in hours (0 <= ZT < 24) for each timestamp."""
        mod = index.hour * 60 + index.minute - _minute_of_day(self.lights_on)
        return (np.asarray(mod) % MINUTES_PER_DAY) / 60.0


def _transition_minutes(monitor: MonitorData, to_value: int) -> list[int]:
    """Minute-of-day of every light-sensor transition to ``to_value`` (1 = on, 0 = off),
    using only consecutive valid minutes."""
    light = monitor.light.to_numpy()
    prev, nxt = light[:-1], light[1:]
    hit = (prev == 1 - to_value) & (nxt == to_value)  # NaN comparisons are False
    when = monitor.index[1:][hit]
    return list(when.hour * 60 + when.minute)


def infer_light_schedule(monitors: Iterable[MonitorData]) -> LightSchedule | None:
    """Propose a schedule from the light-sensor column: the most frequent clock time of
    the off->on and on->off transitions. Returns None if no transitions are found."""
    ons: list[int] = []
    offs: list[int] = []
    for m in monitors:
        ons += _transition_minutes(m, 1)
        offs += _transition_minutes(m, 0)
    if not ons or not offs:
        return None
    on = Counter(ons).most_common(1)[0][0]
    off = Counter(offs).most_common(1)[0][0]
    return LightSchedule(dtime(on // 60, on % 60), dtime(off // 60, off % 60))
