"""Reader for TriKinetics DAM2 monitor files.

A DAM2 monitor file is a tab-separated text file without header, one row per
minute. Columns (0-based):

    0  row counter (restarts when the monitor restarts; NOT used)
    1  date, e.g. ``26 Mar 24`` (English month abbreviations)
    2  time, ``HH:MM:SS``
    3  monitor status (1 = valid data; anything else = no valid data)
    4  unused
    5  monitor number
    6  unused
    7  reading type (e.g. ``Ct``)
    8  unused
    9  light sensor (0/1)
    10-41  activity counts for channels 1-32

Conventions used throughout the package
---------------------------------------
* Rows whose status is not 1 (e.g. 51 = monitor not responding, 24 = restart)
  are **missing data** (NaN), never zero activity.
* Minutes that are absent from the file are also missing data. Every monitor
  is placed on a complete 1-minute grid so that gaps are explicit.
* Timestamps are floored to the minute (a few rows carry odd seconds such as
  ``21:30:54``). If two rows fall in the same minute, the first one is kept.
* Month names are parsed with our own table, so the reader does not depend on
  the operating-system language (important for Spanish-locale machines).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

N_CHANNELS = 32
VALID_STATUS = 1

COL_DATE, COL_TIME, COL_STATUS, COL_MONITOR, COL_LIGHT = 1, 2, 3, 5, 9
COL_FIRST_CHANNEL = 10
N_COLUMNS = COL_FIRST_CHANNEL + N_CHANNELS  # 42

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
        start=1,
    )
}


def animal_id(monitor: int, channel: int) -> str:
    """Return the canonical animal label, e.g. monitor 82, channel 3 -> ``M082C03``."""
    return f"M{monitor:03d}C{channel:02d}"


def _parse_dates(strings: pd.Series) -> np.ndarray:
    codes, uniques = pd.factorize(strings)
    days = np.empty(len(uniques), dtype="datetime64[s]")
    for i, s in enumerate(uniques):
        parts = str(s).strip().split()
        try:
            day, mon, year = parts
            month = _MONTHS[mon[:3].lower()]
            year_i = int(year)
            year_i += 2000 if year_i < 100 else 0
            days[i] = np.datetime64(f"{year_i:04d}-{month:02d}-{int(day):02d}", "s")
        except (ValueError, KeyError) as exc:
            raise ValueError(f"Unrecognised date {s!r} (expected e.g. '26 Mar 24')") from exc
    return days[codes]


def _parse_times(strings: pd.Series) -> np.ndarray:
    codes, uniques = pd.factorize(strings)
    secs = np.empty(len(uniques), dtype="timedelta64[s]")
    for i, s in enumerate(uniques):
        try:
            h, m, sec = (int(x) for x in str(s).strip().split(":"))
        except ValueError as exc:
            raise ValueError(f"Unrecognised time {s!r} (expected HH:MM:SS)") from exc
        secs[i] = np.timedelta64(h * 3600 + m * 60 + sec, "s")
    return secs[codes]


@dataclass
class MonitorData:
    """One DAM monitor on a complete 1-minute grid.

    Attributes
    ----------
    monitor_id: monitor number as recorded in the file.
    path: source file.
    counts: DataFrame (index = minute timestamps, columns = channels 1..32),
        float32, NaN wherever the data are not valid.
    light: Series of the light-sensor column (1/0), NaN where data are not valid.
    status: Series of raw status codes; 0 marks minutes absent from the file.
    """

    monitor_id: int
    path: str
    counts: pd.DataFrame
    light: pd.Series
    status: pd.Series

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.counts.index

    @property
    def row_valid(self) -> pd.Series:
        return self.status == VALID_STATUS

    @property
    def valid_span(self) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        """First and last minute with valid data (None if there is none)."""
        valid = self.row_valid.to_numpy()
        if not valid.any():
            return None
        pos = np.flatnonzero(valid)
        return self.index[pos[0]], self.index[pos[-1]]

    @property
    def n_valid_minutes(self) -> int:
        return int(self.row_valid.sum())

    @property
    def missing_fraction(self) -> float:
        return 1.0 - self.n_valid_minutes / len(self.index)

    def missing_runs(self, min_minutes: int = 1) -> pd.DataFrame:
        """Runs of consecutive missing minutes: start, end, minutes, statuses."""
        invalid = (~self.row_valid).to_numpy()
        padded = np.concatenate([[False], invalid, [False]])
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        starts, ends = edges[0::2], edges[1::2]  # [start, end)
        rows = []
        for s, e in zip(starts, ends):
            if e - s >= min_minutes:
                codes = sorted(set(int(c) for c in self.status.to_numpy()[s:e]))
                rows.append((self.index[s], self.index[e - 1], int(e - s), codes))
        return pd.DataFrame(rows, columns=["start", "end", "minutes", "status_codes"])

    def channel_summary(self) -> pd.DataFrame:
        """Per-channel totals over the valid minutes (useful to spot empty channels)."""
        valid = self.counts[self.row_valid]
        total = valid.sum(axis=0)
        active = (valid > 0).mean(axis=0) * 100
        return pd.DataFrame(
            {
                "animal_id": [animal_id(self.monitor_id, c) for c in self.counts.columns],
                "total_counts": total.to_numpy(),
                "pct_active_minutes": active.to_numpy().round(2),
                "empty": (total == 0).to_numpy(),
            },
            index=pd.Index(self.counts.columns, name="channel"),
        )


def load_dam_file(path: str | Path) -> MonitorData:
    """Read one DAM2 monitor file. Raises ``ValueError`` with a clear message if the
    file does not look like a 1-minute DAM2 file."""
    path = Path(path)
    try:
        raw = pd.read_csv(
            path,
            sep="\t",
            header=None,
            usecols=range(N_COLUMNS),
            dtype={COL_DATE: str, COL_TIME: str},
        )
    except ValueError as exc:
        raise ValueError(
            f"{path.name}: could not read as a DAM2 file with {N_COLUMNS} tab-separated columns ({exc})"
        ) from exc
    if raw.empty:
        raise ValueError(f"{path.name}: file is empty")

    stamps = pd.DatetimeIndex(_parse_dates(raw[COL_DATE]) + _parse_times(raw[COL_TIME])).floor("min")
    status = pd.to_numeric(raw[COL_STATUS], errors="raise").to_numpy()
    light = pd.to_numeric(raw[COL_LIGHT], errors="raise").to_numpy(dtype="float32")
    counts = raw.iloc[:, COL_FIRST_CHANNEL:N_COLUMNS].to_numpy(dtype="float32")

    monitor_values = raw[COL_MONITOR]
    monitor_id = int(monitor_values.mode().iloc[0])

    # Order, de-duplicate within a minute, and check the bin size.
    order = np.argsort(stamps.values, kind="stable")
    stamps, status, light, counts = stamps[order], status[order], light[order], counts[order]
    keep = ~stamps.duplicated(keep="first")
    stamps, status, light, counts = stamps[keep], status[keep], light[keep], counts[keep]
    step = np.median(np.diff(stamps.values).astype("timedelta64[s]").astype(float)) if len(stamps) > 1 else 60
    if step != 60:
        raise ValueError(
            f"{path.name}: median sampling interval is {step:.0f} s; only 1-minute bins are supported for now"
        )

    bad = status != VALID_STATUS
    counts[bad] = np.nan
    light[bad] = np.nan

    grid = pd.date_range(stamps[0], stamps[-1], freq="min")
    channels = list(range(1, N_CHANNELS + 1))
    counts_df = pd.DataFrame(counts, index=stamps, columns=channels).reindex(grid)
    counts_df.index.name = "time"
    light_s = pd.Series(light, index=stamps, name="light").reindex(grid)
    status_s = pd.Series(status, index=stamps, name="status").reindex(grid).fillna(0).astype("int16")
    return MonitorData(monitor_id, str(path), counts_df, light_s, status_s)
