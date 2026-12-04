"""Synthetic DAM2 files for tests (the real experiment files are not stored in the repo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def write_dam(path, monitor=7, start="2024-03-26 11:14", minutes=3 * 1440, lights=(9, 21),
              bad=(), odd_seconds=(), drop=(), counts=None, seed=0):
    """Write a synthetic DAM2 file.

    bad: (start_row, end_row) ranges written with status 51 and zero counts.
    odd_seconds: row numbers whose timestamp gets ':37' seconds.
    drop: row numbers omitted from the file (monitor did not write them).
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=minutes, freq="min")
    if counts is None:
        counts = rng.poisson(2, size=(minutes, 32))
    lines = []
    for i, ts in enumerate(idx):
        if i in set(drop):
            continue
        status = 1
        row_counts = counts[i]
        for a, b in bad:
            if a <= i < b:
                status, row_counts = 51, np.zeros(32, dtype=int)
        light = int(lights[0] <= ts.hour < lights[1])
        if status != 1:
            light = 0
        sec = 37 if i in set(odd_seconds) else 0
        date = f"{ts.day:02d} {MONTHS[ts.month - 1]} {ts.year % 100:02d}"
        fields = [i + 1, date, f"{ts:%H:%M}:{sec:02d}", status, 0, monitor, 0, "Ct", 0, light, *row_counts]
        lines.append("\t".join(str(f) for f in fields))
    path.write_text("\r\n".join(lines) + "\r\n")
    return path


@pytest.fixture
def make_dam(tmp_path):
    def _make(name="Monitor7.txt", **kw):
        return write_dam(tmp_path / name, **kw)
    return _make
