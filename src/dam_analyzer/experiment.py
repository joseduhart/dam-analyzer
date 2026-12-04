"""An experiment = several monitors + groups + light schedule + analysis window (+ blocks)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .dam_io import MonitorData, N_CHANNELS, animal_id, load_dam_file
from .groups import GroupSet, split_animal_id
from .lights import LightSchedule, _minute_of_day, infer_light_schedule

MAX_MONITORS = 8
DEFAULT_BLOCK = "Window"

Window = tuple[pd.Timestamp, pd.Timestamp]


@dataclass(frozen=True)
class Block:
    """A named analysis period ``[start, end)``. Each block is analysed independently
    (its own death detection, outliers and manual exclusions)."""

    name: str
    start: pd.Timestamp
    end: pd.Timestamp

    @property
    def window(self) -> Window:
        return (self.start, self.end)

    @property
    def days(self) -> float:
        return (self.end - self.start) / pd.Timedelta(days=1)


class Experiment:
    """Holds the loaded monitors and the user's choices.

    The analysis window is the half-open interval ``[start, end)`` on the 1-minute
    grid, with free start and end date-times chosen by the user. Optionally the user
    defines blocks (named periods with their own dates); when blocks exist, the analysis
    is done per block, otherwise the whole window is one block called "Window".
    """

    def __init__(self) -> None:
        self.monitors: dict[int, MonitorData] = {}
        self.groups = GroupSet()
        self.light: LightSchedule | None = None
        self.window: Window | None = None
        self.blocks: list[Block] = []
        self.excluded_manual: dict[str, set[str]] = {}  # block name -> animals excluded by the user
        self.qc: pd.DataFrame | None = None  # result of qc.run_qc_blocks (column "block")
        self.survival_excluded: set[str] = set()  # animals left out of the survival analysis

    # --- monitors ----------------------------------------------------------
    def add_monitor(self, path: str | Path) -> MonitorData:
        data = load_dam_file(path)
        if data.monitor_id in self.monitors:
            raise ValueError(f"Monitor {data.monitor_id} is already loaded ({Path(path).name})")
        if len(self.monitors) >= MAX_MONITORS:
            raise ValueError(f"At most {MAX_MONITORS} monitors can be loaded at once")
        self.monitors[data.monitor_id] = data
        return data

    def remove_monitor(self, monitor_id: int) -> None:
        self.monitors.pop(monitor_id, None)

    def common_valid_span(self) -> Window | None:
        """Interval in which every loaded monitor has valid data at its edges."""
        spans = [m.valid_span for m in self.monitors.values()]
        if not spans or any(s is None for s in spans):
            return None
        start = max(s[0] for s in spans)
        end = min(s[1] for s in spans) + pd.Timedelta(minutes=1)
        return (start, end) if start < end else None

    def full_span(self) -> Window | None:
        spans = [m.valid_span for m in self.monitors.values() if m.valid_span]
        if not spans:
            return None
        return min(s[0] for s in spans), max(s[1] for s in spans) + pd.Timedelta(minutes=1)

    def propose_light_schedule(self) -> LightSchedule | None:
        return infer_light_schedule(self.monitors.values())

    # --- window ------------------------------------------------------------
    def set_window(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        start, end = pd.Timestamp(start).floor("min"), pd.Timestamp(end).floor("min")
        if start >= end:
            raise ValueError("Window start must be before its end")
        self.window = (start, end)

    def _grid(self, window: Window | None = None) -> pd.DatetimeIndex:
        window = window or self.window
        if window is None:
            raise ValueError("No analysis window set")
        return pd.date_range(window[0], window[1], freq="min", inclusive="left")

    # --- blocks ------------------------------------------------------------
    def set_blocks(self, blocks: list[tuple[str, pd.Timestamp, pd.Timestamp]]) -> None:
        """Replace the blocks. Names must be unique and non-empty; start < end."""
        out, names = [], set()
        for i, (name, start, end) in enumerate(blocks, start=1):
            name = (name or "").strip()
            if not name:
                raise ValueError(f"Block {i}: name cannot be empty")
            if name in names:
                raise ValueError(f"Block name {name!r} is used twice")
            start, end = pd.Timestamp(start).floor("min"), pd.Timestamp(end).floor("min")
            if start >= end:
                raise ValueError(f"Block {name!r}: start must be before end")
            names.add(name)
            out.append(Block(name, start, end))
        self.blocks = out

    def analysis_blocks(self) -> list[Block]:
        """The user's blocks, or the whole window as a single block."""
        if self.blocks:
            return list(self.blocks)
        if self.window is None:
            return []
        return [Block(DEFAULT_BLOCK, *self.window)]

    def block(self, name: str) -> Block:
        for b in self.analysis_blocks():
            if b.name == name:
                return b
        raise KeyError(name)

    def split_window_evenly(self, n: int) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
        """Propose ``n`` consecutive blocks of whole days inside the window, starting at
        the first lights-on (or at the window start if there is no light schedule)."""
        if self.window is None:
            raise ValueError("No analysis window set")
        if n < 1:
            raise ValueError("Number of blocks must be at least 1")
        ws, we = self.window
        start = ws
        if self.light is not None:
            offset = (_minute_of_day(self.light.lights_on) - (ws.hour * 60 + ws.minute)) % 1440
            start = ws + pd.Timedelta(minutes=offset)
        days = int((we - start) // pd.Timedelta(days=1))
        if days < n:
            raise ValueError(f"The window has {days} whole days; cannot split it into {n} blocks")
        base, extra = divmod(days, n)
        out, t = [], start
        for i in range(n):
            length = base + (1 if i < extra else 0)
            end = t + pd.Timedelta(days=length)
            out.append((f"Block {i + 1}", t, end))
            t = end
        return out

    def block_warnings(self, block: Block) -> list[str]:
        out = [f"{block.name}: {w}" for w in self.window_warnings(block.window, min_missing_pct=1.0)]
        if abs(block.days - round(block.days)) > 1e-9:
            out.append(f"{block.name}: {block.days:.2f} days (not a whole number of days; IS and spectral power are lower).")
        if self.light is not None:
            zt = (block.start.hour * 60 + block.start.minute - _minute_of_day(self.light.lights_on)) % 1440
            if zt != 0:
                out.append(f"{block.name}: does not start at lights-on.")
        return out

    # --- coverage ----------------------------------------------------------
    def window_coverage(self, window: Window | None = None) -> pd.DataFrame:
        """Per monitor: valid minutes inside the window and where the valid data start/end."""
        grid = self._grid(window)
        rows = []
        for mid, m in sorted(self.monitors.items()):
            valid = m.row_valid.reindex(grid, fill_value=False).to_numpy()
            pos = np.flatnonzero(valid)
            rows.append(
                (
                    mid,
                    int(valid.sum()),
                    len(grid),
                    float(valid.mean()),
                    grid[pos[0]] if len(pos) else pd.NaT,
                    grid[pos[-1]] if len(pos) else pd.NaT,
                )
            )
        return pd.DataFrame(
            rows, columns=["monitor", "valid_minutes", "window_minutes", "valid_fraction", "first_valid", "last_valid"]
        )

    def window_warnings(self, window: Window | None = None, min_missing_pct: float = 0.0) -> list[str]:
        """Human-readable warnings about missing data inside the window (or a block).
        Monitors missing less than ``min_missing_pct`` % of the minutes are not reported."""
        window = window or self.window
        if window is None or not self.monitors:
            return []
        out = []
        for row in self.window_coverage(window).itertuples():
            if row.valid_fraction >= 1.0 or 100 * (1 - row.valid_fraction) < min_missing_pct:
                continue
            if row.valid_minutes == 0:
                out.append(f"Monitor {row.monitor}: no valid data.")
                continue
            miss = 100 * (1 - row.valid_fraction)
            parts = [f"Monitor {row.monitor}: {miss:.1f}% without valid data"]
            if row.last_valid + pd.Timedelta(minutes=1) < window[1]:
                parts.append(f"valid data end at {row.last_valid:%Y-%m-%d %H:%M}")
            if row.first_valid > window[0]:
                parts.append(f"valid data start at {row.first_valid:%Y-%m-%d %H:%M}")
            out.append("; ".join(parts) + ".")
        return out

    # --- animals included in the analysis ---------------------------------
    def excluded_for(self, block_name: str) -> set[str]:
        return self.excluded_manual.setdefault(block_name, set())

    def analysis_animals(self, block_name: str = DEFAULT_BLOCK) -> list[str]:
        """Grouped animals minus animals dead / without data in this block (last QC run)
        and minus animals the user excluded in this block."""
        animals = self.groups.animals() or self.all_animals()
        removed = set(self.excluded_manual.get(block_name, set()))
        if self.qc is not None:
            q = self.qc[self.qc["block"] == block_name]
            removed |= set(q.loc[q["status"].isin(["dead", "no data"]), "animal_id"])
        return [a for a in animals if a not in removed]

    # --- data access -------------------------------------------------------
    def all_animals(self) -> list[str]:
        return [animal_id(mid, c) for mid in sorted(self.monitors) for c in range(1, N_CHANNELS + 1)]

    def window_counts(self, animals: list[str] | None = None, window: Window | None = None) -> pd.DataFrame:
        """Counts inside the window (or the given window/block): rows = minutes,
        columns = animal ids (NaN = missing).

        ``animals`` defaults to the grouped animals (in group order), or to every
        channel of every loaded monitor if no groups are defined.
        """
        if animals is None:
            animals = self.groups.animals() or self.all_animals()
        grid = self._grid(window)
        out = np.full((len(grid), len(animals)), np.nan, dtype="float32")
        by_monitor: dict[int, list[tuple[int, int]]] = {}
        for col, aid in enumerate(animals):
            mon, ch = split_animal_id(aid)
            if mon not in self.monitors:
                raise ValueError(f"{aid}: monitor {mon} is not loaded")
            by_monitor.setdefault(mon, []).append((col, ch))
        for mon, items in by_monitor.items():
            cols, chs = zip(*items)
            block = self.monitors[mon].counts.reindex(grid)[list(chs)].to_numpy()
            out[:, list(cols)] = block
        return pd.DataFrame(out, index=grid, columns=animals)
