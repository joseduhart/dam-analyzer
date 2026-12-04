"""Quality control before analysis: death detection and activity outliers.

All rules apply to one analysis block (the whole window when no blocks are defined);
each block is checked independently.

Death
-----
* A minute with count > 0 is *activity*. Missing minutes (NaN) are neutral: they
  neither interrupt an inactivity run nor add to its length. Inactivity lengths are
  therefore measured in **valid** minutes.
* The *final inactivity run* starts right after the last active minute inside the
  window (or at the window start if the animal never moved in the window).
* An animal is **dead** if its final inactivity run lasts at least ``inactivity_hours``.
  With ``look_past_window`` the run may continue after the window end (data after the
  window are used only to confirm the death).
* Time of death = the last active minute inside the window. If the animal never moved
  inside the window, time of death = window start.
* Reactivation criterion: when activity follows >= ``inactivity_hours`` of inactivity, it
  counts as real only if the animal has at least ``revival_min_active`` active minutes in
  the following ``revival_window_h`` hours (valid minutes). Then the animal is not dead at
  that point and a note ("moved again on ... after ... h of inactivity: check") is added.
  Otherwise the counts are treated as an artefact (e.g. handling during a tube change or
  when the monitor is disconnected) and the animal is dead at its last activity before
  the long inactivity; a note reports the ignored counts.
* If the final run is cut short by the end of the available data (window end without
  ``look_past_window``, end of recording, or monitor failure) and is at least
  ``possible_death_hours`` long, the animal is flagged ``possibly dead``.

Activity outliers
-----------------
Computed among animals that are not dead, separately for each group, on the mean
counts per valid minute in the window. Robust z = (x - median) / (1.4826 * MAD); an
animal is an outlier when |z| > ``outlier_mad``. The 1.4826 factor makes the scaled MAD
comparable to a standard deviation for normally distributed data.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .experiment import Experiment
from .groups import split_animal_id

ALIVE, DEAD, POSSIBLY_DEAD, NO_DATA = "alive", "dead", "possibly dead", "no data"
MAD_SCALE = 1.4826


@dataclass
class QCSettings:
    inactivity_hours: float = 24.0
    look_past_window: bool = True
    possible_death_hours: float = 12.0
    outlier_mad: float = 3.0
    revival_min_active: int = 10
    revival_window_h: float = 24.0


def detect_death(values: np.ndarray, times: pd.DatetimeIndex, n_in: int, start: pd.Timestamp,
                 s: QCSettings) -> dict:
    """Death detection on the valid minutes of one animal.

    ``values`` / ``times``: valid minutes of the block followed (optionally) by the valid
    minutes after it; the first ``n_in`` belong to the block. Returns status, time of
    death, final inactivity (minutes) and notes. Used for blocks and for survival."""
    thr = int(round(s.inactivity_hours * 60))
    poss = int(round(s.possible_death_hours * 60))
    win = int(round(s.revival_window_h * 60))
    n = len(values)
    nz = np.flatnonzero(values > 0)
    starts = np.concatenate([[0], nz + 1])
    ends = np.concatenate([nz, [n]])
    lengths = ends - starts
    notes = []
    for i in np.flatnonzero((lengths >= thr) & (starts < n_in)):
        st, en, ln = int(starts[i]), int(ends[i]), int(lengths[i])
        tod = times[st - 1] if st > 0 else start
        if en == n:  # inactivity lasts until the end of the available data
            if st == 0:
                notes.append("no activity in block")
            if st + thr > n_in:
                notes.append("confirmed with data after block end")
            return dict(status=DEAD, time_of_death=tod, final_run=ln, notes=notes)
        active = int((values[en : en + win] > 0).sum())
        if active >= s.revival_min_active:
            notes.append(f"moved again on {times[en]:%Y-%m-%d %H:%M} after {ln / 60:.1f} h of inactivity: check")
            continue
        notes.append(
            f"{active} active min on {times[en]:%Y-%m-%d %H:%M} after {ln / 60:.1f} h of inactivity "
            "ignored as artefact"
        )
        if st == 0:
            notes.append("no activity in block")
        return dict(status=DEAD, time_of_death=tod, final_run=ln, notes=notes)
    trailing = n - (int(nz[-1]) + 1 if len(nz) else 0)
    trailing_starts_in_block = (n - trailing) < n_in or trailing == n
    if trailing_starts_in_block and trailing >= poss:
        notes.append("final inactivity cut by end of available data")
        return dict(status=POSSIBLY_DEAD, time_of_death=pd.NaT, final_run=trailing, notes=notes)
    return dict(status=ALIVE, time_of_death=pd.NaT, final_run=trailing if trailing_starts_in_block else 0, notes=notes)


def _zero_runs(x: np.ndarray) -> tuple[int, int | None, int, int | None]:
    """For a 1-D array without NaN returns
    (longest completed zero run, position of the active minute that ended it,
    trailing zero run, position of the last non-zero value).
    A completed run is one followed by activity."""
    n = len(x)
    nz = np.flatnonzero(x > 0)
    if len(nz) == 0:
        return 0, None, n, None
    gaps = np.diff(np.concatenate([[-1], nz])) - 1  # run before each active minute
    k = int(np.argmax(gaps))
    return int(gaps[k]), int(nz[k]), int(n - 1 - nz[-1]), int(nz[-1])


def _robust_z(values: pd.Series) -> pd.Series:
    med = values.median()
    mad = (values - med).abs().median() * MAD_SCALE
    if not np.isfinite(mad) or mad == 0:
        return pd.Series(np.nan, index=values.index)
    return (values - med) / mad


def run_qc(exp: Experiment, settings: QCSettings | None = None, window=None) -> pd.DataFrame:
    """QC for one window / block: one row per animal (grouped animals, or all channels
    if no groups). ``window`` defaults to the experiment window."""
    s = settings or QCSettings()
    window = window or exp.window
    if window is None:
        raise ValueError("No analysis window set")
    ws, we = window
    thr = int(round(s.inactivity_hours * 60))
    poss = int(round(s.possible_death_hours * 60))
    animals = exp.groups.animals() or exp.all_animals()

    rows = []
    for aid in animals:
        mon, ch = split_animal_id(aid)
        m = exp.monitors[mon]
        idx = m.index
        a, b = idx.searchsorted(ws), idx.searchsorted(we)
        full = m.counts[ch].to_numpy()
        w = full[a:b]
        valid = ~np.isnan(w)
        row = dict(animal_id=aid, monitor=mon, channel=ch, group=exp.groups.group_of(aid) or "")
        row["valid_hours_in_block"] = valid.sum() / 60
        if not valid.any():
            rows.append({**row, "status": NO_DATA, "time_of_death": pd.NaT, "notes": "no valid data in block"})
            continue
        wv = w[valid]
        times = idx[a:b][valid]
        longest_done, _, trailing, last_pos = _zero_runs(wv)
        last_activity = times[last_pos] if last_pos is not None else pd.NaT
        if s.look_past_window:
            after = full[b:]
            ok = ~np.isnan(after)
            values = np.concatenate([wv, after[ok]])
            all_times = times.append(idx[b:][ok])
        else:
            values, all_times = wv, times
        d = detect_death(values, all_times, len(wv), ws, s)
        status, tod, final_run, notes = d["status"], d["time_of_death"], d["final_run"], d["notes"]

        rows.append(
            {
                **row,
                "status": status,
                "time_of_death": tod,
                "last_activity_in_block": last_activity,
                "final_inactivity_h": final_run / 60,
                "longest_inactivity_h": max(longest_done, trailing) / 60,
                "mean_counts_per_min": float(wv.mean()),
                "notes": "; ".join(notes),
            }
        )

    df = pd.DataFrame(rows)
    df["days_from_block_start"] = (df["time_of_death"] - ws) / pd.Timedelta(days=1)

    # Activity outliers among animals that are not dead, per group.
    df["robust_z"] = np.nan
    df["outlier"] = ""
    eligible = df["status"].isin([ALIVE, POSSIBLY_DEAD])
    for _, sub in df[eligible].groupby("group", sort=False):
        z = _robust_z(sub["mean_counts_per_min"])
        df.loc[z.index, "robust_z"] = z
        df.loc[z.index[z > s.outlier_mad], "outlier"] = "high"
        df.loc[z.index[z < -s.outlier_mad], "outlier"] = "low"

    cols = [
        "animal_id", "monitor", "channel", "group", "status", "time_of_death", "days_from_block_start",
        "last_activity_in_block", "final_inactivity_h", "longest_inactivity_h", "valid_hours_in_block",
        "mean_counts_per_min", "robust_z", "outlier", "notes",
    ]
    df = df.reindex(columns=cols)
    df.attrs["settings"] = asdict(s)
    df.attrs["window"] = (ws, we)
    return df


def run_qc_blocks(exp: Experiment, settings: QCSettings | None = None) -> pd.DataFrame:
    """QC for every analysis block (or the whole window). Adds columns block,
    block_start, block_end. Outliers are computed within each block and group."""
    s = settings or QCSettings()
    frames = []
    for b in exp.analysis_blocks():
        df = run_qc(exp, s, b.window)
        df.insert(0, "block", b.name)
        df.insert(1, "block_start", b.start)
        df.insert(2, "block_end", b.end)
        frames.append(df)
    if not frames:
        raise ValueError("No analysis window set")
    out = pd.concat(frames, ignore_index=True)
    out.attrs["settings"] = asdict(s)
    return out


def _manual_mask(qc: pd.DataFrame, excluded: dict[str, set[str]]) -> pd.Series:
    return pd.Series(
        [aid in excluded.get(b, set()) for b, aid in zip(qc["block"], qc["animal_id"])], index=qc.index
    )


def summarize(qc: pd.DataFrame, excluded: dict[str, set[str]], block: str | None = None) -> pd.DataFrame:
    """Counts per block and group: total, dead, possibly dead, outliers, manually
    excluded, analysed. ``block`` restricts the summary to one block."""
    if block is not None:
        qc = qc[qc["block"] == block]
    manual_all = _manual_mask(qc, excluded)
    out = []
    for (b, g), sub in qc.groupby(["block", "group"], sort=False):
        dead = sub["status"].isin([DEAD, NO_DATA])
        manual = manual_all[sub.index] & ~dead
        out.append(
            dict(
                block=b,
                group=g or "(all)",
                total=len(sub),
                dead=int((sub["status"] == DEAD).sum()),
                no_data=int((sub["status"] == NO_DATA).sum()),
                possibly_dead=int((sub["status"] == POSSIBLY_DEAD).sum()),
                outliers=int((sub["outlier"] != "").sum()),
                manually_excluded=int(manual.sum()),
                analysed=int((~dead & ~manual).sum()),
            )
        )
    return pd.DataFrame(out)


def export_qc_csv(qc: pd.DataFrame, excluded: dict[str, set[str]], path) -> None:
    """Write the per-animal, per-block QC table, including the block dates and settings."""
    df = qc.copy()
    dead = df["status"].isin([DEAD, NO_DATA])
    manual = _manual_mask(df, excluded)
    df["excluded"] = dead | manual
    df["exclusion_reason"] = np.where(dead, df["status"], np.where(manual, "manual", ""))
    for k, v in qc.attrs.get("settings", {}).items():
        df[f"setting_{k}"] = v
    for c in ("time_of_death", "last_activity_in_block", "block_start", "block_end"):
        df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M")
    df.round(4).to_csv(path, index=False)
