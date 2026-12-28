"""Sleep, activity, anticipation and rhythm (IS / IV / RA, see rhythms.py) metrics per
animal over the analysis window.

Definitions (follow SleepMat, Sisobhan et al. 2022, unless stated)
-------------------------------------------------------------------
* Data: 1-minute bins. Missing minutes (NaN) are never counted as sleep or activity.
* Sleep: runs of >= ``min_bout_minutes`` (default 5) consecutive minutes with zero counts.
  A missing minute ends a run (we cannot know what happened in it).
* Light / dark phase: from the light schedule (ZT0 = lights-on, any photoperiod).
* Values "per day" are normalised by the valid time, so missing data and windows that are
  not whole days do not bias them:
    sleep per day        = sleep minutes / valid minutes x 1440
    sleep per light phase = sleep minutes in light / valid light minutes x light-phase length
  (same for dark, and for activity counts).
* Bouts are assigned to the phase in which they start. Bout number is given per day / per
  phase; mean and maximum bout length use the full length of each bout.
* Bouts touching the window edges are truncated to the window.
* Sleep latency after lights-off: minutes from lights-off to the first minute that belongs
  to a sleep bout (0 if the animal is already in a bout). Computed for every night fully
  inside the window and averaged; nights with missing data before the first sleep minute,
  or without sleep, are skipped. Same for lights-on latency (not in SleepMat).
* Total activity: sum of counts. Waking activity: counts / number of minutes with counts > 0
  ("activity per waking minute", as in SleepMat).
* Anticipation index (SleepMat): activity in the last ``anticipation_short_h`` (3) hours before
  the transition divided by activity in the last ``anticipation_long_h`` (6) hours, minus 0.5
  (0 = no anticipation). Computed on the animal's average day (mean counts per ZT minute
  over the window), for lights-on (morning) and lights-off (evening).

Sleep depth and fragmentation
-----------------------------
* Depth by bout duration (doi:10.1016/j.cub.2026.01.015): Light = min bout .. < 30 min,
  Intermediate = 30 .. < 60 min, Deep >= 60 min (thresholds editable). Minutes of each
  category per day and per light / dark phase (bout assigned to the phase in which it
  starts, its full length counted there), and the fraction of sleep that is Deep.
  Bouts cut by the block edges are classified with their truncated length.
* P(Wake) / P(Doze) (Wiggin et al. 2020): probability that an inactive minute is followed
  by an active one / that an active minute is followed by an inactive one, from the 1-min
  counts (not from 5-min sleep); only pairs of valid minutes; per phase by the first minute.
* Brief awakenings: wake periods of 1..N minutes (N = 1-5, default 1) between two sleep
  bouts, with no missing data in the gap. Reported per day and per hour of sleep (overall,
  light and dark phase, by the phase of the awakening's first minute).

Phase (PHASE, Persons et al. 2022, instead of SleepMat's 30-min difference method)
---------------------------------------------------------------------------------
* The average day (1-min ZT profile) is smoothed with a Savitzky-Golay filter
  (order 3, frame 241 min by default). The average day is circular, so the filter wraps
  around ZT24 -> ZT0 and peaks near the edges of the day are estimated correctly (PHASE
  instead asks the user to shift the start of the day).
* Local maxima are found (``scipy.signal.find_peaks``, minimum distance between peaks
  ``min_peak_distance_min``). The morning phase is the peak closest to lights-on, the evening
  phase the peak closest to lights-off, each searched within +/- ``peak_search_h`` hours.
* Morning phase is reported in ZT hours in (-12, 12] (e.g. -0.5 = 30 min before lights-on);
  evening phase in ZT hours in [0, 24). The peak prominence (counts/min) is also reported.
* ``*_peak_prominence_norm`` = prominence / mean activity of the animal's average day: how many
  times its own mean activity the peak stands out (unchanged if all activity is scaled).
  Same idea as PHASE's "Normalized Activity" (activity / total daily activity), times 1440.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, savgol_filter

from .experiment import Experiment
from .groups import split_animal_id
from .lights import MINUTES_PER_DAY, LightSchedule, _minute_of_day
from .rhythms import RhythmSettings, rhythm_metrics, rtivity_metrics


@dataclass
class AnalysisSettings:
    min_bout_minutes: int = 5
    anticipation_short_h: float = 3.0
    anticipation_long_h: float = 6.0
    sg_order: int = 3
    sg_frame_min: int = 241
    min_peak_distance_min: int = 120
    peak_search_h: float = 6.0
    rhythm_bin_min: int = 60
    rhythm_min_valid_fraction: float = 0.8
    rtivity_compatible: bool = False
    depth_intermediate_min: int = 30
    depth_deep_min: int = 60
    brief_awakening_max_min: int = 1

    def rhythm_settings(self) -> RhythmSettings:
        return RhythmSettings(bin_minutes=self.rhythm_bin_min, min_valid_fraction=self.rhythm_min_valid_fraction)

    def validate(self) -> None:
        if self.min_bout_minutes < 1:
            raise ValueError("Minimum sleep bout must be at least 1 minute")
        if not 0 < self.anticipation_short_h < self.anticipation_long_h <= 24:
            raise ValueError("Anticipation windows must satisfy 0 < short < long <= 24 h")
        if self.sg_frame_min % 2 == 0:
            raise ValueError("Savitzky-Golay frame length must be an odd number of minutes")
        if self.sg_order >= self.sg_frame_min:
            raise ValueError("Savitzky-Golay order must be smaller than the frame length")
        self.rhythm_settings().validate()
        if not self.min_bout_minutes <= self.depth_intermediate_min < self.depth_deep_min:
            raise ValueError("Sleep depth thresholds must satisfy min bout <= intermediate < deep")
        if not 1 <= self.brief_awakening_max_min <= 5:
            raise ValueError("Brief awakening maximum must be between 1 and 5 minutes")


# --------------------------------------------------------------------------- helpers
def sleep_bouts(x: np.ndarray, min_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Start indices and lengths of runs of zeros (>= min_len) in x; NaN breaks runs."""
    zero = x == 0  # NaN -> False
    padded = np.concatenate([[False], zero, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    starts, ends = edges[0::2], edges[1::2]
    lengths = ends - starts
    keep = lengths >= min_len
    return starts[keep], lengths[keep]


def asleep_mask(n: int, starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    delta = np.zeros(n + 1, dtype=int)
    np.add.at(delta, starts, 1)
    np.add.at(delta, starts + lengths, -1)
    return np.cumsum(delta[:-1]) > 0


def zt_minutes(index: pd.DatetimeIndex, light: LightSchedule) -> np.ndarray:
    return (np.asarray(index.hour * 60 + index.minute) - _minute_of_day(light.lights_on)) % MINUTES_PER_DAY


def _ratio(num: float, den: float) -> float:
    return float(num / den) if den > 0 else np.nan


def transition_starts(window: tuple[pd.Timestamp, pd.Timestamp], clock, length_min: int) -> list[pd.Timestamp]:
    """Every occurrence of a clock time whose following ``length_min`` minutes lie inside the window."""
    ws, we = window
    out = []
    day = ws.normalize() - pd.Timedelta(days=1)
    while day <= we:
        t = day + pd.Timedelta(hours=clock.hour, minutes=clock.minute)
        if t >= ws and t + pd.Timedelta(minutes=length_min) <= we:
            out.append(t)
        day += pd.Timedelta(days=1)
    return out


def _latency(asleep: np.ndarray, valid: np.ndarray, positions: list[int], length: int) -> float:
    vals = []
    for p in positions:
        seg_sleep = asleep[p : p + length]
        hits = np.flatnonzero(seg_sleep)
        if len(hits) == 0:
            continue
        first = hits[0]
        if not valid[p : p + first + 1].all():
            continue
        vals.append(first)
    return float(np.mean(vals)) if vals else np.nan


def average_day(counts: pd.DataFrame, light: LightSchedule) -> pd.DataFrame:
    """Mean counts per ZT minute (rows 0..1439, ZT0 = lights-on) for each animal."""
    zt = zt_minutes(counts.index, light)
    prof = counts.groupby(zt).mean()
    return prof.reindex(range(MINUTES_PER_DAY))


def anticipation_index(profile: np.ndarray, transition_zt_min: int, short_min: int, long_min: int) -> float:
    """SleepMat index on a circular 1440-min profile: sum(last short) / sum(last long) - 0.5."""
    idx_long = (transition_zt_min - np.arange(1, long_min + 1)) % MINUTES_PER_DAY
    idx_short = idx_long[:short_min]
    long_sum = np.nansum(profile[idx_long])
    if np.isnan(profile[idx_long]).all() or long_sum <= 0:
        return np.nan
    return float(np.nansum(profile[idx_short]) / long_sum - 0.5)


def smooth_profile(profile: np.ndarray, order: int, frame: int) -> np.ndarray:
    p = pd.Series(profile).interpolate(limit_direction="both").to_numpy()  # rare empty ZT minutes
    frame = min(frame, MINUTES_PER_DAY - (1 - MINUTES_PER_DAY % 2))
    return savgol_filter(p, frame, order, mode="wrap")


def peak_phase(smoothed: np.ndarray, target_zt_min: int, search_min: int, min_distance: int) -> tuple[float, float]:
    """(ZT minute of the peak closest to target, prominence) on a circular profile."""
    n = MINUTES_PER_DAY
    tiled = np.concatenate([smoothed, smoothed, smoothed])
    peaks, _ = find_peaks(tiled, distance=max(1, min_distance))
    peaks = peaks[(peaks >= n) & (peaks < 2 * n)]
    if len(peaks) == 0:
        return np.nan, np.nan
    pos = peaks - n
    dist = (pos - target_zt_min + n / 2) % n - n / 2  # signed circular distance
    ok = np.abs(dist) <= search_min
    if not ok.any():
        return np.nan, np.nan
    best = np.flatnonzero(ok)[np.argmin(np.abs(dist[ok]))]
    prom = peak_prominences(tiled, [peaks[best]])[0][0]
    return float(target_zt_min + dist[best]), float(prom)


def transition_probabilities(x: np.ndarray, phase_mask: np.ndarray | None = None) -> tuple[float, float]:
    """P(Wake) and P(Doze) (Wiggin et al. 2020) from 1-min counts.

    P(Wake) = P(minute t+1 active | minute t inactive); P(Doze) = P(t+1 inactive | t active).
    Only pairs of consecutive valid minutes are used; ``phase_mask`` (by minute t)
    restricts the pairs to one phase."""
    a, b = x[:-1], x[1:]
    ok = ~np.isnan(a) & ~np.isnan(b)
    if phase_mask is not None:
        ok &= phase_mask[:-1]
    inactive, active = ok & (a == 0), ok & (a > 0)
    p_wake = _ratio((inactive & (b > 0)).sum(), inactive.sum())
    p_doze = _ratio((active & (b == 0)).sum(), active.sum())
    return p_wake, p_doze


def brief_awakenings(x: np.ndarray, starts: np.ndarray, lengths: np.ndarray, max_len: int) -> np.ndarray:
    """Start index of every wake period of 1..``max_len`` minutes lying between two sleep
    bouts (all minutes of the gap must be valid data)."""
    if len(starts) < 2:
        return np.array([], dtype=int)
    gap_start = starts[:-1] + lengths[:-1]
    gap_len = starts[1:] - gap_start
    keep = (gap_len >= 1) & (gap_len <= max_len)
    out = []
    for g, l in zip(gap_start[keep], gap_len[keep]):
        if not np.isnan(x[g : g + l]).any():
            out.append(g)
    return np.array(out, dtype=int)


# --------------------------------------------------------------------------- main
def analyse(exp: Experiment, settings: AnalysisSettings | None = None) -> pd.DataFrame:
    """One row per analysed animal and block (alive in that block, not excluded) with
    sleep / activity / anticipation / rhythm metrics. Without user-defined blocks the
    whole window is one block called "Window"."""
    s = settings or AnalysisSettings()
    s.validate()
    if exp.window is None and not exp.blocks:
        raise ValueError("No analysis window set")
    if exp.light is None:
        raise ValueError("No light schedule set")
    frames, profiles = [], {}
    for b in exp.analysis_blocks():
        animals = exp.analysis_animals(b.name)
        if not animals:
            continue
        df, prof = _analyse_block(exp, b.window, animals, s)
        df.insert(0, "block", b.name)
        df.insert(1, "block_start", b.start)
        df.insert(2, "block_end", b.end)
        frames.append(df)
        profiles[b.name] = prof
    if not frames:
        raise ValueError("No animals to analyse (check groups, deaths and exclusions)")
    out = pd.concat(frames, ignore_index=True)
    out.attrs["settings"] = asdict(s)
    out.attrs["profiles"] = profiles  # block -> average day (ZT minute x animal)
    return out


def _analyse_block(exp: Experiment, window, animals: list[str], s: AnalysisSettings) -> tuple[pd.DataFrame, pd.DataFrame]:
    light = exp.light
    ws, we = window
    counts = exp.window_counts(animals, window)
    index = counts.index
    zt = zt_minutes(index, light)
    light_len = light.photoperiod_minutes
    dark_len = MINUTES_PER_DAY - light_len
    is_light = zt < light_len
    on_pos = [int((t - ws) / pd.Timedelta(minutes=1)) for t in transition_starts(window, light.lights_on, light_len)]
    off_pos = [int((t - ws) / pd.Timedelta(minutes=1)) for t in transition_starts(window, light.lights_off, dark_len)]

    profiles = average_day(counts, light)
    short_m, long_m = int(round(s.anticipation_short_h * 60)), int(round(s.anticipation_long_h * 60))
    search_m = int(round(s.peak_search_h * 60))

    rows = []
    for aid in animals:
        x = counts[aid].to_numpy(dtype=float)
        valid = ~np.isnan(x)
        n_valid = valid.sum()
        v_light, v_dark = (valid & is_light).sum(), (valid & ~is_light).sum()
        starts, lengths = sleep_bouts(x, s.min_bout_minutes)
        asleep = asleep_mask(len(x), starts, lengths)
        start_light = is_light[starts]
        active = x > 0
        xz = np.nan_to_num(x)
        mon, ch = split_animal_id(aid)

        sleep_all, sleep_l, sleep_d = asleep.sum(), (asleep & is_light).sum(), (asleep & ~is_light).sum()
        # sleep depth by bout duration (bouts assigned to the phase in which they start)
        cat = np.digitize(lengths, [s.depth_intermediate_min, s.depth_deep_min])  # 0 light, 1 intermediate, 2 deep
        depth = {}
        for k, name in enumerate(("light", "intermediate", "deep")):
            m = cat == k
            depth[f"depth_{name}_min_per_day"] = _ratio(lengths[m].sum(), n_valid) * MINUTES_PER_DAY
            depth[f"depth_{name}_min_per_light_phase"] = _ratio(lengths[m & start_light].sum(), v_light) * light_len
            depth[f"depth_{name}_min_per_dark_phase"] = _ratio(lengths[m & ~start_light].sum(), v_dark) * dark_len
        deep = cat == 2
        depth["deep_sleep_fraction"] = _ratio(lengths[deep].sum(), lengths.sum())
        depth["deep_sleep_fraction_light"] = _ratio(lengths[deep & start_light].sum(), lengths[start_light].sum())
        depth["deep_sleep_fraction_dark"] = _ratio(lengths[deep & ~start_light].sum(), lengths[~start_light].sum())
        # transition probabilities and brief awakenings
        pw, pd_ = transition_probabilities(x)
        pw_l, pd_l = transition_probabilities(x, is_light)
        pw_d, pd_d = transition_probabilities(x, ~is_light)
        ba = brief_awakenings(x, starts, lengths, s.brief_awakening_max_min)
        ba_light = is_light[ba] if len(ba) else np.array([], dtype=bool)
        act_all, act_l, act_d = xz.sum(), xz[is_light].sum(), xz[~is_light].sum()
        days = n_valid / MINUTES_PER_DAY
        light_phases, dark_phases = v_light / light_len, v_dark / dark_len

        prof = profiles[aid].to_numpy()
        sm = smooth_profile(prof, s.sg_order, s.sg_frame_min) if not np.isnan(prof).all() else np.full(MINUTES_PER_DAY, np.nan)
        m_phase, m_prom = peak_phase(sm, 0, search_m, s.min_peak_distance_min) if not np.isnan(sm).all() else (np.nan, np.nan)
        e_phase, e_prom = peak_phase(sm, light_len, search_m, s.min_peak_distance_min) if not np.isnan(sm).all() else (np.nan, np.nan)
        if not np.isnan(m_phase):
            m_phase = (m_phase + MINUTES_PER_DAY / 2) % MINUTES_PER_DAY - MINUTES_PER_DAY / 2  # (-720, 720]
        if not np.isnan(e_phase):
            e_phase %= MINUTES_PER_DAY

        rows.append(
            {
                "animal_id": aid,
                "monitor": mon,
                "channel": ch,
                "group": exp.groups.group_of(aid) or "",
                "valid_days": days,
                # sleep
                "sleep_min_per_day": _ratio(sleep_all, n_valid) * MINUTES_PER_DAY,
                "sleep_light_min_per_light_phase": _ratio(sleep_l, v_light) * light_len,
                "sleep_dark_min_per_dark_phase": _ratio(sleep_d, v_dark) * dark_len,
                "sleep_bouts_per_day": _ratio(len(starts), days),
                "sleep_bouts_light_per_light_phase": _ratio(start_light.sum(), light_phases),
                "sleep_bouts_dark_per_dark_phase": _ratio((~start_light).sum(), dark_phases),
                "mean_bout_min": float(lengths.mean()) if len(lengths) else np.nan,
                "mean_bout_light_min": float(lengths[start_light].mean()) if start_light.any() else np.nan,
                "mean_bout_dark_min": float(lengths[~start_light].mean()) if (~start_light).any() else np.nan,
                "max_bout_min": float(lengths.max()) if len(lengths) else np.nan,
                "max_bout_light_min": float(lengths[start_light].max()) if start_light.any() else np.nan,
                "max_bout_dark_min": float(lengths[~start_light].max()) if (~start_light).any() else np.nan,
                "sleep_latency_lights_off_min": _latency(asleep, valid, off_pos, dark_len),
                "sleep_latency_lights_on_min": _latency(asleep, valid, on_pos, light_len),
                # sleep depth (bout duration) and fragmentation
                **depth,
                "p_wake": pw,
                "p_wake_light": pw_l,
                "p_wake_dark": pw_d,
                "p_doze": pd_,
                "p_doze_light": pd_l,
                "p_doze_dark": pd_d,
                "brief_awakenings_per_day": _ratio(len(ba), days),
                "brief_awakenings_per_h_sleep": _ratio(len(ba), sleep_all / 60),
                "brief_awakenings_light_per_h_sleep": _ratio(ba_light.sum(), sleep_l / 60),
                "brief_awakenings_dark_per_h_sleep": _ratio((~ba_light).sum(), sleep_d / 60),
                # activity
                "activity_counts_per_day": _ratio(act_all, n_valid) * MINUTES_PER_DAY,
                "activity_light_counts_per_light_phase": _ratio(act_l, v_light) * light_len,
                "activity_dark_counts_per_dark_phase": _ratio(act_d, v_dark) * dark_len,
                "waking_activity_counts_per_active_min": _ratio(act_all, active.sum()),
                "waking_activity_light": _ratio(act_l, (active & is_light).sum()),
                "waking_activity_dark": _ratio(act_d, (active & ~is_light).sum()),
                # anticipation
                "morning_anticipation_index": anticipation_index(prof, 0, short_m, long_m),
                "evening_anticipation_index": anticipation_index(prof, light_len, short_m, long_m),
                "morning_phase_zt_h": m_phase / 60,
                "evening_phase_zt_h": e_phase / 60,
                "morning_peak_prominence": m_prom,
                "evening_peak_prominence": e_prom,
                "morning_peak_prominence_norm": _ratio(m_prom, np.nansum(prof) / max((~np.isnan(prof)).sum(), 1)),
                "evening_peak_prominence_norm": _ratio(e_prom, np.nansum(prof) / max((~np.isnan(prof)).sum(), 1)),
                "n_nights": len(off_pos),
            }
        )

    df = pd.DataFrame(rows)
    rhythms = rhythm_metrics(counts, profiles, light, s.rhythm_settings())
    df = df.join(rhythms, on="animal_id")
    if s.rtivity_compatible:
        df = df.join(rtivity_metrics(counts, profiles, light), on="animal_id")
    df.insert(4, "lights_on", light.lights_on.strftime("%H:%M"))
    df.insert(5, "lights_off", light.lights_off.strftime("%H:%M"))
    return df, profiles


def export_results_csv(results: pd.DataFrame, path) -> None:
    df = results.copy()
    for c in ("block_start", "block_end"):
        df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M")
    for k, v in results.attrs.get("settings", {}).items():
        df[f"setting_{k}"] = v
    df.round(4).to_csv(path, index=False)  # missing values are written as empty cells
