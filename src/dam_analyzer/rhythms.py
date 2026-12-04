"""Non-parametric circadian rhythm metrics: IS, IV, RA (with M10 and L5).

Definitions as in Rtivity (Silva et al. 2022), which follow the classic non-parametric
analysis of Witting et al. (1990) and Van Someren et al. (1999):

* The window is cut into bins of ``bin_minutes`` (default 60) aligned to lights-on, so
  each bin always covers the same ZT interval. A bin's value is its activity
  (counts per bin, i.e. mean counts per valid minute x bin length). Bins with less than
  ``min_valid_fraction`` valid minutes are treated as missing. Partial bins at the window
  edges are dropped.

* Interdaily stability (0-1, higher = more stable from day to day):
      IS = N * sum_h (mean_h - mean)^2 / (p * sum_i (x_i - mean)^2)
  N = number of valid bins, p = bins per day with data, mean_h = mean of the bins at
  position h of the day.

* Intradaily variability (~0-2, higher = more fragmented):
      IV = N * sum (x_i - x_{i-1})^2 / (n_pairs * sum_i (x_i - mean)^2)
  using only consecutive bins that are both valid (n_pairs = N - 1 without missing data).

* Relative amplitude: RA = (M10 - L5) / (M10 + L5), where M10 / L5 are the mean
  activity (counts/min) of the most active 10 h / least active 5 h of the animal's average
  day (1-min resolution, circular, so windows may cross midnight / ZT24). Onsets are
  reported in ZT hours.

* Spectral power (generalized Lomb-Scargle with floating mean, evaluated only at fixed
  periods because in LD the period is imposed): the fraction of the variance of the binned
  series explained by a sinusoid of period 24 h (``LS_power_24h``), 12 h (``LS_power_12h``)
  and both together (``LS_power_24h_12h``); ``LS_fraction_12h`` = 12 h power / (24 h + 12 h
  power), between 0 (purely one peak per day) and 1 (purely two equal peaks per day). Missing bins are simply left out (no imputation). With whole
  days and no missing data, the power summed over 24 h and all its harmonics equals IS.

* Autocorrelation (Levine et al. 2002): the binned series is linearly detrended (missing
  bins linearly interpolated) and its correlogram computed. ``AC_24h`` is the highest
  correlation at lags 20-28 h (second peak, counting lag 0 as the first) and ``RI`` the
  highest at lags 44-52 h (third peak = Levine's rhythmicity index). ``AC_95ci`` = 2/sqrt(N)
  is the 95 % confidence limit given by Levine et al. Levine et al. additionally normalise
  with a low-pass trend filter; here only the linear trend is removed.

IS, IV, power and autocorrelation need at least 2 days of data to be meaningful (RI needs
more than 2 days); ``rhythm_days`` reports how many days of valid bins were used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .lights import MINUTES_PER_DAY, LightSchedule, _minute_of_day


@dataclass
class RhythmSettings:
    bin_minutes: int = 60
    min_valid_fraction: float = 0.8
    m_hours: float = 10.0
    l_hours: float = 5.0

    def validate(self) -> None:
        if self.bin_minutes < 1 or MINUTES_PER_DAY % self.bin_minutes:
            raise ValueError("Rhythm bin size must divide 1440 minutes (e.g. 15, 30, 60)")
        if not 0 < self.min_valid_fraction <= 1:
            raise ValueError("Minimum valid fraction must be in (0, 1]")


def bin_activity(counts: pd.DataFrame, light: LightSchedule, s: RhythmSettings) -> tuple[np.ndarray, np.ndarray]:
    """Bin the window into ZT-aligned bins.

    Returns (values, position): values has shape (n_bins, n_animals) with NaN for
    missing bins; position is the bin index within the day (0 = first bin after lights-on).
    """
    idx = counts.index
    b = s.bin_minutes
    # minutes from the last lights-on at or before the window start
    zt0 = (idx[0].hour * 60 + idx[0].minute - _minute_of_day(light.lights_on)) % MINUTES_PER_DAY
    skip = (-zt0) % b  # minutes until the first bin boundary
    x = counts.to_numpy(dtype=float)[skip:]
    n_bins = len(x) // b
    x = x[: n_bins * b].reshape(n_bins, b, -1)
    valid = ~np.isnan(x)
    n_valid = valid.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.nansum(x, axis=1) / n_valid * b
    values[n_valid < s.min_valid_fraction * b] = np.nan
    first_pos = ((zt0 + skip) % MINUTES_PER_DAY) // b
    position = (first_pos + np.arange(n_bins)) % (MINUTES_PER_DAY // b)
    return values, position


def interdaily_stability(x: np.ndarray, position: np.ndarray) -> float:
    ok = ~np.isnan(x)
    if ok.sum() < 2:
        return np.nan
    xv, pv = x[ok], position[ok]
    mean = xv.mean()
    total = ((xv - mean) ** 2).sum()
    if total == 0:
        return np.nan
    hourly = pd.Series(xv).groupby(pv).mean()
    return float(len(xv) * ((hourly - mean) ** 2).sum() / (len(hourly) * total))


def intradaily_variability(x: np.ndarray) -> float:
    ok = ~np.isnan(x)
    if ok.sum() < 3:
        return np.nan
    mean = x[ok].mean()
    total = ((x[ok] - mean) ** 2).sum()
    d = np.diff(x)
    d = d[~np.isnan(d)]
    if total == 0 or len(d) == 0:
        return np.nan
    return float(ok.sum() * (d**2).sum() / (len(d) * total))


def harmonic_power(x: np.ndarray, t_hours: np.ndarray, periods: list[float]) -> float:
    """Fraction of variance explained by sinusoids at the given periods (with a free mean),
    i.e. the normalised generalized Lomb-Scargle power at those periods."""
    ok = ~np.isnan(x)
    y, t = x[ok], t_hours[ok]
    if len(y) < 2 * len(periods) + 2:
        return np.nan
    tss = ((y - y.mean()) ** 2).sum()
    if tss == 0:
        return np.nan
    cols = [np.ones_like(t)]
    for p in periods:
        w = 2 * np.pi * t / p
        cols += [np.cos(w), np.sin(w)]
    design = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    rss = ((y - design @ coef) ** 2).sum()
    return float(1 - rss / tss)


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Correlogram of a linearly detrended series (missing values interpolated)."""
    s = pd.Series(x).interpolate(limit_area="inside")
    s = s[s.first_valid_index() : s.last_valid_index()] if s.notna().any() else s.iloc[:0]
    y = s.to_numpy(dtype=float)
    out = np.full(max_lag + 1, np.nan)
    if len(y) < 3:
        return out
    t = np.arange(len(y))
    y = y - np.polyval(np.polyfit(t, y, 1), t)
    den = (y**2).sum()
    if den == 0:
        return out
    for k in range(min(max_lag, len(y) - 1) + 1):
        out[k] = (y[: len(y) - k] * y[k:]).sum() / den
    return out


def correlogram_peaks(x: np.ndarray, bin_minutes: int) -> dict:
    per_h = 60 / bin_minutes
    ac = autocorrelation(x, int(round(52 * per_h)))

    def peak(lo_h, hi_h):
        seg = ac[int(round(lo_h * per_h)) : int(round(hi_h * per_h)) + 1]
        return float(np.nanmax(seg)) if np.isfinite(seg).any() else np.nan

    n = int((~np.isnan(x)).sum())
    return dict(ac24=peak(20, 28), ri=peak(44, 52), ci=2 / np.sqrt(n) if n else np.nan)


def circular_window_means(profile: np.ndarray, length: int) -> np.ndarray:
    """Mean of each circular window of ``length`` minutes starting at every minute."""
    p = pd.Series(profile).interpolate(limit_direction="both").to_numpy()
    ext = np.concatenate([p, p[: length - 1]])
    c = np.concatenate([[0.0], np.cumsum(ext)])
    return (c[length : length + len(p)] - c[: len(p)]) / length


def relative_amplitude(profile: np.ndarray, s: RhythmSettings) -> dict:
    """RA, M10, L5 (counts/min) and their onsets (ZT h) from a 1440-min average day."""
    nan = dict(ra=np.nan, m10=np.nan, l5=np.nan, m10_onset_zt_h=np.nan, l5_onset_zt_h=np.nan)
    if np.isnan(profile).all():
        return nan
    m = circular_window_means(profile, int(round(s.m_hours * 60)))
    l = circular_window_means(profile, int(round(s.l_hours * 60)))
    mi, li = int(np.argmax(m)), int(np.argmin(l))
    m10, l5 = float(m[mi]), float(l[li])
    ra = (m10 - l5) / (m10 + l5) if (m10 + l5) > 0 else np.nan
    return dict(ra=ra, m10=m10, l5=l5, m10_onset_zt_h=mi / 60, l5_onset_zt_h=li / 60)


def rhythm_metrics(counts: pd.DataFrame, profiles: pd.DataFrame, light: LightSchedule,
                   s: RhythmSettings | None = None) -> pd.DataFrame:
    """IS, IV, RA, M10, L5 for each animal (columns of ``counts``)."""
    s = s or RhythmSettings()
    s.validate()
    values, position = bin_activity(counts, light, s)
    bins_per_day = MINUTES_PER_DAY // s.bin_minutes
    t_hours = np.arange(len(values)) * s.bin_minutes / 60
    rows = []
    for j, aid in enumerate(counts.columns):
        x = values[:, j]
        ra = relative_amplitude(profiles[aid].to_numpy(), s)
        p24, p12 = harmonic_power(x, t_hours, [24]), harmonic_power(x, t_hours, [12])
        ac = correlogram_peaks(x, s.bin_minutes)
        rows.append(
            {
                "animal_id": aid,
                "IS": interdaily_stability(x, position),
                "IV": intradaily_variability(x),
                "RA": ra["ra"],
                "M10_counts_per_min": ra["m10"],
                "L5_counts_per_min": ra["l5"],
                "M10_onset_zt_h": ra["m10_onset_zt_h"],
                "L5_onset_zt_h": ra["l5_onset_zt_h"],
                "LS_power_24h": p24,
                "LS_power_12h": p12,
                "LS_power_24h_12h": harmonic_power(x, t_hours, [24, 12]),
                "LS_fraction_12h": p12 / (p24 + p12) if np.isfinite(p24 + p12) and (p24 + p12) > 0 else np.nan,
                "AC_24h": ac["ac24"],
                "RI": ac["ri"],
                "AC_95ci": ac["ci"],
                "rhythm_days": float((~np.isnan(x)).sum() / bins_per_day),
            }
        )
    return pd.DataFrame(rows).set_index("animal_id")


# --------------------------------------------------------------------------- Rtivity-compatible
RTIVITY_MAX_MISSING_PER_DAY = 0.10


def _actcr_is(days: np.ndarray) -> float:
    """ActCR::IS on a (n_days x n_points) matrix."""
    v = days.ravel()
    den = ((v - v.mean()) ** 2).sum() / len(v)
    if den == 0:
        return np.nan
    xh = days.mean(axis=0)
    return float(((xh - v.mean()) ** 2).sum() / days.shape[1] / den)


def _actcr_iv(x: np.ndarray) -> float:
    """ActCR::IV on one day."""
    den = ((x - x.mean()) ** 2).sum() / len(x)
    if den == 0:
        return np.nan
    return float((np.diff(x) ** 2).sum() / (len(x) - 1) / den)


def _rtivity_ra(x: np.ndarray, m_len: int = 600, l_len: int = 300) -> float:
    """Rtivity RAmp on one day: right-aligned rolling means, not circular."""
    m = np.convolve(x, np.ones(m_len) / m_len, mode="valid").max()
    l = np.convolve(x, np.ones(l_len) / l_len, mode="valid").min()
    return float((m - l) / (m + l)) if (m + l) > 0 else np.nan


def rtivity_metrics(counts: pd.DataFrame, profiles: pd.DataFrame, light: LightSchedule) -> pd.DataFrame:
    """IS, IV and RA computed the way Rtivity does (Silva et al. 2022, via ActCR):

    * 1-minute data, complete days from lights-on to lights-on inside the window.
    * IS: ActCR::IS on the days x 1440 matrix.
    * IV and RA: computed for each day (ActCR::IV; M10 / L5 from rolling means inside the
      day, so windows cannot cross ZT24 -> ZT0) and then averaged over days. Days without
      any activity are skipped, as in Rtivity.
    * Rtivity does not accept missing data (it asks the user to impute them). Here, days
      with <= 10 % missing minutes are kept and their missing minutes are filled with the
      animal's average-day value at that ZT minute; days with more missing data are dropped.
    """
    idx = counts.index
    zt0 = (idx[0].hour * 60 + idx[0].minute - _minute_of_day(light.lights_on)) % MINUTES_PER_DAY
    skip = (-zt0) % MINUTES_PER_DAY
    x_all = counts.to_numpy(dtype=float)[skip:]
    n_days = len(x_all) // MINUTES_PER_DAY
    rows = []
    for j, aid in enumerate(counts.columns):
        prof = profiles[aid].to_numpy()
        days = []
        for d in range(n_days):
            x = x_all[d * MINUTES_PER_DAY : (d + 1) * MINUTES_PER_DAY, j].copy()
            miss = np.isnan(x)
            if miss.mean() > RTIVITY_MAX_MISSING_PER_DAY or np.isnan(prof[miss]).any():
                continue
            x[miss] = prof[miss]
            days.append(x)
        if not days:
            rows.append({"animal_id": aid, "IS_rtivity": np.nan, "IV_rtivity": np.nan, "RA_rtivity": np.nan, "rtivity_days": 0})
            continue
        mat = np.vstack(days)
        active = [d for d in mat if d.sum() > 0]
        rows.append(
            {
                "animal_id": aid,
                "IS_rtivity": _actcr_is(mat),
                "IV_rtivity": float(np.nanmean([_actcr_iv(d) for d in active])) if active else np.nan,
                "RA_rtivity": float(np.nanmean([_rtivity_ra(d) for d in active])) if active else np.nan,
                "rtivity_days": len(days),
            }
        )
    return pd.DataFrame(rows).set_index("animal_id")
