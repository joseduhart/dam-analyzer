import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dam_analyzer.lights import LightSchedule
from dam_analyzer.rhythms import (
    RhythmSettings,
    bin_activity,
    interdaily_stability,
    intradaily_variability,
    relative_amplitude,
    rhythm_metrics,
)

LIGHT = LightSchedule(dt.time(9, 0), dt.time(21, 0))


def _frame(values, start="2024-03-26 09:00"):
    idx = pd.date_range(start, periods=len(values), freq="min")
    return pd.DataFrame({"A": np.asarray(values, dtype=float)}, index=idx)


def textbook_is_iv(x, p):
    n = len(x)
    m = x.mean()
    hourly = x.reshape(-1, p).mean(axis=0)
    is_ = n * ((hourly - m) ** 2).sum() / (p * ((x - m) ** 2).sum())
    iv = n * (np.diff(x) ** 2).sum() / ((n - 1) * ((x - m) ** 2).sum())
    return is_, iv


def test_perfectly_repeated_days_is_one():
    day = np.repeat(np.r_[np.full(12, 3.0), np.full(12, 1.0)], 60)
    counts = _frame(np.tile(day, 5))
    values, pos = bin_activity(counts, LIGHT, RhythmSettings())
    assert values.shape == (120, 1) and pos[0] == 0
    assert interdaily_stability(values[:, 0], pos) == pytest.approx(1.0)


def test_matches_textbook_formulas_on_random_data():
    rng = np.random.default_rng(1)
    x_hourly = rng.poisson(30, size=24 * 6).astype(float)
    pos = np.arange(len(x_hourly)) % 24
    is_ref, iv_ref = textbook_is_iv(x_hourly, 24)
    assert interdaily_stability(x_hourly, pos) == pytest.approx(is_ref)
    assert intradaily_variability(x_hourly) == pytest.approx(iv_ref)


def test_iv_reference_values():
    assert intradaily_variability(np.tile([10.0, 0.0], 24 * 3)) == pytest.approx(4.0)  # alternating hours
    noise = np.random.default_rng(0).normal(size=20000)
    assert intradaily_variability(noise) == pytest.approx(2.0, abs=0.05)  # white noise
    assert intradaily_variability(np.sin(np.arange(24 * 10) * 2 * np.pi / 24)) < 0.1  # smooth rhythm


def test_bins_align_to_lights_on_and_drop_partial():
    counts = _frame(np.ones(3 * 1440), start="2024-03-26 09:30")
    values, pos = bin_activity(counts, LIGHT, RhythmSettings())
    assert pos[0] == 1  # first full bin is ZT1-2 (10:00-11:00)
    assert np.allclose(values, 60)


def test_missing_bins():
    x = np.ones(2 * 1440)
    x[100:140] = np.nan  # 40 of 60 minutes missing in bin 1 -> missing bin
    x[200:210] = np.nan  # 10 missing in bin 3 -> still valid, rescaled
    values, _ = bin_activity(_frame(x), LIGHT, RhythmSettings(min_valid_fraction=0.8))
    assert np.isnan(values[1, 0]) and values[3, 0] == pytest.approx(60)


def test_relative_amplitude_known_profile():
    prof = np.ones(1440)
    prof[600:1200] = 5.0  # 10 h at 5 counts/min starting ZT10
    prof[1300:1440] = 0.0
    prof[0:160] = 0.0  # 5 h at 0 crossing ZT24 -> ZT0
    r = relative_amplitude(prof, RhythmSettings())
    assert r["m10"] == pytest.approx(5) and r["l5"] == pytest.approx(0)
    assert r["ra"] == pytest.approx(1)
    assert r["m10_onset_zt_h"] == pytest.approx(10)
    assert r["l5_onset_zt_h"] == pytest.approx(1300 / 60)


def test_rhythm_metrics_frame():
    day = np.repeat(np.r_[np.full(12, 3.0), np.full(12, 1.0)], 60)
    counts = _frame(np.tile(day, 4))
    prof = pd.DataFrame({"A": day})
    out = rhythm_metrics(counts, prof, LIGHT)
    assert out.loc["A", "IS"] == pytest.approx(1)
    assert out.loc["A", "RA"] == pytest.approx((3 - 1) / (3 + 1))
    assert out.loc["A", "rhythm_days"] == pytest.approx(4)


def test_bin_size_validation():
    with pytest.raises(ValueError):
        RhythmSettings(bin_minutes=50).validate()


def _actcr_reference(days):
    """Direct transcription of ActCR::IS / IV and Rtivity RAmp for comparison."""
    v = days.ravel()
    xh = days.mean(axis=0)
    is_ = (((xh - v.mean()) ** 2).sum() / days.shape[1]) / (((v - v.mean()) ** 2).sum() / len(v))
    ivs, ras = [], []
    for x in days:
        ivs.append(((np.diff(x) ** 2).sum() / (len(x) - 1)) / (((x - x.mean()) ** 2).sum() / len(x)))
        m = pd.Series(x).rolling(600).mean().dropna().max()
        l = pd.Series(x).rolling(300).mean().dropna().min()
        ras.append((m - l) / (m + l))
    return is_, np.mean(ivs), np.mean(ras)


def test_rtivity_metrics_match_reference():
    from dam_analyzer.rhythms import rtivity_metrics

    rng = np.random.default_rng(3)
    base = np.repeat(np.r_[np.full(12, 3.0), np.full(12, 1.0)], 60)
    data = rng.poisson(np.tile(base, 4)).astype(float)
    counts = _frame(data, start="2024-03-26 08:00")  # starts 1 h before lights-on: first hour dropped
    prof = pd.DataFrame({"A": counts["A"].groupby((np.arange(len(data)) + 23 * 60) % 1440).mean().to_numpy()})
    out = rtivity_metrics(counts, prof, LIGHT)
    days = data[60 : 60 + 3 * 1440].reshape(3, 1440)
    ref = _actcr_reference(days)
    assert out.loc["A", "rtivity_days"] == 3
    assert out.loc["A", ["IS_rtivity", "IV_rtivity", "RA_rtivity"]].to_numpy() == pytest.approx(ref)


def test_rtivity_missing_days():
    from dam_analyzer.rhythms import rtivity_metrics

    data = np.tile(np.repeat(np.r_[np.full(12, 3.0), np.full(12, 1.0)], 60), 3)
    data[100:150] = np.nan  # day 1: 50 missing minutes (< 10 %) -> imputed, kept
    data[1440:1440 + 500] = np.nan  # day 2: 500 missing minutes -> dropped
    counts = _frame(data)
    prof = pd.DataFrame({"A": np.repeat(np.r_[np.full(12, 3.0), np.full(12, 1.0)], 60)})
    out = rtivity_metrics(counts, prof, LIGHT)
    assert out.loc["A", "rtivity_days"] == 2
    assert out.loc["A", "IS_rtivity"] == pytest.approx(1.0)


def test_harmonic_power():
    from dam_analyzer.rhythms import harmonic_power

    t = np.arange(24 * 6, dtype=float)  # 6 days, hourly
    x = 5 + 2 * np.cos(2 * np.pi * t / 24)
    assert harmonic_power(x, t, [24]) == pytest.approx(1.0)
    assert harmonic_power(x, t, [12]) == pytest.approx(0.0, abs=1e-12)
    bimodal = 5 + np.cos(2 * np.pi * t / 24) + np.cos(2 * np.pi * t / 12)
    assert harmonic_power(bimodal, t, [24]) == pytest.approx(0.5)
    assert harmonic_power(bimodal, t, [12]) == pytest.approx(0.5)
    assert harmonic_power(bimodal, t, [24, 12]) == pytest.approx(1.0)
    gappy = x.copy()
    gappy[30:40] = np.nan
    assert harmonic_power(gappy, t, [24]) == pytest.approx(1.0)


def test_sum_of_all_harmonics_equals_is():
    from dam_analyzer.rhythms import harmonic_power

    rng = np.random.default_rng(5)
    x = rng.poisson(20, size=24 * 7).astype(float)
    t = np.arange(len(x), dtype=float)
    pos = np.arange(len(x)) % 24
    periods = [24 / k for k in range(1, 12)]  # all harmonics except Nyquist
    total = harmonic_power(x, t, periods)
    # IS includes the Nyquist component (period 2 h); add it as a cosine-only term
    y = x - x.mean()
    nyquist_part = (np.dot(y, (-1.0) ** t) ** 2 / len(x)) / (y**2).sum()
    assert total + nyquist_part == pytest.approx(interdaily_stability(x, pos))


def test_correlogram_peaks():
    from dam_analyzer.rhythms import correlogram_peaks

    t = np.arange(24 * 6)
    x = 10 + 5 * np.cos(2 * np.pi * t / 24)
    p = correlogram_peaks(x, 60)
    assert p["ac24"] > 0.7 and p["ri"] > 0.5 and p["ac24"] > p["ri"]
    noise = np.random.default_rng(2).normal(size=24 * 6)
    q = correlogram_peaks(noise, 60)
    assert abs(q["ri"]) < 0.4 and q["ci"] == pytest.approx(2 / np.sqrt(len(noise)))
