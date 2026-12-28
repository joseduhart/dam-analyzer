import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dam_analyzer.analysis import (
    AnalysisSettings,
    analyse,
    anticipation_index,
    asleep_mask,
    peak_phase,
    sleep_bouts,
    smooth_profile,
)
from dam_analyzer.experiment import Experiment
from dam_analyzer.lights import LightSchedule

START = pd.Timestamp("2024-03-26 09:00")  # = lights-on


def test_sleep_bouts_threshold_and_nan():
    x = np.array([1, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 0, 0, np.nan, 0, 0, 0, 0, 0, 0], dtype=float)
    starts, lengths = sleep_bouts(x, 5)
    assert list(starts) == [1, 15] and list(lengths) == [5, 6]  # 4 zeros: no bout; NaN breaks
    assert asleep_mask(len(x), starts, lengths).sum() == 11


def test_anticipation_index():
    prof = np.ones(1440)
    assert anticipation_index(prof, 0, 180, 360) == pytest.approx(0.0)  # flat = no anticipation
    prof[-180:] = 3  # 3x activity in the 3 h before lights-on (wraps to the end of the day)
    assert anticipation_index(prof, 0, 180, 360) == pytest.approx(540 / 720 - 0.5)


@pytest.mark.parametrize("peak_zt_min, target", [(30, 0), (-30, 0), (700, 720)])
def test_peak_phase_wraps(peak_zt_min, target):
    t = np.arange(1440)
    d = (t - peak_zt_min + 720) % 1440 - 720
    prof = 1 + 5 * np.exp(-0.5 * (d / 60) ** 2)
    sm = smooth_profile(prof, 3, 241)
    phase, prom = peak_phase(sm, target, 360, 120)
    assert (phase - peak_zt_min + 720) % 1440 - 720 == pytest.approx(0, abs=2)
    assert prom > 3


def _experiment(make_dam, counts, light=(9, 21), bad=()):
    e = Experiment()
    e.add_monitor(make_dam(monitor=1, start=str(START), minutes=len(counts), counts=counts, lights=light, bad=bad))
    e.light = LightSchedule(dt.time(light[0], 0), dt.time(light[1], 0))
    e.set_window(START, START + pd.Timedelta(minutes=len(counts)))
    e.groups.add_spec("A", 1, "1-4")
    return e


def test_analyse_known_pattern(make_dam):
    days = 3
    n = days * 1440
    c = np.ones((n, 32), dtype=int) * 2
    # channel 1: every night sleeps from 60 min after lights-off for 120 min
    for d in range(days):
        off = d * 1440 + 720
        c[off + 60 : off + 180, 0] = 0
    # channel 2: one 10-min bout every light phase, starting 30 min after lights-on
    for d in range(days):
        c[d * 1440 + 30 : d * 1440 + 40, 1] = 0
    e = _experiment(make_dam, c)
    r = analyse(e).set_index("animal_id")
    a = r.loc["M001C01"]
    assert a.sleep_min_per_day == pytest.approx(120)
    assert a.sleep_dark_min_per_dark_phase == pytest.approx(120)
    assert a.sleep_light_min_per_light_phase == pytest.approx(0)
    assert a.sleep_bouts_dark_per_dark_phase == pytest.approx(1)
    assert a.mean_bout_dark_min == pytest.approx(120)
    assert a.sleep_latency_lights_off_min == pytest.approx(60)
    assert a.activity_counts_per_day == pytest.approx(2 * (1440 - 120))
    assert a.waking_activity_counts_per_active_min == pytest.approx(2)
    b = r.loc["M001C02"]
    assert b.sleep_light_min_per_light_phase == pytest.approx(10)
    assert b.sleep_latency_lights_on_min == pytest.approx(30)
    assert np.isnan(b.mean_bout_dark_min)


def test_missing_data_does_not_bias_per_day(make_dam):
    n = 4 * 1440
    c = np.ones((n, 32), dtype=int)
    for d in range(4):
        c[d * 1440 + 800 : d * 1440 + 900, 0] = 0  # 100 min of sleep per day
    e = _experiment(make_dam, c, bad=[(1440, 2880)])  # one whole day missing
    r = analyse(e).set_index("animal_id")
    assert r.loc["M001C01", "valid_days"] == pytest.approx(3)
    assert r.loc["M001C01", "sleep_min_per_day"] == pytest.approx(100)


def test_photoperiod_14_10(make_dam):
    n = 3 * 1440
    c = np.ones((n, 32), dtype=int)
    e = _experiment(make_dam, c, light=(8, 22))
    e.light = LightSchedule(dt.time(8, 0), dt.time(22, 0))
    e.set_window(pd.Timestamp("2024-03-26 09:00"), pd.Timestamp("2024-03-29 09:00"))
    r = analyse(e)
    assert r["activity_light_counts_per_light_phase"].iloc[0] == pytest.approx(14 * 60)
    assert r["activity_dark_counts_per_dark_phase"].iloc[0] == pytest.approx(10 * 60)


def test_settings_validation():
    with pytest.raises(ValueError):
        AnalysisSettings(sg_frame_min=240).validate()
    with pytest.raises(ValueError):
        AnalysisSettings(anticipation_short_h=6, anticipation_long_h=3).validate()


def test_transition_probabilities():
    from dam_analyzer.analysis import transition_probabilities

    x = np.array([0, 0, 1, 1, 0, 0, 0, 2, np.nan, 0], dtype=float)
    # valid pairs: 0-0,0-1,1-1,1-0,0-0,0-0,0-2 ; inactive starts 5 (2 wake), active starts 2 (1 doze)
    pw, pdz = transition_probabilities(x)
    assert pw == pytest.approx(2 / 5) and pdz == pytest.approx(1 / 2)


def test_brief_awakenings():
    from dam_analyzer.analysis import brief_awakenings

    x = np.array([0] * 6 + [1] + [0] * 6 + [2, 3] + [0] * 6 + [1] * 4 + [0] * 6, dtype=float)
    starts, lengths = sleep_bouts(x, 5)
    assert len(starts) == 4
    assert list(brief_awakenings(x, starts, lengths, 1)) == [6]
    assert list(brief_awakenings(x, starts, lengths, 2)) == [6, 13]
    assert list(brief_awakenings(x, starts, lengths, 5)) == [6, 13, 21]
    x2 = x.copy()
    x2[6] = np.nan  # gap with missing data: bouts are split by NaN but it is not an awakening
    s2, l2 = sleep_bouts(x2, 5)
    assert 6 not in list(brief_awakenings(x2, s2, l2, 5))


def test_depth_and_fragmentation_in_analyse(make_dam):
    days = 2
    c = np.ones((days * 1440, 32), dtype=int)
    for d in range(days):
        off = d * 1440 + 720  # lights-off
        c[off : off + 20, 0] = 0          # light bout 20 min (dark phase)
        c[off + 21 : off + 61, 0] = 0     # 1-min awakening, then intermediate bout 40 min
        c[off + 100 : off + 190, 0] = 0   # deep bout 90 min
        c[d * 1440 + 60 : d * 1440 + 70, 0] = 0  # light-phase light bout 10 min
    e = _experiment(make_dam, c)
    r = analyse(e).set_index("animal_id").loc["M001C01"]
    assert r.depth_light_min_per_day == pytest.approx(30)
    assert r.depth_intermediate_min_per_day == pytest.approx(40)
    assert r.depth_deep_min_per_day == pytest.approx(90)
    assert r.depth_light_min_per_light_phase == pytest.approx(10)
    assert r.depth_deep_min_per_dark_phase == pytest.approx(90)
    assert r.deep_sleep_fraction == pytest.approx(90 / 160)
    assert r.brief_awakenings_per_day == pytest.approx(1)
    assert r.brief_awakenings_dark_per_h_sleep == pytest.approx(1 / (150 / 60))
    assert 0 < r.p_wake < 1 and 0 < r.p_doze < 1
    with pytest.raises(ValueError):
        AnalysisSettings(brief_awakening_max_min=6).validate()


def test_normalised_prominence_ignores_activity_level(make_dam):
    t = np.arange(3 * 1440) % 1440
    shape = 2 + 8 * np.exp(-0.5 * ((t - 700) / 80) ** 2) + 5 * np.exp(-0.5 * ((t - 60) / 80) ** 2)
    c = np.ones((len(t), 32), dtype=int)
    c[:, 0] = np.round(shape * 10)
    c[:, 1] = c[:, 0] * 3  # same pattern, three times the activity
    r = analyse(_experiment(make_dam, c)).set_index("animal_id")
    a, b = r.loc["M001C01"], r.loc["M001C02"]
    for peak in ("morning", "evening"):
        assert b[f"{peak}_peak_prominence"] == pytest.approx(3 * a[f"{peak}_peak_prominence"])
        assert b[f"{peak}_peak_prominence_norm"] == pytest.approx(a[f"{peak}_peak_prominence_norm"])
    mean = c[:, 0].mean()
    assert a.evening_peak_prominence_norm == pytest.approx(a.evening_peak_prominence / mean)
