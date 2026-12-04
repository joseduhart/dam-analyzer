import datetime as dt

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from dam_analyzer import plots as P
from dam_analyzer.analysis import analyse
from dam_analyzer.experiment import Experiment
from dam_analyzer.lights import LightSchedule
from dam_analyzer.qc import QCSettings, run_qc, run_qc_blocks
from dam_analyzer.survival import kaplan_meier, logrank, median_survival, survival_summary, survival_table

START = pd.Timestamp("2024-03-26 09:00")


def _counts(days, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.poisson(2, size=(days * 1440, 32))
    c[c == 0] = 1
    return c


def _exp(make_dam, c, name="m.txt", monitor=1):
    e = Experiment()
    e.add_monitor(make_dam(name, monitor=monitor, start=str(START), minutes=len(c), counts=c))
    e.light = LightSchedule(dt.time(9, 0), dt.time(21, 0))
    e.set_window(START, START + pd.Timedelta(minutes=len(c)))
    return e


def test_single_count_after_long_inactivity_is_artefact(make_dam):
    c = _counts(6)
    c[1000:, 0] = 0
    c[5 * 1440, 0] = 1  # one count four days later (e.g. handling)
    c[1000:, 1] = 0
    c[5 * 1440 : 5 * 1440 + 30, 1] = 1  # 30 active minutes: real reactivation
    q = run_qc(_exp(make_dam, c), QCSettings(revival_min_active=10)).set_index("animal_id")
    assert q.loc["M001C01", "status"] == "dead"
    assert q.loc["M001C01", "time_of_death"] == START + pd.Timedelta(minutes=999)
    assert "ignored as artefact" in q.loc["M001C01", "notes"]
    assert "moved again" in q.loc["M001C02", "notes"]
    assert q.loc["M001C02", "status"] == "possibly dead"  # < 24 h of data left after reactivating


def test_kaplan_meier_and_median():
    km = kaplan_meier(np.array([1, 2, 2, 3, 4]), np.array([1, 1, 0, 1, 0]))
    # S(1)=4/5, S(2)=4/5*3/4=0.6, S(3)=0.6*1/2=0.3
    assert km.set_index("time")["survival"].to_dict() == pytest.approx({1: 0.8, 2: 0.6, 3: 0.3, 4: 0.3})
    assert median_survival(km) == 3


def test_logrank_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    if not hasattr(stats, "logrank"):
        pytest.skip("scipy without logrank")
    rng = np.random.default_rng(4)
    ta, tb = rng.exponential(30, 40), rng.exponential(45, 40)
    ea, eb = (rng.random(40) > 0.2).astype(int), (rng.random(40) > 0.2).astype(int)
    stat, df, p = logrank(np.r_[ta, tb], np.r_[ea, eb], np.array(["a"] * 40 + ["b"] * 40))
    ref = stats.logrank(stats.CensoredData(uncensored=ta[ea == 1], right=ta[ea == 0]),
                        stats.CensoredData(uncensored=tb[eb == 1], right=tb[eb == 0]))
    assert p == pytest.approx(ref.pvalue, rel=1e-6)
    assert df == 1


def test_survival_table(make_dam):
    c = _counts(4)
    c[:, 2] = 0  # empty channel
    c[2000:, 0] = 0  # dies at minute 1999
    e = _exp(make_dam, c)
    e.groups.add_spec("A", 1, "1-3")
    tab = survival_table(e, QCSettings(), age_at_start_days=5).set_index("animal_id")
    assert tab.loc["M001C03", "status"] == "empty"
    assert tab.loc["M001C01", "event"] == 1
    assert tab.loc["M001C01", "age_days"] == pytest.approx(5 + 1999 / 1440)
    assert tab.loc["M001C02", "event"] == 0  # alive at the end: censored
    summ = survival_summary(tab.reset_index())
    assert summ["medians"].loc[0, "n"] == 2


def test_all_plots_draw(make_dam):
    c = _counts(6)
    c[3000:, 5] = 0
    e = _exp(make_dam, c)
    e.groups.add_spec("A", 1, "1-16")
    e.groups.add_spec("B", 1, "17-32")
    e.set_blocks([("W1", START, START + pd.Timedelta(days=3)), ("W2", START + pd.Timedelta(days=3), START + pd.Timedelta(days=6))])
    e.qc = run_qc_blocks(e)
    r = analyse(e)
    b = e.analysis_blocks()[0]
    tab = survival_table(e)
    calls = [
        lambda f: P.plot_over_days(f, e, b, "activity"),
        lambda f: P.plot_over_days(f, e, b, "sleep"),
        lambda f: P.plot_average_day(f, e, b, "sleep"),
        lambda f: P.plot_actograms(f, e, b),
        lambda f: P.plot_spaghetti(f, e, b, 10, True),
        lambda f: P.plot_boxplot(f, e, r, "IS"),
        lambda f: P.plot_bout_onsets(f, e, b),
        lambda f: P.plot_hypnogram(f, e, b, 1, None),
        lambda f: P.plot_survival(f, e, survival_summary(tab)),
    ]
    for call in calls:
        f = Figure()
        call(f)
        f.canvas.draw() if hasattr(f.canvas, "draw") else None
        assert f.axes
    data = P.plot_spaghetti(Figure(), e, b, 30, True)
    assert data.shape == (48, 1 + 2 * 4)  # zt + (3 days + average) x 2 groups


def test_survival_user_exclusions(make_dam):
    c = _counts(4)
    c[2000:, 0] = 0
    c[3000:, 1] = 0
    e = _exp(make_dam, c)
    e.groups.add_spec("A", 1, "1-4")
    tab = survival_table(e, QCSettings(), excluded={"M001C02"})
    assert tab.set_index("animal_id").loc["M001C02", "excluded"]
    summ = survival_summary(tab)
    assert summ["medians"].loc[0, "n"] == 3 and summ["medians"].loc[0, "deaths"] == 1


def test_self_test_runs():
    from dam_analyzer.selftest import run

    assert run() == 0
