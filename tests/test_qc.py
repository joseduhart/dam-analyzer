import numpy as np
import pandas as pd
import pytest

from dam_analyzer.experiment import Experiment
from dam_analyzer.qc import QCSettings, export_qc_csv, run_qc, run_qc_blocks, summarize

START = pd.Timestamp("2024-03-26 00:00")


def _exp(make_dam, counts, bad=(), window_minutes=None, name="m.txt"):
    e = Experiment()
    e.add_monitor(make_dam(name, monitor=1, start=str(START), minutes=len(counts), counts=counts, bad=bad))
    end = START + pd.Timedelta(minutes=window_minutes or len(counts))
    e.set_window(START, end)
    return e


def _counts(minutes, seed=0):
    rng = np.random.default_rng(seed)
    c = rng.poisson(3, size=(minutes, 32))
    c[c == 0] = 1  # every animal active every minute unless we say otherwise
    return c


def test_dead_time_is_last_activity(make_dam):
    c = _counts(4 * 1440)
    c[2000:, 0] = 0  # channel 1 dies after minute 1999
    q = run_qc(_exp(make_dam, c), QCSettings(inactivity_hours=24)).set_index("animal_id")
    assert q.loc["M001C01", "status"] == "dead"
    assert q.loc["M001C01", "time_of_death"] == START + pd.Timedelta(minutes=1999)
    assert (q.drop("M001C01")["status"] == "alive").all()


def test_missing_minutes_are_neutral(make_dam):
    c = _counts(4 * 1440)
    c[2000:, 0] = 0
    # a 3-hour monitor failure inside the inactivity: does not break the run
    q = run_qc(_exp(make_dam, c, bad=[(3000, 3180)])).set_index("animal_id")
    assert q.loc["M001C01", "status"] == "dead"
    assert q.loc["M001C01", "final_inactivity_h"] == pytest.approx((4 * 1440 - 2000 - 180) / 60)


def test_dead_before_window_dies_at_window_start(make_dam):
    c = _counts(3 * 1440)
    c[:, 4] = 0
    q = run_qc(_exp(make_dam, c)).set_index("animal_id")
    assert q.loc["M001C05", "status"] == "dead"
    assert q.loc["M001C05", "time_of_death"] == START
    assert "no activity in block" in q.loc["M001C05", "notes"]


def test_revival_is_alive_but_noted(make_dam):
    c = _counts(4 * 1440)
    c[100:100 + 30 * 60, 2] = 0  # 30 h of inactivity, then moves again
    q = run_qc(_exp(make_dam, c), QCSettings(inactivity_hours=24)).set_index("animal_id")
    assert q.loc["M001C03", "status"] == "alive"
    assert "moved again" in q.loc["M001C03", "notes"]


def test_look_past_window(make_dam):
    c = _counts(4 * 1440)
    c[2 * 1440 - 5 * 60:, 0] = 0  # stops 5 h before the window end
    window = 2 * 1440
    q = run_qc(_exp(make_dam, c, window_minutes=window), QCSettings(look_past_window=True)).set_index("animal_id")
    assert q.loc["M001C01", "status"] == "dead"
    assert "confirmed with data after block end" in q.loc["M001C01", "notes"]
    q2 = run_qc(_exp(make_dam, c, window_minutes=window, name="n.txt"), QCSettings(look_past_window=False)).set_index("animal_id")
    assert q2.loc["M001C01", "status"] == "alive"  # 5 h < possible-death threshold (12 h)


def test_possibly_dead_when_data_end(make_dam):
    c = _counts(3 * 1440)
    c[-14 * 60:, 0] = 0  # 14 h of inactivity until the recording ends
    q = run_qc(_exp(make_dam, c)).set_index("animal_id")
    assert q.loc["M001C01", "status"] == "possibly dead"


def test_outliers_per_group(make_dam):
    c = _counts(2 * 1440)
    c[:, 10] = c[:, 10] * 20  # one hyperactive animal
    e = _exp(make_dam, c)
    e.groups.add_spec("A", 1, "1-16")
    e.groups.add_spec("B", 1, "17-32")
    q = run_qc(e).set_index("animal_id")
    assert q.loc["M001C11", "outlier"] == "high"
    assert (q.drop("M001C11")["outlier"] == "").all()


def test_exclusions_and_export(make_dam, tmp_path):
    c = _counts(3 * 1440)
    c[1000:, 0] = 0
    e = _exp(make_dam, c)
    e.qc = run_qc_blocks(e)
    e.excluded_manual = {"Window": {"M001C02"}}
    animals = e.analysis_animals("Window")
    assert "M001C01" not in animals and "M001C02" not in animals and len(animals) == 30
    s = summarize(e.qc, e.excluded_manual)
    assert s.loc[0, "dead"] == 1 and s.loc[0, "manually_excluded"] == 1 and s.loc[0, "analysed"] == 30
    export_qc_csv(e.qc, e.excluded_manual, tmp_path / "qc.csv")
    out = pd.read_csv(tmp_path / "qc.csv").set_index("animal_id")
    assert out.loc["M001C01", "exclusion_reason"] == "dead"
    assert out.loc["M001C02", "exclusion_reason"] == "manual"
    assert out.loc["M001C01", "time_of_death"] == "2024-03-26 16:39"
    assert "block_start" in out.columns and "setting_inactivity_hours" in out.columns


def test_blocks_are_independent(make_dam):
    c = _counts(4 * 1440)
    c[2 * 1440 + 100 :, 0] = 0  # channel 1 dies during day 3
    e = _exp(make_dam, c)
    e.set_blocks([("Early", START, START + pd.Timedelta(days=2)), ("Late", START + pd.Timedelta(days=2), START + pd.Timedelta(days=4))])
    e.qc = run_qc_blocks(e)
    q = e.qc.set_index(["block", "animal_id"])
    assert q.loc[("Early", "M001C01"), "status"] == "alive"  # confirmed alive: moves at the start of day 3
    assert q.loc[("Late", "M001C01"), "status"] == "dead"
    e.excluded_manual = {"Early": {"M001C05"}}
    assert "M001C05" not in e.analysis_animals("Early") and "M001C05" in e.analysis_animals("Late")
    assert "M001C01" in e.analysis_animals("Early") and "M001C01" not in e.analysis_animals("Late")
