import datetime as dt
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dam_analyzer.dam_io import animal_id, load_dam_file
from dam_analyzer.experiment import MAX_MONITORS, Experiment
from dam_analyzer.groups import GroupSet, channels_to_spec, parse_channel_spec
from dam_analyzer.lights import LightSchedule, infer_light_schedule


def test_basic_load(make_dam):
    m = load_dam_file(make_dam(minutes=1000))
    assert m.monitor_id == 7
    assert m.counts.shape == (1000, 32)
    assert m.counts.index[0] == pd.Timestamp("2024-03-26 11:14")
    assert m.n_valid_minutes == 1000 and m.missing_fraction == 0


def test_invalid_status_is_missing_not_zero(make_dam):
    m = load_dam_file(make_dam(minutes=500, bad=[(300, 500)]))
    assert m.counts.iloc[:300].notna().all().all()
    assert m.counts.iloc[300:].isna().all().all()
    assert m.valid_span[1] == m.index[299]
    runs = m.missing_runs()
    assert len(runs) == 1 and runs.minutes.iloc[0] == 200


def test_gaps_and_odd_seconds(make_dam):
    m = load_dam_file(make_dam(minutes=100, drop=[50, 51, 52], odd_seconds=[10, 20]))
    assert len(m.index) == 100  # complete grid
    assert m.status.iloc[50:53].eq(0).all()
    assert m.counts.iloc[50:53].isna().all().all()
    assert m.counts.iloc[10].notna().all() and m.counts.iloc[20].notna().all()


def test_month_parsing_covers_all_months(make_dam):
    for start in ["2024-01-31 23:00", "2024-08-31 23:00", "2024-12-31 23:00"]:
        m = load_dam_file(make_dam(start=start, minutes=120))
        assert m.index[0] == pd.Timestamp(start)


def test_light_inference_and_zt(make_dam):
    m = load_dam_file(make_dam(minutes=4 * 1440, lights=(8, 22)))  # 14:10
    sched = infer_light_schedule([m])
    assert sched.lights_on == dt.time(8, 0) and sched.lights_off == dt.time(22, 0)
    assert sched.label == "LD 14:10"
    zt = sched.zt_hours(pd.DatetimeIndex(["2024-03-27 08:00", "2024-03-27 22:00", "2024-03-27 07:00"]))
    assert list(zt) == [0.0, 14.0, 23.0]


def test_light_schedule_rejects_equal_times():
    with pytest.raises(ValueError):
        LightSchedule(dt.time(9, 0), dt.time(9, 0))


def test_channel_specs():
    assert parse_channel_spec("1-3, 5; 7") == [1, 2, 3, 5, 7]
    assert channels_to_spec([1, 2, 3, 5, 7, 8]) == "1-3, 5, 7-8"
    for bad in ["0", "33", "5-2", "a"]:
        with pytest.raises(ValueError):
            parse_channel_spec(bad)


def test_groups_no_overlap_and_roundtrip(tmp_path):
    g = GroupSet()
    g.add_spec("Control", 82, "1-16")
    g.add_spec("Exp", 82, "17-32")
    with pytest.raises(ValueError):
        g.add_spec("Other", 82, "16-18")
    g.save_json(tmp_path / "g.json")
    g2 = GroupSet.load_json(tmp_path / "g.json")
    assert g2.names == ["Control", "Exp"] and g2.ids("Exp")[0] == animal_id(82, 17)
    assert g2.spec_rows() == [("Control", 82, "1-16"), ("Exp", 82, "17-32")]


def test_window_and_warnings(make_dam):
    e = Experiment()
    e.add_monitor(make_dam("a.txt", monitor=1, minutes=2000))
    e.add_monitor(make_dam("b.txt", monitor=2, minutes=2000, bad=[(1500, 2000)]))
    assert e.common_valid_span() == (pd.Timestamp("2024-03-26 11:14"), pd.Timestamp("2024-03-26 11:14") + pd.Timedelta(minutes=1500))
    e.set_window(pd.Timestamp("2024-03-26 12:00"), pd.Timestamp("2024-03-27 15:00"))
    cov = e.window_coverage().set_index("monitor")
    assert cov.loc[1, "valid_fraction"] == 1.0 and cov.loc[2, "valid_fraction"] < 1.0
    warns = e.window_warnings()
    assert len(warns) == 1 and "Monitor 2" in warns[0]
    e.groups.add_spec("A", 1, "1-2")
    e.groups.add_spec("B", 2, "1")
    c = e.window_counts()
    assert list(c.columns) == ["M001C01", "M001C02", "M002C01"]
    assert len(c) == 1620 and c["M001C01"].notna().all() and c["M002C01"].isna().any()
    with pytest.raises(ValueError):
        e.set_window(pd.Timestamp("2024-03-27"), pd.Timestamp("2024-03-26"))


def test_duplicate_monitor_and_limit(make_dam):
    e = Experiment()
    e.add_monitor(make_dam("a.txt", monitor=1, minutes=50))
    with pytest.raises(ValueError):
        e.add_monitor(make_dam("b.txt", monitor=1, minutes=50))
    for i in range(2, MAX_MONITORS + 1):
        e.add_monitor(make_dam(f"m{i}.txt", monitor=i, minutes=50))
    with pytest.raises(ValueError):
        e.add_monitor(make_dam("extra.txt", monitor=99, minutes=50))


@pytest.mark.skipif("DAM_EXAMPLE_DIR" not in os.environ, reason="set DAM_EXAMPLE_DIR to run on real files")
def test_real_files():
    base = Path(os.environ["DAM_EXAMPLE_DIR"])
    m = load_dam_file(base / "Monitor82.txt")
    assert m.monitor_id == 82
    assert m.valid_span[1] == pd.Timestamp("2024-05-29 10:27")  # monitor stopped responding
    assert m.counts.loc["2024-06-01"].isna().all().all()


def test_split_window_evenly(make_dam):
    e = Experiment()
    e.add_monitor(make_dam(minutes=10 * 1440))  # starts 2024-03-26 11:14
    e.light = LightSchedule(dt.time(9, 0), dt.time(21, 0))
    e.set_window(pd.Timestamp("2024-03-26 11:14"), pd.Timestamp("2024-04-05 11:14"))
    blocks = e.split_window_evenly(3)
    assert blocks[0][1] == pd.Timestamp("2024-03-27 09:00")  # first lights-on
    assert [(b[2] - b[1]).days for b in blocks] == [3, 3, 3]
    e.set_blocks(blocks)
    assert [b.name for b in e.analysis_blocks()] == ["Block 1", "Block 2", "Block 3"]
    assert e.block_warnings(e.analysis_blocks()[0]) == []
    with pytest.raises(ValueError):
        e.split_window_evenly(20)
    with pytest.raises(ValueError):
        e.set_blocks([("A", blocks[0][1], blocks[0][2]), ("A", blocks[1][1], blocks[1][2])])
    e.set_blocks([("Odd", pd.Timestamp("2024-03-27 10:00"), pd.Timestamp("2024-03-28 22:00"))])
    w = e.block_warnings(e.analysis_blocks()[0])
    assert any("whole number" in x for x in w) and any("lights-on" in x for x in w)
