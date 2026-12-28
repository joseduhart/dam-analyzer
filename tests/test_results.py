import datetime as dt

import numpy as np
import pandas as pd
import pytest

from dam_analyzer.analysis import analyse, export_results_csv
from dam_analyzer.experiment import Experiment
from dam_analyzer.groups import GroupSet
from dam_analyzer.lights import LightSchedule
from dam_analyzer.qc import run_qc_blocks
from dam_analyzer.results import full_results

START = pd.Timestamp("2024-03-26 09:00")
DAY = pd.Timedelta(days=1)


@pytest.fixture
def table(make_dam):
    rng = np.random.default_rng(0)
    c = rng.poisson(2, size=(8 * 1440, 32))
    c[c == 0] = 1
    c[3 * 1440 + 100 :, 0] = 0  # channel 1: last active minute = day 3 + 99 min
    c[:, 1] = 0  # channel 2: empty
    e = Experiment()
    e.add_monitor(make_dam("m.txt", monitor=1, start=str(START), minutes=len(c), counts=c))
    e.light = LightSchedule(dt.time(9), dt.time(21))
    e.groups.add_spec("A", 1, "1-5")
    e.groups.info = {"A": {"genotype": "w1118", "sex": "F", "diet": "2%"}}
    e.set_window(START, START + 8 * DAY)
    e.set_blocks([(f"B{i + 1}", START + 2 * i * DAY, START + 2 * (i + 1) * DAY) for i in range(4)])
    e.qc = run_qc_blocks(e)
    e.excluded_manual = {"B1": {"M001C03"}}
    e.survival_excluded = {"M001C01"}
    return full_results(e, analyse(e), age_at_start_days=5, experiment="2")


def test_every_animal_in_every_block(table):
    assert len(table) == 4 * 5 and not table.duplicated(["block", "animal_id"]).any()
    assert table["individual_id"].iloc[0] == "2_M001C01"


def test_status_exclusion_and_empty_metrics(table):
    t = table.set_index(["block", "animal_id"])
    c1 = t.xs("M001C01", level="animal_id")
    assert c1["alive"].tolist() == [1, 0, 0, 0]
    assert c1["sleep_min_per_day"].notna().tolist() == [True, False, False, False]
    assert (c1["survival_excluded"] == 1).all()
    assert t.loc[("B1", "M001C03"), "manually_excluded"] == 1 and t.loc[("B1", "M001C03"), "alive"] == 1
    assert np.isnan(t.loc[("B1", "M001C03"), "IS"]) and t.loc[("B2", "M001C03"), "manually_excluded"] == 0
    c2 = t.xs("M001C02", level="animal_id")
    assert (c2["status"] == "empty").all() and c2["alive"].isna().all() and c2["death_observed"].isna().all()


def test_ages(table):
    c1 = table[table["animal_id"] == "M001C01"]
    age = 5 + 3 + 99 / 1440
    assert c1["age_at_death"].to_numpy() == pytest.approx([age] * 4)
    assert c1["age_block_start"].tolist() == [5, 7, 9, 11] and c1["age_block_end"].tolist() == [7, 9, 11, 13]
    assert c1["days_to_death"].iloc[0] == pytest.approx(age - 7) and c1["days_to_death"].iloc[1:].isna().all()
    c4 = table[table["animal_id"] == "M001C04"]  # alive at the end of the recording: censored
    assert (c4["death_observed"] == 0).all() and c4["age_at_death"].isna().all()
    assert c4["age_at_censoring"].iloc[0] == pytest.approx(5 + 8 - 1 / 1440)


def test_csv_has_empty_cells(table, tmp_path):
    export_results_csv(table, tmp_path / "r.csv")
    text = (tmp_path / "r.csv").read_text()
    assert "nan" not in text.lower().replace("animal", "") and "<NA>" not in text
    back = pd.read_csv(tmp_path / "r.csv")
    assert set(back["alive"].dropna()) == {0, 1} and pd.api.types.is_numeric_dtype(back["IS"])


def test_group_info(table, tmp_path):
    assert (table["genotype"] == "w1118").all() and (table["sex"] == "F").all() and (table["diet"] == "2%").all()
    g = GroupSet()
    g.add_spec("A", 1, "1-2")
    g.add_spec("B", 1, "3")
    g.info = {"A": {"genotype": "per⁰¹", "sex": "M", "diet": ""}}
    g.save_json(tmp_path / "g.json")
    back = GroupSet.load_json(tmp_path / "g.json")
    assert back.info_of("A", "genotype") == "per⁰¹" and back.info_of("B", "sex") == ""
    (tmp_path / "old.json").write_text('{"version": 1, "groups": {"A": ["M001C01"]}}')
    assert GroupSet.load_json(tmp_path / "old.json").info == {}
