"""Full results table: one row per animal and block, analysed or not.

``analysis.analyse`` returns only the analysed animals. ``full_results`` adds every other
animal (dead, manually excluded, empty channel, no data) with its analysis columns empty,
plus these columns:

* ``experiment``, ``individual_id``: experiment name typed by the user and a label that is
  unique across experiments (``<experiment>_<animal_id>``).
* ``genotype``, ``sex``, ``diet``: optional description of the animal's group.
* ``status``: alive / dead / possibly dead / no data (block QC), or ``empty`` for a channel
  without any activity in the whole recording.
* ``alive``: 1 = alive at the end of the block, 0 = dead by then; empty if unknown (empty
  channel, or monitor without data in the block and death not recorded).
* ``manually_excluded``: 1 = excluded by the user in this block. ``survival_excluded``: 1 =
  excluded by the user from the survival analysis (its age at death is still reported).
* ``age_block_start`` / ``age_block_end``: age in days (age at the start of the recording +
  days since the earliest valid minute of all monitors, as in the survival curves).
* ``age_at_death``: from the whole recording, repeated in every block; empty if the death was
  not observed. ``death_observed``: 1 = death recorded, 0 = censored, in which case
  ``age_at_censoring`` is the last age at which the animal is known to be alive.
* ``days_to_death`` = ``age_at_death`` - ``age_block_end``; only for animals alive at the end
  of the block. The end is the reference because the block's measures are only complete then.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .experiment import Experiment
from .groups import INFO_FIELDS
from .qc import ALIVE, DEAD, NO_DATA, POSSIBLY_DEAD, QCSettings
from .survival import survival_table

FLAG_COLUMNS = ["alive", "manually_excluded", "survival_excluded", "death_observed"]


def full_results(exp: Experiment, analysed: pd.DataFrame, qc_settings: QCSettings | None = None,
                 age_at_start_days: float = 0.0, experiment: str = "") -> pd.DataFrame:
    """Combine the analysis of the included animals with the status, exclusions and
    survival data of every animal in every block."""
    if exp.qc is None:
        raise ValueError("Run the QC first")
    day = pd.Timedelta(days=1)
    experiment = experiment.strip()
    surv = survival_table(exp, qc_settings, age_at_start_days)
    origin = surv.attrs["origin"]
    surv = surv.set_index("animal_id")

    df = exp.qc[["block", "block_start", "block_end", "animal_id", "monitor", "channel", "group", "status"]].copy()
    s = surv.reindex(df["animal_id"]).reset_index(drop=True)
    df = df.reset_index(drop=True)
    empty = s["status"] == "empty"
    died = s["event"] == 1
    df.loc[empty, "status"] = "empty"

    alive = pd.Series(np.nan, index=df.index)
    alive[df["status"].isin([ALIVE, POSSIBLY_DEAD])] = 1
    alive[df["status"] == DEAD] = 0
    alive[(df["status"] == NO_DATA) & died & (s["time"] < df["block_end"])] = 0

    age_end = (df["block_end"] - origin) / day + age_at_start_days
    age_death = s["age_days"].where(died)
    to_death = (age_death - age_end).where(alive == 1)
    df["alive"] = alive
    df["manually_excluded"] = [int(a in exp.excluded_manual.get(b, set())) for b, a in zip(df["block"], df["animal_id"])]
    df["survival_excluded"] = df["animal_id"].isin(exp.survival_excluded).astype(int)
    df["age_block_start"] = (df["block_start"] - origin) / day + age_at_start_days
    df["age_block_end"] = age_end
    df["age_at_death"] = age_death
    df["days_to_death"] = to_death.where(to_death >= 0)
    df["death_observed"] = s["event"]
    df["age_at_censoring"] = s["age_days"].where(s["event"] == 0)
    for c in FLAG_COLUMNS:
        df[c] = df[c].astype("Int64")
    df["lights_on"] = exp.light.lights_on.strftime("%H:%M")
    df["lights_off"] = exp.light.lights_off.strftime("%H:%M")
    df.insert(0, "experiment", experiment)
    df.insert(1, "individual_id", [f"{experiment}_{a}" if experiment else a for a in df["animal_id"]])

    at = df.columns.get_loc("group") + 1
    for k, field in enumerate(INFO_FIELDS):
        df.insert(at + k, field, [exp.groups.info_of(g, field) for g in df["group"]])

    metrics = [c for c in analysed.columns if c not in df.columns]
    out = df.merge(analysed[["block", "animal_id"] + metrics], on=["block", "animal_id"], how="left", validate="one_to_one")
    out.attrs["settings"] = {**analysed.attrs.get("settings", {}), "age_at_start_days": age_at_start_days}
    out.attrs["n_analysed"] = len(analysed)
    # Alive in the block but dead before its end according to the whole recording: only
    # possible with unusual settings (e.g. deaths not confirmed with data after the block).
    out.attrs["n_inconsistent"] = int((to_death < 0).sum())
    return out
