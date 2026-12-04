"""Coarse activity overview (animals x time bins) to sanity-check the loaded data."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .experiment import Experiment


@dataclass
class Overview:
    matrix: np.ndarray  # (n_animals, n_bins) mean counts/min per bin; NaN = no valid data
    animals: list[str]
    group_of_row: list[str]  # group name per row ("" when no groups are defined)
    bin_starts: pd.DatetimeIndex
    bin_minutes: int


def build_overview(exp: Experiment, bin_minutes: int = 60) -> Overview:
    counts = exp.window_counts()
    n, n_animals = counts.shape
    n_bins = -(-n // bin_minutes)
    padded = np.full((n_bins * bin_minutes, n_animals), np.nan, dtype="float32")
    padded[:n] = counts.to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN bins
        binned = np.nanmean(padded.reshape(n_bins, bin_minutes, n_animals), axis=1)
    animals = list(counts.columns)
    groups = [exp.groups.group_of(a) or "" for a in animals]
    starts = counts.index[0] + pd.to_timedelta(np.arange(n_bins) * bin_minutes, unit="min")
    return Overview(binned.T, animals, groups, pd.DatetimeIndex(starts), bin_minutes)
