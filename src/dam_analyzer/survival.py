"""Survival over the whole recording (independent of the analysis window and blocks).

* Each grouped animal is checked with the same death rule as the QC (``qc.detect_death``)
  over all valid data of its monitor.
* Empty channels (no activity at all in the recording) are excluded automatically, and the
  user can exclude any other animal (``excluded``); excluded animals stay in the table
  (column ``excluded``) but not in the curves or the statistics.
* Animals that are not dead are censored: "alive" at the end of their monitor's valid
  data, "possibly dead" at their last activity.
* Time axis = age in days = age at the start of the recording + days since the start of
  the recording (earliest valid minute of all loaded monitors).
* Kaplan-Meier curves per group, median survival (first age with S <= 0.5), and log-rank
  tests: overall (k groups, k-1 df) and pairwise (not corrected for multiple comparisons).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .experiment import Experiment
from .groups import split_animal_id
from .qc import ALIVE, DEAD, POSSIBLY_DEAD, QCSettings, detect_death


def survival_table(exp: Experiment, settings: QCSettings | None = None, age_at_start_days: float = 0.0,
                   excluded: set[str] | None = None) -> pd.DataFrame:
    """One row per grouped animal: status, event (1 = death, 0 = censored), event or
    censoring time, age in days. Empty channels get status "empty" and event NaN."""
    s = settings or QCSettings()
    animals = exp.groups.animals() or exp.all_animals()
    spans = [m.valid_span for m in exp.monitors.values() if m.valid_span]
    if not spans:
        raise ValueError("No valid data loaded")
    origin = min(sp[0] for sp in spans)
    rows = []
    for aid in animals:
        mon, ch = split_animal_id(aid)
        m = exp.monitors[mon]
        x = m.counts[ch].to_numpy()
        ok = ~np.isnan(x)
        row = dict(animal_id=aid, monitor=mon, channel=ch, group=exp.groups.group_of(aid) or "")
        values, times = x[ok], m.index[ok]
        if len(values) == 0 or values.sum() == 0:
            rows.append({**row, "status": "empty", "event": np.nan, "time": pd.NaT, "notes": "no activity in the recording: excluded"})
            continue
        d = detect_death(values, times, len(values), times[0], s)
        if d["status"] == DEAD:
            event, t = 1, d["time_of_death"]
        elif d["status"] == POSSIBLY_DEAD:
            event, t = 0, times[np.flatnonzero(values > 0)[-1]]
        else:  # alive at the end of the monitor's data
            event, t = 0, times[-1]
        rows.append({**row, "status": d["status"], "event": event, "time": t, "notes": "; ".join(d["notes"])})
    df = pd.DataFrame(rows)
    df["excluded"] = df["animal_id"].isin(excluded or set()) | (df["status"] == "empty")
    df["days_from_start"] = (df["time"] - origin) / pd.Timedelta(days=1)
    df["age_days"] = df["days_from_start"] + age_at_start_days
    df.attrs["origin"] = origin
    df.attrs["age_at_start_days"] = age_at_start_days
    return df


def kaplan_meier(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    """Kaplan-Meier estimate: one row per distinct event/censoring time, plus time 0."""
    t = np.asarray(times, float)
    e = np.asarray(events, int)
    order = np.argsort(t)
    t, e = t[order], e[order]
    rows, s, n = [], 1.0, len(t)
    for u in np.unique(t):
        at = t == u
        d = int(e[at].sum())
        c = int(at.sum()) - d
        if d:
            s *= 1 - d / n
        rows.append((u, n, d, c, s))
        n -= int(at.sum())
    km = pd.DataFrame(rows, columns=["time", "at_risk", "deaths", "censored", "survival"])
    return km


def median_survival(km: pd.DataFrame) -> float:
    hit = km[km["survival"] <= 0.5]
    return float(hit["time"].iloc[0]) if len(hit) else np.nan


def logrank(times: np.ndarray, events: np.ndarray, groups: np.ndarray) -> tuple[float, int, float]:
    """k-sample log-rank test. Returns (chi-square, df, p)."""
    t = np.asarray(times, float)
    e = np.asarray(events, int)
    g = np.asarray(groups)
    labels = list(dict.fromkeys(g))
    k = len(labels)
    if k < 2:
        return np.nan, 0, np.nan
    O = np.zeros(k)
    E = np.zeros(k)
    V = np.zeros((k, k))
    for u in np.unique(t[e == 1]):
        at_risk = np.array([(t[g == lab] >= u).sum() for lab in labels], float)
        deaths = np.array([((t[g == lab] == u) & (e[g == lab] == 1)).sum() for lab in labels], float)
        n, d = at_risk.sum(), deaths.sum()
        if n < 2:
            continue
        O += deaths
        E += d * at_risk / n
        frac = at_risk / n
        V += d * (n - d) / (n - 1) * (np.diag(frac) - np.outer(frac, frac))
    diff = (O - E)[:-1]
    Vr = V[:-1, :-1]
    stat = float(diff @ np.linalg.pinv(Vr) @ diff)
    df = k - 1
    return stat, df, float(chi2.sf(stat, df))


def survival_summary(tab: pd.DataFrame) -> dict:
    """KM curves, medians and log-rank tests per group (empty and user-excluded animals left out)."""
    keep = tab["status"] != "empty"
    if "excluded" in tab:
        keep &= ~tab["excluded"].astype(bool)
    use = tab[keep]
    curves, medians = {}, []
    for g, sub in use.groupby("group", sort=False):
        km = kaplan_meier(sub["age_days"].to_numpy(), sub["event"].to_numpy())
        curves[g] = km
        medians.append(dict(group=g or "(all)", n=len(sub), deaths=int(sub["event"].sum()),
                            censored=int((sub["event"] == 0).sum()), median_age_days=median_survival(km)))
    tests = []
    if use["group"].nunique() >= 2:
        stat, df, p = logrank(use["age_days"], use["event"], use["group"])
        tests.append(dict(comparison="all groups", chi2=stat, df=df, p=p))
        if use["group"].nunique() > 2:
            for a, b in combinations(list(dict.fromkeys(use["group"])), 2):
                sub = use[use["group"].isin([a, b])]
                stat, df, p = logrank(sub["age_days"], sub["event"], sub["group"])
                tests.append(dict(comparison=f"{a} vs {b}", chi2=stat, df=df, p=p))
    return dict(curves=curves, medians=pd.DataFrame(medians), tests=pd.DataFrame(tests),
                age_at_start=tab.attrs.get("age_at_start_days", 0.0))


def export_survival_csv(tab: pd.DataFrame, summary: dict, path_prefix: str) -> list[str]:
    """Write <prefix>_animals.csv, <prefix>_km.csv and <prefix>_stats.csv."""
    out = []
    t = tab.copy()
    t["time"] = pd.to_datetime(t["time"]).dt.strftime("%Y-%m-%d %H:%M")
    t["age_at_start_days"] = tab.attrs.get("age_at_start_days", 0)
    p = f"{path_prefix}_animals.csv"
    t.round(4).to_csv(p, index=False)
    out.append(p)
    km = pd.concat([c.assign(group=g) for g, c in summary["curves"].items()], ignore_index=True)
    km = km.rename(columns={"time": "age_days"})
    p = f"{path_prefix}_km.csv"
    km[["group", "age_days", "at_risk", "deaths", "censored", "survival"]].round(5).to_csv(p, index=False)
    out.append(p)
    p = f"{path_prefix}_stats.csv"
    stats = summary["medians"].copy()
    if len(summary["tests"]):
        stats = pd.concat([stats, summary["tests"]], ignore_index=True)
    stats.round(6).to_csv(p, index=False)
    out.append(p)
    return out
