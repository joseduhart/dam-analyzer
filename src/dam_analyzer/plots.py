"""Figures. Every function draws into a matplotlib ``Figure`` (no Qt), so the same code
is used by the app and can be used from scripts.

Animals shown for a block are the ones analysed in that block (grouped, alive in the
block and not excluded by the user). Group colours follow the group order and never
change with filtering.
"""

from __future__ import annotations

import warnings

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from .analysis import asleep_mask, sleep_bouts
from .experiment import Block, Experiment
from .lights import MINUTES_PER_DAY, _minute_of_day

# Categorical palette (validated, fixed order) and neutral inks.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
DARK_SHADE = "#e9e9e9"

PLOT_TYPES = [
    "Activity over days",
    "Activity: average day",
    "Sleep over days",
    "Sleep: average day",
    "Average actograms",
    "Spaghetti (days overlaid)",
    "Boxplot of a parameter",
    "Sleep bout onsets per ZT hour",
    "Hypnogram (representative animals)",
    "Survival (whole recording)",
]


# --------------------------------------------------------------------------- helpers
def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#b5b5b5")
    ax.tick_params(colors=INK_2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def group_colors(exp: Experiment) -> dict[str, str]:
    names = exp.groups.names or [""]
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(names)}


def _label(g: str) -> str:
    return g or "All animals"


def block_animals_by_group(exp: Experiment, block: Block) -> dict[str, list[str]]:
    animals = exp.analysis_animals(block.name)
    out: dict[str, list[str]] = {g: [] for g in (exp.groups.names or [""])}
    for a in animals:
        out.setdefault(exp.groups.group_of(a) or "", []).append(a)
    return out


def sleep_frame(counts: pd.DataFrame, min_bout: int = 5) -> pd.DataFrame:
    """1 = asleep, 0 = awake, NaN = missing, per minute and animal."""
    out = np.full(counts.shape, np.nan)
    for j, c in enumerate(counts.columns):
        x = counts[c].to_numpy(dtype=float)
        st, ln = sleep_bouts(x, min_bout)
        a = asleep_mask(len(x), st, ln).astype(float)
        a[np.isnan(x)] = np.nan
        out[:, j] = a
    return pd.DataFrame(out, index=counts.index, columns=counts.columns)


def _bin_minutes(frame: pd.DataFrame, bin_min: int, origin: pd.Timestamp) -> pd.DataFrame:
    """Per-bin value = mean per valid minute x bin length (NaN if the bin has no data)."""
    pos = ((frame.index - origin) // pd.Timedelta(minutes=bin_min)).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        b = frame.groupby(pos).mean() * bin_min
    b.index = origin + pd.to_timedelta(b.index * bin_min, unit="min")
    return b


def first_lights_on(exp: Experiment, t: pd.Timestamp) -> pd.Timestamp:
    off = (_minute_of_day(exp.light.lights_on) - (t.hour * 60 + t.minute)) % MINUTES_PER_DAY
    return t + pd.Timedelta(minutes=off)


def zt_days(exp: Experiment, block: Block) -> tuple[pd.Timestamp, int]:
    """Start (first lights-on in the block) and number of whole ZT days in the block."""
    start = first_lights_on(exp, block.start)
    return start, int((block.end - start) // pd.Timedelta(days=1))


def _shade_dark_days(ax, exp: Experiment, t0: pd.Timestamp, t1: pd.Timestamp) -> None:
    light_len = exp.light.photoperiod_minutes
    on = first_lights_on(exp, t0) - pd.Timedelta(days=1)
    while on < t1:
        d0 = on + pd.Timedelta(minutes=light_len)
        d1 = on + pd.Timedelta(days=1)
        if d1 > t0 and d0 < t1:
            ax.axvspan(max(d0, t0), min(d1, t1), color=DARK_SHADE, lw=0, zorder=0)
        on += pd.Timedelta(days=1)


def _shade_dark_zt(ax, exp: Experiment, span_h: float = 24) -> None:
    light_h = exp.light.photoperiod_minutes / 60
    for k in range(int(np.ceil(span_h / 24))):
        ax.axvspan(24 * k + light_h, min(24 * (k + 1), span_h), color=DARK_SHADE, lw=0, zorder=0)


def _empty(fig: Figure, msg: str) -> None:
    ax = fig.add_subplot(111)
    ax.text(0.5, 0.5, msg, ha="center", va="center", color=INK_2, transform=ax.transAxes)
    ax.set_axis_off()


def _mean_sem(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        m = np.nanmean(mat, axis=1)
        n = np.sum(~np.isnan(mat), axis=1)
        sem = np.nanstd(mat, axis=1, ddof=1) / np.sqrt(np.maximum(n, 1))
    return m, sem


def _need(exp: Experiment) -> str | None:
    if not exp.monitors:
        return "Load monitor files first."
    if exp.light is None:
        return "Set the light schedule first."
    if exp.qc is None:
        return "Set a window (and groups) first."
    return None


# --------------------------------------------------------------------------- time courses
def plot_over_days(fig: Figure, exp: Experiment, block: Block, measure: str = "activity",
                   bin_min: int = 30, min_bout: int = 5) -> pd.DataFrame:
    """Group mean ± SEM across all days of the block. Returns the plotted data."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    colors = group_colors(exp)
    ax = fig.add_subplot(111)
    _style(ax)
    _shade_dark_days(ax, exp, block.start, block.end)
    out = {}
    for g, animals in block_animals_by_group(exp, block).items():
        if not animals:
            continue
        counts = exp.window_counts(animals, block.window)
        frame = sleep_frame(counts, min_bout) if measure == "sleep" else counts
        b = _bin_minutes(frame, bin_min, block.start)
        m, sem = _mean_sem(b.to_numpy())
        t = b.index + pd.Timedelta(minutes=bin_min / 2)
        ax.plot(t, m, color=colors[g], lw=1.5, label=f"{_label(g)} (n={len(animals)})", zorder=3)
        ax.fill_between(t, m - sem, m + sem, color=colors[g], alpha=0.2, lw=0, zorder=2)
        out[f"{_label(g)}_mean"], out[f"{_label(g)}_sem"] = m, sem
    ax.set_xlim(block.start, block.end)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    unit = f"sleep (min / {bin_min} min)" if measure == "sleep" else f"activity (counts / {bin_min} min)"
    ax.set_ylabel(f"Mean {unit}", color=INK_2)
    ax.set_title(f"{'Sleep' if measure == 'sleep' else 'Activity'} over days — {block.name} (mean ± SEM; grey = dark)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return pd.DataFrame(out, index=b.index if out else None)


def plot_average_day(fig: Figure, exp: Experiment, block: Block, measure: str = "activity",
                     bin_min: int = 30, min_bout: int = 5) -> pd.DataFrame:
    """Group mean ± SEM (across animals) of each animal's average day, by ZT."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    colors = group_colors(exp)
    ax = fig.add_subplot(111)
    _style(ax)
    _shade_dark_zt(ax, exp)
    on = _minute_of_day(exp.light.lights_on)
    n_bins = MINUTES_PER_DAY // bin_min
    zt_c = (np.arange(n_bins) + 0.5) * bin_min / 60
    out = {"zt_h": zt_c}
    for g, animals in block_animals_by_group(exp, block).items():
        if not animals:
            continue
        counts = exp.window_counts(animals, block.window)
        frame = sleep_frame(counts, min_bout) if measure == "sleep" else counts
        zt = (np.asarray(frame.index.hour * 60 + frame.index.minute) - on) % MINUTES_PER_DAY
        prof = frame.groupby(zt // bin_min).mean().reindex(range(n_bins)) * bin_min
        m, sem = _mean_sem(prof.to_numpy())
        ax.plot(zt_c, m, color=colors[g], lw=1.8, label=f"{_label(g)} (n={len(animals)})", zorder=3)
        ax.fill_between(zt_c, m - sem, m + sem, color=colors[g], alpha=0.2, lw=0, zorder=2)
        out[f"{_label(g)}_mean"], out[f"{_label(g)}_sem"] = m, sem
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_xlabel("Zeitgeber time (h)", color=INK_2)
    unit = f"sleep (min / {bin_min} min)" if measure == "sleep" else f"activity (counts / {bin_min} min)"
    ax.set_ylabel(f"Mean {unit}", color=INK_2)
    ax.set_title(f"{'Sleep' if measure == 'sleep' else 'Activity'}: average day — {block.name} (mean ± SEM)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- actograms
def plot_actograms(fig: Figure, exp: Experiment, block: Block, bin_min: int = 30) -> None:
    """Double-plotted average actogram per group (mean counts per bin across animals)."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    groups = {g: a for g, a in block_animals_by_group(exp, block).items() if a}
    start, n_days = zt_days(exp, block)
    if not groups or n_days < 1:
        return _empty(fig, "No animals or no whole day (lights-on to lights-on) in this block.")
    colors = group_colors(exp)
    axes = fig.subplots(1, len(groups), squeeze=False)[0]
    light_h = exp.light.photoperiod_minutes / 60
    n_bins = MINUTES_PER_DAY // bin_min
    for ax, (g, animals) in zip(axes, groups.items()):
        counts = exp.window_counts(animals, (start, start + pd.Timedelta(days=n_days)))
        b = _bin_minutes(counts, bin_min, start).mean(axis=1).to_numpy()
        b = np.pad(b, (0, n_days * n_bins - len(b)), constant_values=np.nan)[: n_days * n_bins]
        days = b.reshape(n_days, n_bins)
        top = np.nanmax(days) if np.isfinite(days).any() else 1
        width = bin_min / 60
        for d in range(n_days):
            y0 = n_days - d - 1
            row = np.concatenate([days[d], days[d + 1] if d + 1 < n_days else np.full(n_bins, np.nan)])
            for k in (0, 1):
                ax.axvspan(24 * k + light_h, 24 * (k + 1), ymin=y0 / n_days, ymax=(y0 + 1) / n_days,
                           color=DARK_SHADE, lw=0, zorder=0)
            h = np.nan_to_num(row) / top * 0.9
            x = np.arange(2 * n_bins) * width
            ax.bar(x, h, width=width, bottom=y0, align="edge", color=colors[g], lw=0, zorder=2)
        ax.set_xlim(0, 48)
        ax.set_ylim(0, n_days)
        ax.set_xticks(range(0, 49, 12))
        ax.set_yticks(np.arange(n_days) + 0.5)
        ax.set_yticklabels([f"{d + 1}" for d in range(n_days)][::-1], fontsize=7)
        ax.set_xlabel("Zeitgeber time (h)", color=INK_2)
        ax.set_ylabel("Day", color=INK_2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=INK_2, labelsize=8)
        ax.set_title(f"{_label(g)} (n={len(animals)})", fontsize=10, color=INK)
    fig.suptitle(f"Average actograms (double-plotted) — {block.name}, from {start:%Y-%m-%d %H:%M}",
                 fontsize=10, color=INK)


# --------------------------------------------------------------------------- spaghetti
def plot_spaghetti(fig: Figure, exp: Experiment, block: Block, bin_min: int = 10,
                   show_mean: bool = False) -> pd.DataFrame:
    """One panel per group: the group's mean activity profile of each day overlaid."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    groups = {g: a for g, a in block_animals_by_group(exp, block).items() if a}
    start, n_days = zt_days(exp, block)
    if not groups or n_days < 1:
        return _empty(fig, "No animals or no whole day (lights-on to lights-on) in this block.")
    axes = fig.subplots(1, len(groups), squeeze=False, sharey=True)[0]
    n_bins = MINUTES_PER_DAY // bin_min
    zt_c = (np.arange(n_bins) + 0.5) * bin_min / 60
    cmap = colormaps["viridis"]
    out = {"zt_h": zt_c}
    for ax, (g, animals) in zip(axes, groups.items()):
        _style(ax)
        _shade_dark_zt(ax, exp)
        counts = exp.window_counts(animals, (start, start + pd.Timedelta(days=n_days)))
        b = _bin_minutes(counts, bin_min, start).mean(axis=1).to_numpy()
        b = np.pad(b, (0, n_days * n_bins - len(b)), constant_values=np.nan)[: n_days * n_bins]
        days = b.reshape(n_days, n_bins)
        for d in range(n_days):
            c = cmap(d / max(n_days - 1, 1))
            ax.plot(zt_c, days[d], color=c, lw=1.1, alpha=0.85, label=f"Day {d + 1}", zorder=2)
            out[f"{_label(g)}_day{d + 1}"] = days[d]
        if show_mean:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mean = np.nanmean(days, axis=0)
            ax.plot(zt_c, mean, color="black", lw=2.4, label="Average day", zorder=3)
            out[f"{_label(g)}_average"] = mean
        ax.set_xlim(0, 24)
        ax.set_xticks(range(0, 25, 6))
        ax.set_xlabel("Zeitgeber time (h)", color=INK_2)
        ax.set_title(f"{_label(g)} (n={len(animals)})", fontsize=10, color=INK)
    axes[0].set_ylabel(f"Mean activity (counts / {bin_min} min)", color=INK_2)
    if n_days <= 8:
        axes[-1].legend(frameon=False, fontsize=7, loc="upper right")
    else:  # many days: colour bar instead of a long legend
        from matplotlib.cm import ScalarMappable
        from matplotlib.colors import Normalize

        sm = ScalarMappable(norm=Normalize(1, n_days), cmap=cmap)
        cb = fig.colorbar(sm, ax=list(axes), fraction=0.03, pad=0.02)
        cb.set_label("Day of block", fontsize=8, color=INK_2)
        cb.ax.tick_params(labelsize=7)
        if show_mean:
            axes[-1].legend(handles=[Line2D([], [], color="black", lw=2.4, label="Average day")],
                            frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"Daily profiles overlaid — {block.name}, {n_days} days from {start:%Y-%m-%d %H:%M}",
                 fontsize=10, color=INK)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- boxplots
def plot_boxplot(fig: Figure, exp: Experiment, results: pd.DataFrame | None, parameter: str) -> None:
    """Boxplot (no outlier markers) with every animal as a jittered point; blocks on the
    x axis when there are several, groups side by side."""
    if results is None or parameter not in (results.columns if results is not None else []):
        return _empty(fig, "Run the analysis (section 6) and choose a parameter.")
    colors = group_colors(exp)
    groups = list(dict.fromkeys(results["group"]))
    blocks = list(dict.fromkeys(results["block"]))
    ax = fig.add_subplot(111)
    _style(ax)
    rng = np.random.default_rng(0)
    width = 0.8 / max(len(groups), 1)
    for bi, b in enumerate(blocks):
        for gi, g in enumerate(groups):
            vals = results.loc[(results["block"] == b) & (results["group"] == g), parameter].dropna().to_numpy(float)
            if not len(vals):
                continue
            x = bi + (gi - (len(groups) - 1) / 2) * width
            ax.boxplot([vals], positions=[x], widths=width * 0.8, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=colors.get(g, PALETTE[0]), alpha=0.35, edgecolor=INK_2, lw=1),
                       medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK_2, lw=1),
                       capprops=dict(color=INK_2, lw=1), zorder=2)
            jitter = rng.uniform(-width * 0.25, width * 0.25, len(vals))
            ax.scatter(x + jitter, vals, s=14, color=colors.get(g, PALETTE[0]), edgecolors="white",
                       linewidths=0.5, zorder=3)
    ax.set_xticks(range(len(blocks)))
    ax.set_xticklabels(blocks if len(blocks) > 1 else [""], fontsize=8)
    ax.set_xlim(-0.6, len(blocks) - 0.4)
    ax.set_ylabel(parameter, color=INK_2)
    handles = [Line2D([], [], marker="s", ls="", ms=9, color=colors.get(g, PALETTE[0]), alpha=0.6,
                      label=_label(g)) for g in groups]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="best")
    ax.set_title(f"{parameter} (box = median and IQR, whiskers 1.5×IQR; dots = animals)", fontsize=10,
                 color=INK, loc="left")


# --------------------------------------------------------------------------- sleep structure
def plot_bout_onsets(fig: Figure, exp: Experiment, block: Block, min_bout: int = 5) -> pd.DataFrame:
    """Sleep bout onsets per ZT hour (per day): heatmap per animal and group mean curve."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    colors = group_colors(exp)
    groups = {g: a for g, a in block_animals_by_group(exp, block).items() if a}
    if not groups:
        return _empty(fig, "No animals in this block.")
    on = _minute_of_day(exp.light.lights_on)
    rows, labels, group_rows = [], [], []
    for g, animals in groups.items():
        counts = exp.window_counts(animals, block.window)
        zt_h = ((np.asarray(counts.index.hour * 60 + counts.index.minute) - on) % MINUTES_PER_DAY) // 60
        for a in animals:
            x = counts[a].to_numpy(dtype=float)
            st, _ = sleep_bouts(x, min_bout)
            days = (~np.isnan(x)).sum() / MINUTES_PER_DAY
            rows.append(np.bincount(zt_h[st], minlength=24)[:24] / max(days, 1e-9))
            labels.append(a)
            group_rows.append(g)
    mat = np.vstack(rows)
    ax_h, ax_c = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.1, 1]})
    im = ax_h.imshow(mat, aspect="auto", cmap="Blues", extent=(0, 24, len(mat), 0), interpolation="nearest")
    ax_h.set_xticks(range(0, 25, 6))
    ax_h.set_yticks([])
    pos = 0
    for g in groups:
        n = group_rows.count(g)
        ax_h.text(-0.6, pos + n / 2, f"{_label(g)}\n(n={n})", rotation=90, ha="right", va="center", fontsize=8,
                  color=INK_2, clip_on=False)
        pos += n
        if pos < len(mat):
            ax_h.axhline(pos, color="white", lw=2)
    ax_h.set_xlabel("Zeitgeber time (h)", color=INK_2)
    ax_h.set_title("Bout onsets per hour, per animal (mean per day)", fontsize=9, color=INK)
    fig.colorbar(im, ax=ax_h, fraction=0.046, pad=0.03).set_label("onsets / h", fontsize=8)
    _style(ax_c)
    _shade_dark_zt(ax_c, exp)
    edges = np.arange(25)
    out = {"zt_h": np.arange(24)}
    for g in groups:
        sel = np.array(group_rows) == g
        m = mat[sel].mean(axis=0)
        ax_c.step(edges, np.append(m, m[-1]), where="post", color=colors[g], lw=2, label=f"{_label(g)} (n={sel.sum()})")
        out[_label(g)] = m
    ax_c.set_xlim(0, 24)
    ax_c.set_xticks(range(0, 25, 6))
    ax_c.set_xlabel("Zeitgeber time (h)", color=INK_2)
    ax_c.set_ylabel("Bout onsets / h (mean per animal)", color=INK_2)
    ax_c.set_title("Group mean", fontsize=9, color=INK)
    ax_c.legend(frameon=False, fontsize=8)
    fig.suptitle(f"Sleep bout onsets by ZT hour — {block.name}", fontsize=10, color=INK)
    return pd.DataFrame(out)


def plot_hypnogram(fig: Figure, exp: Experiment, block: Block, day_index: int = 0, n_rep: int | None = 4,
                   min_bout: int = 5) -> None:
    """Sleep bouts of representative animals (closest to the group median of bouts per day)
    during one ZT day of the block; ``n_rep=None`` shows every animal."""
    if (msg := _need(exp)):
        return _empty(fig, msg)
    colors = group_colors(exp)
    start, n_days = zt_days(exp, block)
    if n_days < 1:
        return _empty(fig, "No whole day (lights-on to lights-on) in this block.")
    day_index = min(max(day_index, 0), n_days - 1)
    d0 = start + pd.Timedelta(days=day_index)
    ax = fig.add_subplot(111)
    _shade_dark_zt(ax, exp)
    y, ticks, labels, bounds = 0, [], [], []
    for g, animals in block_animals_by_group(exp, block).items():
        if not animals:
            continue
        counts = exp.window_counts(animals, block.window)
        bouts_per_day = {}
        for a in animals:
            x = counts[a].to_numpy(dtype=float)
            st, _ = sleep_bouts(x, min_bout)
            bouts_per_day[a] = len(st) / max((~np.isnan(x)).sum() / MINUTES_PER_DAY, 1e-9)
        if n_rep:
            med = np.median(list(bouts_per_day.values()))
            chosen = sorted(animals, key=lambda a: abs(bouts_per_day[a] - med))[:n_rep]
            chosen = [a for a in animals if a in chosen]
        else:
            chosen = animals
        day = exp.window_counts(chosen, (d0, d0 + pd.Timedelta(days=1)))
        for a in chosen:
            x = day[a].to_numpy(dtype=float)
            st, ln = sleep_bouts(x, min_bout)
            ax.broken_barh([(s / 60, l / 60) for s, l in zip(st, ln)], (y, 0.7), facecolors=colors[g], zorder=2)
            miss = np.isnan(x)
            if miss.any():
                ax.broken_barh([(i / 60, 1 / 60) for i in np.flatnonzero(miss)], (y, 0.7), facecolors="#bdbdbd", zorder=1)
            ticks.append(y + 0.35)
            labels.append(a)
            y += 1
        bounds.append(y)
    for b in bounds[:-1]:
        ax.axhline(b - 0.15, color=INK_2, lw=0.8)
    ax.set_xlim(0, 24)
    ax.set_xticks(range(0, 25, 3))
    ax.set_ylim(y, -0.3)
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels, fontsize=7 if y <= 30 else 5)
    ax.set_xlabel("Zeitgeber time (h)", color=INK_2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=8)
    who = "all animals" if not n_rep else f"{n_rep} representative animals per group (closest to the median bouts/day)"
    handles = [Line2D([], [], marker="s", ls="", ms=9, color=colors[g], label=_label(g))
               for g, a in block_animals_by_group(exp, block).items() if a]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    ax.set_title(f"Hypnogram — {block.name}, day {day_index + 1} ({d0:%Y-%m-%d %H:%M}); {who}",
                 fontsize=10, color=INK, loc="left")


# --------------------------------------------------------------------------- survival
def plot_survival(fig: Figure, exp: Experiment, summary: dict) -> None:
    curves = summary["curves"]
    if not curves:
        return _empty(fig, "No animals for survival.")
    colors = group_colors(exp)
    ax = fig.add_subplot(111)
    _style(ax)
    meds = summary["medians"].set_index("group")
    for g, km in curves.items():
        t = np.concatenate([[summary.get("age_at_start", 0.0)], km["time"].to_numpy()])
        s = np.concatenate([[1.0], km["survival"].to_numpy()])
        n = int(meds.loc[g or "(all)", "n"])
        ax.step(t, s, where="post", color=colors.get(g, PALETTE[0]), lw=2, label=f"{_label(g)} (n={n})", zorder=3)
        cens = km[km["censored"] > 0]
        if len(cens):
            ax.plot(cens["time"], cens["survival"], ls="", marker="|", ms=9, mew=1.5, color=colors.get(g, PALETTE[0]),
                    zorder=4)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Age (days)", color=INK_2)
    ax.set_ylabel("Fraction alive", color=INK_2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    lines = []
    for r in summary["medians"].itertuples():
        lines.append(f"{r.group}: median {r.median_age_days:.1f} d" if np.isfinite(r.median_age_days) else f"{r.group}: median not reached")
    for r in summary["tests"].itertuples():
        lines.append(f"log-rank {r.comparison}: p = {r.p:.3g}")
    ax.text(0.99, 0.99, "\n".join(lines), transform=ax.transAxes, ha="right", va="top", fontsize=8, color=INK_2)
    ax.set_title("Survival over the whole recording (Kaplan-Meier; | = censored)", fontsize=10, color=INK, loc="left")
