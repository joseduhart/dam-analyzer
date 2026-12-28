"""Quick end-to-end check of an installation or a stand-alone build.

    dam-analyzer --self-test        (or the built app with --self-test)

Writes a synthetic 4-day DAM file, runs QC, the full analysis, survival and every plot,
builds the main window without showing it, and exits with code 0 on success, 1 on failure.
A short report is written to ``dam_analyzer_selftest.log`` in the temporary folder.
"""

from __future__ import annotations

import tempfile
import traceback
from datetime import time as dtime
from pathlib import Path

import numpy as np
import pandas as pd

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def _write_dam(path: Path, days: int = 4) -> None:
    rng = np.random.default_rng(0)
    idx = pd.date_range("2024-03-26 09:00", periods=days * 1440, freq="min")
    counts = rng.poisson(1.5, size=(len(idx), 32))
    counts[3000:, 0] = 0  # one animal dies
    lines = []
    for i, ts in enumerate(idx):
        light = int(9 <= ts.hour < 21)
        date = f"{ts.day:02d} {MONTHS[ts.month - 1]} {ts.year % 100:02d}"
        lines.append("\t".join(map(str, [i + 1, date, f"{ts:%H:%M}:00", 1, 0, 1, 0, "Ct", 0, light, *counts[i]])))
    path.write_text("\n".join(lines) + "\n")


def run() -> int:
    log = Path(tempfile.gettempdir()) / "dam_analyzer_selftest.log"
    try:
        from matplotlib.figure import Figure

        from . import plots as P
        from .analysis import AnalysisSettings, analyse
        from .experiment import Experiment
        from .lights import LightSchedule
        from .qc import run_qc_blocks
        from .results import full_results
        from .survival import survival_summary, survival_table

        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "Monitor1.txt"
            _write_dam(f)
            e = Experiment()
            e.add_monitor(f)
            e.light = e.propose_light_schedule() or LightSchedule(dtime(9), dtime(21))
            e.groups.add_spec("A", 1, "1-16")
            e.groups.add_spec("B", 1, "17-32")
            e.set_window(*e.common_valid_span())
            e.set_blocks(e.split_window_evenly(2))
            e.qc = run_qc_blocks(e)
            r = analyse(e, AnalysisSettings(rtivity_compatible=True))
            r = full_results(e, r, age_at_start_days=3, experiment="test")
            b = e.analysis_blocks()[0]
            summ = survival_summary(survival_table(e))
            for draw in (
                lambda fig: P.plot_over_days(fig, e, b, "sleep"),
                lambda fig: P.plot_average_day(fig, e, b),
                lambda fig: P.plot_actograms(fig, e, b),
                lambda fig: P.plot_spaghetti(fig, e, b, 10, True),
                lambda fig: P.plot_boxplot(fig, e, r, "IS"),
                lambda fig: P.plot_bout_onsets(fig, e, b),
                lambda fig: P.plot_hypnogram(fig, e, b),
                lambda fig: P.plot_survival(fig, e, summ),
            ):
                fig = Figure()
                draw(fig)
                fig.savefig(Path(d) / "check.png")
            from PySide6.QtWidgets import QApplication

            from .gui.main_window import MainWindow

            app = QApplication.instance() or QApplication([])
            MainWindow()
            app.processEvents()
        log.write_text(f"OK: {len(r)} result rows, {len(r.columns)} columns\n")
        return 0
    except Exception:  # noqa: BLE001 - report anything
        log.write_text(traceback.format_exc())
        return 1
