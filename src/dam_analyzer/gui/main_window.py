"""Main window (step 1): load monitors, define groups, light schedule and window,
and look at a coarse activity overview to check the data."""

from __future__ import annotations

import os
from datetime import time as dtime
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure
from PySide6.QtCore import QDateTime, Qt, QTime
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QDateTimeEdit,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTimeEdit,
    QVBoxLayout,
    QWidget,
)

from ..experiment import MAX_MONITORS, Experiment
from ..groups import INFO_FIELDS, GroupSet
from ..lights import LightSchedule
from ..overview import build_overview
from ..analysis import AnalysisSettings, analyse, export_results_csv
from ..experiment import DEFAULT_BLOCK
from ..qc import DEAD, NO_DATA, POSSIBLY_DEAD, QCSettings, export_qc_csv, run_qc_blocks, summarize
from .. import plots as P
from ..results import FLAG_COLUMNS, full_results
from ..survival import export_survival_csv, survival_summary, survival_table

DT_FORMAT = "yyyy-MM-dd HH:mm"


def _to_qdatetime(ts: pd.Timestamp) -> QDateTime:
    return QDateTime(ts.year, ts.month, ts.day, ts.hour, ts.minute, 0)


def _to_timestamp(q: QDateTime) -> pd.Timestamp:
    return pd.Timestamp(q.toPython()).floor("min")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("DAM Analyzer")
        self.resize(1400, 850)
        self.exp = Experiment()
        self._window_user_set = False

        splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(splitter)

        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(self._build_monitors_box())
        left_layout.addWidget(self._build_light_box())
        left_layout.addWidget(self._build_window_box())
        left_layout.addWidget(self._build_groups_box())
        left_layout.addWidget(self._build_qc_box())
        left_layout.addWidget(self._build_analysis_box())
        left_layout.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(left)
        scroll.setMinimumWidth(560)
        splitter.addWidget(scroll)

        self.tabs = QTabWidget()
        overview_tab = QWidget()
        right_layout = QVBoxLayout(overview_tab)
        self.figure = Figure(figsize=(8, 6), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        right_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        right_layout.addWidget(self.canvas, 1)
        self.tabs.addTab(overview_tab, "Overview")
        self.tabs.addTab(self._build_qc_tab(), "Deaths && QC")
        self.tabs.addTab(self._build_results_tab(), "Results")
        self.tabs.addTab(self._build_plots_tab(), "Plots")
        self.results: pd.DataFrame | None = None
        splitter.addWidget(self.tabs)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([580, 820])

        self.statusBar().showMessage("Load one or more DAM monitor files to start.")
        self._redraw()

    # ------------------------------------------------------------------ UI
    def _build_monitors_box(self) -> QGroupBox:
        box = QGroupBox("1. Monitors")
        lay = QVBoxLayout(box)
        self.monitor_table = QTableWidget(0, 5)
        self.monitor_table.setHorizontalHeaderLabels(["Monitor", "Valid from", "Valid to", "Valid days", "Missing %"])
        self.monitor_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.monitor_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.monitor_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.monitor_table.setMaximumHeight(150)
        lay.addWidget(self.monitor_table)
        row = QHBoxLayout()
        add = QPushButton("Add monitor file(s)…")
        add.clicked.connect(self._on_add_files)
        rem = QPushButton("Remove selected")
        rem.clicked.connect(self._on_remove_monitor)
        row.addWidget(add)
        row.addWidget(rem)
        lay.addLayout(row)
        self.monitor_note = QLabel(f"Up to {MAX_MONITORS} monitors. Rows with monitor status ≠ 1 are treated as missing data.")
        self.monitor_note.setWordWrap(True)
        lay.addWidget(self.monitor_note)
        info = QHBoxLayout()
        self.exp_name = QLineEdit()
        self.exp_name.setPlaceholderText("e.g. 2")
        self.exp_name.setToolTip("Written in the results file and used to label each animal (e.g. 2_M084C03), "
                                 "so that files of several experiments can be combined.")
        self.exp_name.editingFinished.connect(self._rebuild_results)
        self.age_start = QDoubleSpinBox()
        self.age_start.setRange(0, 365)
        self.age_start.setDecimals(1)
        self.age_start.setSuffix(" d")
        self.age_start.setToolTip("Age of the animals when the recording starts. Used for the ages in the results "
                                  "file and in the survival curves.")
        self.age_start.valueChanged.connect(self._rebuild_results)
        info.addWidget(QLabel("Experiment"))
        info.addWidget(self.exp_name, 1)
        info.addWidget(QLabel("Age at start of recording"))
        info.addWidget(self.age_start)
        lay.addLayout(info)
        return box

    def _build_light_box(self) -> QGroupBox:
        box = QGroupBox("2. Light schedule (clock time)")
        lay = QHBoxLayout(box)
        self.lights_on = QTimeEdit(QTime(9, 0))
        self.lights_off = QTimeEdit(QTime(21, 0))
        for w in (self.lights_on, self.lights_off):
            w.setDisplayFormat("HH:mm")
            w.timeChanged.connect(self._on_light_changed)
        detect = QPushButton("Detect from data")
        detect.clicked.connect(self._on_detect_lights)
        self.light_label = QLabel("")
        lay.addWidget(QLabel("Lights on"))
        lay.addWidget(self.lights_on)
        lay.addWidget(QLabel("Lights off"))
        lay.addWidget(self.lights_off)
        lay.addWidget(detect)
        lay.addWidget(self.light_label)
        return box

    def _build_window_box(self) -> QGroupBox:
        box = QGroupBox("3. Analysis window")
        lay = QVBoxLayout(box)
        row = QHBoxLayout()
        self.win_start = QDateTimeEdit()
        self.win_end = QDateTimeEdit()
        for w in (self.win_start, self.win_end):
            w.setDisplayFormat(DT_FORMAT)
            w.setCalendarPopup(True)
            w.dateTimeChanged.connect(self._on_window_edited)
        row.addWidget(QLabel("From"))
        row.addWidget(self.win_start)
        row.addWidget(QLabel("To"))
        row.addWidget(self.win_end)
        lay.addLayout(row)
        btns = QHBoxLayout()
        common = QPushButton("Use span valid in all monitors")
        common.clicked.connect(lambda: (self._reset_window(common_only=True), self._refresh()))
        full = QPushButton("Use full recorded span")
        full.clicked.connect(lambda: (self._reset_window(common_only=False), self._refresh()))
        btns.addWidget(common)
        btns.addWidget(full)
        lay.addLayout(btns)
        self.window_info = QLabel("")
        self.window_info.setWordWrap(True)
        lay.addWidget(self.window_info)

        hint = QLabel("<b>Blocks</b> (optional): each block is analysed on its own, with its own deaths, "
                      "outliers and exclusions. Without blocks the whole window is analysed.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.block_table = QTableWidget(0, 3)
        self.block_table.setHorizontalHeaderLabels(["Block", "Start", "End"])
        self.block_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.block_table.setMaximumHeight(170)
        self.block_table.itemChanged.connect(lambda *_: self._on_blocks_changed())
        lay.addWidget(self.block_table)
        brow = QHBoxLayout()
        add_b = QPushButton("Add block")
        add_b.clicked.connect(lambda: self._add_block_row())
        rem_b = QPushButton("Remove selected")
        rem_b.clicked.connect(self._remove_block_rows)
        self.split_n = QSpinBox()
        self.split_n.setRange(1, 52)
        self.split_n.setValue(4)
        split = QPushButton("Split window into")
        split.clicked.connect(self._on_split_blocks)
        clear_b = QPushButton("Clear")
        clear_b.clicked.connect(self._on_clear_blocks)
        for w in (add_b, rem_b, split, self.split_n, QLabel("blocks"), clear_b):
            brow.addWidget(w)
        lay.addLayout(brow)
        self.block_info = QLabel("")
        self.block_info.setWordWrap(True)
        lay.addWidget(self.block_info)
        return box

    # --------------------------------------------------------------- blocks
    def _add_block_row(self, name: str | None = None, start: pd.Timestamp | None = None,
                       end: pd.Timestamp | None = None, apply: bool = True) -> None:
        t = self.block_table
        r = t.rowCount()
        if start is None:
            if r:
                start = _to_timestamp(t.cellWidget(r - 1, 2).dateTime())
            elif self.exp.window is not None:
                start = self.exp.window[0]
            else:
                start = pd.Timestamp.now().floor("D")
        if end is None:
            end = start + pd.Timedelta(days=7)
        t.blockSignals(True)
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(name or f"Block {r + 1}"))
        for c, ts in ((1, start), (2, end)):
            w = QDateTimeEdit(_to_qdatetime(ts))
            w.setDisplayFormat(DT_FORMAT)
            w.setCalendarPopup(True)
            w.dateTimeChanged.connect(lambda *_: self._on_blocks_changed())
            t.setCellWidget(r, c, w)
        t.blockSignals(False)
        if apply:
            self._on_blocks_changed()

    def _remove_block_rows(self) -> None:
        for r in sorted({i.row() for i in self.block_table.selectedIndexes()}, reverse=True):
            self.block_table.removeRow(r)
        self._on_blocks_changed()

    def _on_clear_blocks(self) -> None:
        self.block_table.setRowCount(0)
        self._on_blocks_changed()

    def _on_split_blocks(self) -> None:
        try:
            blocks = self.exp.split_window_evenly(self.split_n.value())
        except ValueError as exc:
            QMessageBox.warning(self, "Blocks", str(exc))
            return
        self.block_table.setRowCount(0)
        for name, start, end in blocks:
            self._add_block_row(name, start, end, apply=False)
        self._on_blocks_changed()

    def set_blocks(self, blocks: list[tuple[str, pd.Timestamp, pd.Timestamp]]) -> None:
        """Fill the block table (also used by tests / scripts)."""
        self.block_table.setRowCount(0)
        for name, start, end in blocks:
            self._add_block_row(name, start, end, apply=False)
        self._on_blocks_changed()

    def _blocks_from_table(self) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
        t = self.block_table
        out = []
        for r in range(t.rowCount()):
            name = t.item(r, 0).text() if t.item(r, 0) else ""
            out.append((name, _to_timestamp(t.cellWidget(r, 1).dateTime()), _to_timestamp(t.cellWidget(r, 2).dateTime())))
        return out

    def _on_blocks_changed(self) -> None:
        try:
            self.exp.set_blocks(self._blocks_from_table())
        except ValueError as exc:
            self.block_info.setText(f"<span style='color:#b00'>{exc}</span>")
            return
        if self.exp.blocks:
            warns = [w for b in self.exp.blocks for w in self.exp.block_warnings(b)]
            text = f"{len(self.exp.blocks)} block(s): " + ", ".join(f"{b.name} ({b.days:g} d)" for b in self.exp.blocks)
            if warns:
                text += "<br><span style='color:#b36b00'>" + "<br>".join(warns) + "</span>"
            self.block_info.setText(text)
        else:
            self.block_info.setText("")
        self._refresh()

    def _build_groups_box(self) -> QGroupBox:
        box = QGroupBox("4. Groups")
        lay = QVBoxLayout(box)
        hint = QLabel("One row per (group, monitor). Channels: e.g. “1-16” or “1-8, 12, 20-24”. Unassigned channels are not analysed.")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self.group_table = QTableWidget(0, 3)
        self.group_table.setHorizontalHeaderLabels(["Group", "Monitor", "Channels"])
        self.group_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.group_table.itemChanged.connect(self._sync_info_table)
        lay.addWidget(self.group_table)
        info_hint = QLabel("Optional description of each group, copied to every row of the results file:")
        info_hint.setWordWrap(True)
        self.info_table = QTableWidget(0, 1 + len(INFO_FIELDS))
        self.info_table.setHorizontalHeaderLabels(["Group"] + [f.capitalize() for f in INFO_FIELDS])
        self.info_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.info_table.setMaximumHeight(170)
        self.info_table.itemChanged.connect(self._on_info_changed)
        self._group_info: dict[str, dict[str, str]] = {}  # kept by group name
        row = QHBoxLayout()
        for text, slot in [
            ("Add row", self._add_group_row),
            ("Remove row", self._remove_group_row),
            ("Apply groups", self._on_apply_groups),
            ("Save…", self._on_save_groups),
            ("Load…", self._on_load_groups),
        ]:
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        lay.addLayout(row)
        lay.addWidget(info_hint)
        lay.addWidget(self.info_table)
        return box

    def _build_qc_box(self) -> QGroupBox:
        box = QGroupBox("5. Deaths and activity outliers")
        form = QFormLayout(box)
        self.qc_hours = QDoubleSpinBox()
        self.qc_hours.setRange(1, 240)
        self.qc_hours.setDecimals(1)
        self.qc_hours.setValue(24)
        self.qc_hours.setSuffix(" h")
        self.qc_possible = QDoubleSpinBox()
        self.qc_possible.setRange(0.5, 240)
        self.qc_possible.setDecimals(1)
        self.qc_possible.setValue(12)
        self.qc_possible.setSuffix(" h")
        self.qc_look_past = QCheckBox("Use data after the window end to confirm deaths")
        self.qc_look_past.setChecked(True)
        self.qc_mad = QDoubleSpinBox()
        self.qc_mad.setRange(1, 10)
        self.qc_mad.setDecimals(1)
        self.qc_mad.setValue(3)
        self.qc_mad.setSuffix(" × MAD")
        form.addRow("Dead after inactivity of", self.qc_hours)
        form.addRow("", self.qc_look_past)
        form.addRow("'Possibly dead' if data end after", self.qc_possible)
        self.qc_revival = QSpinBox()
        self.qc_revival.setRange(1, 600)
        self.qc_revival.setValue(10)
        self.qc_revival.setSuffix(" active min in 24 h")
        self.qc_revival.setToolTip("After a long inactivity, activity counts as real only with at least this many active "
                                   "minutes in the next 24 h; otherwise it is treated as an artefact (e.g. handling).")
        form.addRow("Moving again needs at least", self.qc_revival)
        form.addRow("Activity outlier beyond median ±", self.qc_mad)
        self.qc_revival.valueChanged.connect(self._refresh)
        for w in (self.qc_hours, self.qc_possible, self.qc_mad):
            w.valueChanged.connect(self._refresh)
        self.qc_look_past.toggled.connect(self._refresh)
        note = QLabel("Dead animals are excluded automatically. Outliers (per group, on mean counts per valid "
                      "minute) and 'possibly dead' animals are only flagged: tick them in the Deaths & QC tab to exclude.")
        note.setWordWrap(True)
        form.addRow(note)
        return box

    def _build_analysis_box(self) -> QGroupBox:
        box = QGroupBox("6. Sleep, activity, anticipation and rhythms")
        form = QFormLayout(box)

        def spin(lo, hi, val, suffix, dec=None):
            w = QDoubleSpinBox() if dec is not None else QSpinBox()
            w.setRange(lo, hi)
            if dec is not None:
                w.setDecimals(dec)
            w.setValue(val)
            w.setSuffix(suffix)
            w.valueChanged.connect(self._mark_results_stale)
            return w

        d = AnalysisSettings()
        self.an_bout = spin(1, 60, d.min_bout_minutes, " min")
        self.an_short = spin(0.5, 12, d.anticipation_short_h, " h", 1)
        self.an_long = spin(1, 24, d.anticipation_long_h, " h", 1)
        self.an_order = spin(1, 9, d.sg_order, "")
        self.an_frame = spin(5, 1439, d.sg_frame_min, " min")
        self.an_frame.setSingleStep(2)
        self.an_dist = spin(10, 720, d.min_peak_distance_min, " min")
        self.an_search = spin(1, 12, d.peak_search_h, " h", 1)
        self.an_inter = spin(6, 240, d.depth_intermediate_min, " min")
        self.an_deep = spin(7, 600, d.depth_deep_min, " min")
        self.an_brief = spin(1, 5, d.brief_awakening_max_min, " min")
        self.an_rbin = QComboBox()
        self.an_rbin.addItems(["15", "30", "60", "120"])
        self.an_rbin.setCurrentText(str(d.rhythm_bin_min))
        self.an_rbin.currentTextChanged.connect(self._mark_results_stale)
        self.an_rvalid = spin(10, 100, int(d.rhythm_min_valid_fraction * 100), " % valid minutes")
        self.an_rtivity = QCheckBox("Also compute Rtivity-compatible IS / IV / RA")
        self.an_rtivity.setToolTip("1-min data, complete lights-on to lights-on days; IV and RA per day then averaged "
                                   "(as Rtivity / ActCR). Extra columns IS_rtivity, IV_rtivity, RA_rtivity.")
        self.an_rtivity.toggled.connect(self._mark_results_stale)
        form.addRow("Sleep = inactivity of at least", self.an_bout)
        form.addRow("Depth: intermediate / deep from", self._pair(self.an_inter, self.an_deep))
        form.addRow("Brief awakening: at most", self.an_brief)
        form.addRow("Anticipation: last … of …", self._pair(self.an_short, self.an_long))
        form.addRow("Phase: SG filter order / frame", self._pair(self.an_order, self.an_frame))
        form.addRow("Phase: min. peak distance", self.an_dist)
        form.addRow("Phase: search ± around transition", self.an_search)
        form.addRow("IS / IV: bin size (min)", self.an_rbin)
        form.addRow("IS / IV: a bin needs at least", self.an_rvalid)
        form.addRow("", self.an_rtivity)
        run = QPushButton("Run analysis")
        run.clicked.connect(self._on_run_analysis)
        form.addRow(run)
        return box

    @staticmethod
    def _pair(a: QWidget, b: QWidget) -> QWidget:
        w = QWidget()
        lay = QHBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(a)
        lay.addWidget(b)
        return w

    # ---------------------------------------------------------------- plots
    def _build_plots_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        row1 = QHBoxLayout()
        self.pl_type = QComboBox()
        self.pl_type.addItems(P.PLOT_TYPES)
        self.pl_block = QComboBox()
        self.pl_block.setMinimumWidth(120)
        self.pl_bin = QSpinBox()
        self.pl_bin.setRange(1, 240)
        self.pl_bin.setValue(30)
        self.pl_bin.setSuffix(" min bins")
        self.pl_mean = QCheckBox("Show average day")
        self.pl_param = QComboBox()
        self.pl_param.setMinimumWidth(240)
        self.pl_day = QSpinBox()
        self.pl_day.setRange(1, 400)
        self.pl_day.setPrefix("day ")
        self.pl_nrep = QSpinBox()
        self.pl_nrep.setRange(0, 64)
        self.pl_nrep.setValue(4)
        self.pl_nrep.setSpecialValueText("all animals")
        self.pl_nrep.setSuffix(" per group")
        self.pl_surv_excl = QPushButton("Exclude animals…")
        self.pl_surv_excl.clicked.connect(self._on_survival_exclusions)
        self._pl_widgets = {
            "block": [QLabel("Block:"), self.pl_block], "bin": [self.pl_bin], "mean": [self.pl_mean],
            "param": [QLabel("Parameter:"), self.pl_param], "day": [self.pl_day], "nrep": [self.pl_nrep],
            "age": [self.pl_surv_excl],
        }
        row1.addWidget(QLabel("Plot:"))
        row1.addWidget(self.pl_type)
        for ws in self._pl_widgets.values():
            for x in ws:
                row1.addWidget(x)
        row1.addStretch(1)
        lay.addLayout(row1)
        row2 = QHBoxLayout()
        draw = QPushButton("Draw")
        draw.clicked.connect(self._draw_plot)
        save = QPushButton("Save figure…")
        save.clicked.connect(self._save_plot)
        export = QPushButton("Export plotted data (CSV)…")
        export.clicked.connect(self._export_plot_data)
        self.pl_info = QLabel("")
        for x in (draw, save, export):
            row2.addWidget(x)
        row2.addWidget(self.pl_info, 1)
        lay.addLayout(row2)
        self.pl_figure = Figure(figsize=(9, 6), constrained_layout=True)
        self.pl_canvas = FigureCanvasQTAgg(self.pl_figure)
        lay.addWidget(NavigationToolbar2QT(self.pl_canvas, self))
        lay.addWidget(self.pl_canvas, 1)
        self.pl_type.currentTextChanged.connect(self._on_plot_type)
        self._pl_data = None
        self._pl_survival = None
        self._on_plot_type(self.pl_type.currentText())
        return w

    _PLOT_CONTROLS = {
        "Activity over days": {"block", "bin"},
        "Activity: average day": {"block", "bin"},
        "Sleep over days": {"block", "bin"},
        "Sleep: average day": {"block", "bin"},
        "Average actograms": {"block", "bin"},
        "Spaghetti (days overlaid)": {"block", "bin", "mean"},
        "Boxplot of a parameter": {"param"},
        "Sleep bout onsets per ZT hour": {"block"},
        "Hypnogram (representative animals)": {"block", "day", "nrep"},
        "Survival (whole recording)": {"age"},
    }

    def _on_plot_type(self, name: str) -> None:
        show = self._PLOT_CONTROLS.get(name, set())
        for key, ws in self._pl_widgets.items():
            for x in ws:
                x.setVisible(key in show)
        self.pl_bin.setValue(10 if name.startswith("Spaghetti") else 30)
        self._refresh_plot_choices()

    def _refresh_plot_choices(self) -> None:
        names = [b.name for b in self.exp.analysis_blocks()]
        cur = self.pl_block.currentText()
        self.pl_block.clear()
        self.pl_block.addItems(names)
        if cur in names:
            self.pl_block.setCurrentText(cur)
        params = []
        if getattr(self, "results", None) is not None:
            skip = {"monitor", "channel", *FLAG_COLUMNS}
            params = [c for c in self.results.columns
                      if c not in skip and pd.api.types.is_numeric_dtype(self.results[c])]
        cur = self.pl_param.currentText()
        self.pl_param.clear()
        self.pl_param.addItems(params)
        if cur in params:
            self.pl_param.setCurrentText(cur)

    def _draw_plot(self) -> None:
        self._refresh_plot_choices()
        name = self.pl_type.currentText()
        fig = self.pl_figure
        fig.clear()
        self._pl_data = None
        self.pl_info.setText("")
        block = None
        if self.exp.analysis_blocks():
            try:
                block = self.exp.block(self.pl_block.currentText())
            except KeyError:
                block = self.exp.analysis_blocks()[0]
        min_bout = self.an_bout.value()
        try:
            if name == "Survival (whole recording)":
                if not self.exp.monitors:
                    raise ValueError("Load monitor files first.")
                tab = survival_table(self.exp, self.qc_settings(), self.age_start.value(), self.exp.survival_excluded)
                summ = survival_summary(tab)
                self._pl_survival = (tab, summ)
                P.plot_survival(fig, self.exp, summ)
                empty = tab.loc[tab["status"] == "empty", "animal_id"].tolist()
                mine = tab.loc[tab["excluded"] & (tab["status"] != "empty"), "animal_id"].tolist()
                self.pl_info.setText(f"Empty channels excluded: {', '.join(empty) if empty else 'none'}. "
                                     f"Excluded by you: {', '.join(mine) if mine else 'none'}.")
            elif name == "Boxplot of a parameter":
                P.plot_boxplot(fig, self.exp, self.results, self.pl_param.currentText())
            elif block is None:
                raise ValueError("Set a window first.")
            elif name in ("Activity over days", "Sleep over days"):
                self._pl_data = P.plot_over_days(fig, self.exp, block, "sleep" if name.startswith("Sleep") else "activity",
                                                 self.pl_bin.value(), min_bout)
            elif name in ("Activity: average day", "Sleep: average day"):
                self._pl_data = P.plot_average_day(fig, self.exp, block, "sleep" if name.startswith("Sleep") else "activity",
                                                   self.pl_bin.value(), min_bout)
            elif name == "Average actograms":
                P.plot_actograms(fig, self.exp, block, self.pl_bin.value())
            elif name.startswith("Spaghetti"):
                self._pl_data = P.plot_spaghetti(fig, self.exp, block, self.pl_bin.value(), self.pl_mean.isChecked())
            elif name.startswith("Sleep bout onsets"):
                self._pl_data = P.plot_bout_onsets(fig, self.exp, block, min_bout)
            elif name.startswith("Hypnogram"):
                P.plot_hypnogram(fig, self.exp, block, self.pl_day.value() - 1, self.pl_nrep.value() or None, min_bout)
        except ValueError as exc:
            fig.clear()
            P._empty(fig, str(exc))
        self.pl_canvas.draw_idle()

    def _on_survival_exclusions(self) -> None:
        """Dialog to choose animals left out of the survival curves and statistics."""
        if not self.exp.monitors:
            QMessageBox.information(self, "Survival", "Load monitor files first.")
            return
        tab = survival_table(self.exp, self.qc_settings(), self.age_start.value(), self.exp.survival_excluded)
        dlg = QDialog(self)
        dlg.setWindowTitle("Animals excluded from survival")
        dlg.resize(820, 600)
        lay = QVBoxLayout(dlg)
        lay.addWidget(QLabel("Tick the animals to leave out of the survival curves and statistics. "
                             "Empty channels are always excluded."))
        cols = ["Exclude", "Animal", "Group", "Status", "Age at death / censoring (d)", "Notes"]
        t = QTableWidget(len(tab), len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setEditTriggers(QAbstractItemView.NoEditTriggers)
        for r, rec in enumerate(tab.itertuples(index=False)):
            check = QTableWidgetItem()
            empty = rec.status == "empty"
            check.setFlags(Qt.ItemIsUserCheckable | (Qt.NoItemFlags if empty else Qt.ItemIsEnabled))
            check.setCheckState(Qt.Checked if rec.excluded else Qt.Unchecked)
            check.setData(Qt.UserRole, rec.animal_id)
            t.setItem(r, 0, check)
            age = "" if pd.isna(rec.age_days) else f"{rec.age_days:.2f}"
            status = rec.status if empty else (rec.status + (" (censored)" if rec.event == 0 else ""))
            for c, v in enumerate([rec.animal_id, rec.group, status, age, rec.notes], start=1):
                t.setItem(r, c, QTableWidgetItem(str(v)))
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(t, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        clear = buttons.addButton("Clear all", QDialogButtonBox.ResetRole)
        clear.clicked.connect(lambda: [t.item(r, 0).setCheckState(Qt.Unchecked)
                                       for r in range(t.rowCount()) if t.item(r, 0).flags() & Qt.ItemIsEnabled])
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        if dlg.exec() == QDialog.Accepted:
            self.exp.survival_excluded = {
                t.item(r, 0).data(Qt.UserRole) for r in range(t.rowCount())
                if t.item(r, 0).checkState() == Qt.Checked and t.item(r, 0).flags() & Qt.ItemIsEnabled
            }
            self._rebuild_results()
            self.pl_type.setCurrentText("Survival (whole recording)")
            self._draw_plot()

    def _save_plot(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save figure", "figure.png", "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if path:
            self.pl_figure.savefig(path, dpi=300)
            self.statusBar().showMessage(f"Saved {Path(path).name}")

    def _export_plot_data(self) -> None:
        name = self.pl_type.currentText()
        if name.startswith("Survival") and self._pl_survival is not None:
            path, _ = QFileDialog.getSaveFileName(self, "Export survival (prefix)", "survival", "CSV prefix (*)")
            if path:
                files = export_survival_csv(*self._pl_survival, str(Path(path).with_suffix("")))
                self.statusBar().showMessage("Saved " + ", ".join(Path(f).name for f in files))
            return
        if isinstance(self._pl_data, pd.DataFrame) and len(self._pl_data):
            path, _ = QFileDialog.getSaveFileName(self, "Export plotted data", "plot_data.csv", "CSV (*.csv)")
            if path:
                self._pl_data.round(5).to_csv(path)
                self.statusBar().showMessage(f"Saved {Path(path).name}")
            return
        QMessageBox.information(self, "Export", "This plot has no table to export (or nothing is drawn yet). "
                                "For boxplots, export the results CSV.")

    def _build_results_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        self.results_info = QLabel("Press “Run analysis” (section 6) to compute the results.")
        self.results_info.setWordWrap(True)
        lay.addWidget(self.results_info)
        self.results_table = QTableWidget(0, 0)
        self.results_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.results_table.setSortingEnabled(True)
        lay.addWidget(self.results_table, 1)
        row = QHBoxLayout()
        export = QPushButton("Export results (CSV)…")
        export.clicked.connect(self._on_export_results)
        row.addWidget(export)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    def analysis_settings(self) -> AnalysisSettings:
        return AnalysisSettings(
            min_bout_minutes=self.an_bout.value(),
            anticipation_short_h=self.an_short.value(),
            anticipation_long_h=self.an_long.value(),
            sg_order=self.an_order.value(),
            sg_frame_min=self.an_frame.value(),
            min_peak_distance_min=self.an_dist.value(),
            peak_search_h=self.an_search.value(),
            rhythm_bin_min=int(self.an_rbin.currentText()),
            rhythm_min_valid_fraction=self.an_rvalid.value() / 100,
            rtivity_compatible=self.an_rtivity.isChecked(),
            depth_intermediate_min=self.an_inter.value(),
            depth_deep_min=self.an_deep.value(),
            brief_awakening_max_min=self.an_brief.value(),
        )

    def _mark_results_stale(self, *_) -> None:
        if getattr(self, "results", None) is not None:
            self.results = None
            self.results_table.setRowCount(0)
            self.results_info.setText("<span style='color:#b36b00'>Inputs changed: press “Run analysis” again.</span>")

    def _on_run_analysis(self) -> None:
        try:
            self.analysed = analyse(self.exp, self.analysis_settings())
            self.results = self._full_results()
        except ValueError as exc:
            QMessageBox.warning(self, "Analysis", str(exc))
            return
        self._fill_results_table()
        self._refresh_plot_choices()
        self.tabs.setCurrentIndex(2)

    def _full_results(self) -> pd.DataFrame:
        return full_results(self.exp, self.analysed, self.qc_settings(), self.age_start.value(), self.exp_name.text())

    def _rebuild_results(self, *_) -> None:
        """Experiment name, age at start or survival exclusions changed: update those
        columns without repeating the analysis."""
        if getattr(self, "results", None) is not None:
            self.results = self._full_results()
            self._fill_results_table()

    def _fill_results_table(self) -> None:
        r = self.results
        t = self.results_table
        t.setSortingEnabled(False)
        hidden = {"block_start", "block_end", "lights_on", "lights_off", "monitor", "channel"}
        cols = [c for c in r.columns if c not in hidden]
        t.setColumnCount(len(cols))
        t.setHorizontalHeaderLabels(cols)
        t.setRowCount(len(r))
        for i, rec in enumerate(r[cols].itertuples(index=False)):
            for j, v in enumerate(rec):
                item = QTableWidgetItem()
                if v is pd.NA:
                    pass  # empty cell
                elif isinstance(v, (float, np.floating)):
                    item.setData(Qt.DisplayRole, None if np.isnan(v) else round(float(v), 3))
                elif isinstance(v, (int, np.integer)) and not isinstance(v, bool):
                    item.setData(Qt.DisplayRole, int(v))  # Qt does not accept numpy integers
                else:
                    item.setData(Qt.DisplayRole, str(v))
                t.setItem(i, j, item)
        t.resizeColumnsToContents()
        t.setSortingEnabled(True)
        blocks = self.exp.analysis_blocks()
        where = (f"window {blocks[0].start:%Y-%m-%d %H:%M} → {blocks[0].end:%Y-%m-%d %H:%M}" if not self.exp.blocks
                 else f"{len(blocks)} blocks (one row per animal and block)")
        notes = ""
        if self.age_start.value() == 0:
            notes += " Age at start is 0, so ages are days of recording (set it in section 1)."
        if r.attrs["n_inconsistent"]:
            notes += (f" {r.attrs['n_inconsistent']} row(s) alive in the block but dead before its end according to the "
                      "whole recording: days_to_death left empty; check the death settings.")
        self.results_info.setText(
            f"{len(r)} rows ({r.attrs['n_analysed']} analysed; the others have empty results), {where}, "
            f"{self.exp.light.label} (lights on {self.exp.light.lights_on:%H:%M}). Sleep and activity are normalised "
            "by valid time (per day / per light or dark phase). Click a header to sort." + notes
        )

    def _on_export_results(self) -> None:
        if self.results is None:
            QMessageBox.information(self, "Export", "Run the analysis first.")
            return
        name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in self.exp_name.text().strip())
        default = f"results_{name}.csv" if name else "results.csv"
        path, _ = QFileDialog.getSaveFileName(self, "Export results", default, "CSV (*.csv)")
        if path:
            export_results_csv(self.results, path)
            self.statusBar().showMessage(f"Saved {Path(path).name}")

    def _build_qc_tab(self) -> QWidget:
        w = QWidget()
        lay = QVBoxLayout(w)
        top = QHBoxLayout()
        top.addWidget(QLabel("Block:"))
        self.qc_block_combo = QComboBox()
        self.qc_block_combo.setMinimumWidth(160)
        self.qc_block_combo.currentTextChanged.connect(lambda *_: (self._fill_qc_table(), self._redraw()))
        top.addWidget(self.qc_block_combo)
        top.addStretch(1)
        lay.addLayout(top)
        self.qc_summary = QLabel("")
        self.qc_summary.setWordWrap(True)
        lay.addWidget(self.qc_summary)
        self.qc_table = QTableWidget(0, len(QC_COLUMNS))
        self.qc_table.setHorizontalHeaderLabels([c[0] for c in QC_COLUMNS])
        self.qc_table.setSortingEnabled(False)
        self.qc_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.qc_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.qc_table.horizontalHeader().setStretchLastSection(True)
        self.qc_table.itemChanged.connect(self._on_exclusion_toggled)
        lay.addWidget(self.qc_table, 1)
        row = QHBoxLayout()
        export = QPushButton("Export table (CSV)…")
        export.clicked.connect(self._on_export_qc)
        clear = QPushButton("Clear manual exclusions in this block")
        clear.clicked.connect(self._on_clear_exclusions)
        row.addWidget(export)
        row.addWidget(clear)
        row.addStretch(1)
        lay.addLayout(row)
        return w

    # ------------------------------------------------------------- monitors
    def _on_add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(self, "Select DAM monitor files", "", "DAM files (*.txt *.csv);;All files (*)")
        if paths:
            self.load_paths(paths)

    def load_paths(self, paths: list[str]) -> None:
        """Load monitor files (also used by tests / scripts)."""
        first_load = not self.exp.monitors
        for p in paths:
            try:
                self.exp.add_monitor(p)
            except ValueError as exc:
                QMessageBox.warning(self, "Could not load file", str(exc))
        self._refresh_monitor_table()
        if first_load and self.exp.monitors:
            self._on_detect_lights(quiet=True)
        if not self._window_user_set:
            self._reset_window(common_only=True)
        else:
            self._update_window_info()
        self._refresh_monitor_combos()
        self._refresh()

    def _on_remove_monitor(self) -> None:
        rows = {i.row() for i in self.monitor_table.selectedIndexes()}
        for r in rows:
            self.exp.remove_monitor(int(self.monitor_table.item(r, 0).text()))
        self._refresh_monitor_table()
        self._refresh_monitor_combos()
        if not self._window_user_set:
            self._reset_window(common_only=True)
        self._on_apply_groups(quiet=True)
        self._refresh()

    def _refresh_monitor_table(self) -> None:
        t = self.monitor_table
        t.setRowCount(0)
        for mid, m in sorted(self.exp.monitors.items()):
            span = m.valid_span
            r = t.rowCount()
            t.insertRow(r)
            vals = [str(mid), "—", "—", "0", f"{100 * m.missing_fraction:.1f}"]
            if span:
                days = m.n_valid_minutes / 1440
                vals = [str(mid), f"{span[0]:%Y-%m-%d %H:%M}", f"{span[1]:%Y-%m-%d %H:%M}", f"{days:.1f}", f"{100 * m.missing_fraction:.1f}"]
            for c, v in enumerate(vals):
                t.setItem(r, c, QTableWidgetItem(v))

    # ---------------------------------------------------------------- light
    def current_light(self) -> LightSchedule | None:
        on, off = self.lights_on.time(), self.lights_off.time()
        try:
            return LightSchedule(dtime(on.hour(), on.minute()), dtime(off.hour(), off.minute()))
        except ValueError:
            return None

    def _on_light_changed(self) -> None:
        self.exp.light = self.current_light()
        self.light_label.setText(self.exp.light.label if self.exp.light else "invalid")
        self._mark_results_stale()

    def _on_detect_lights(self, quiet: bool = False) -> None:
        sched = self.exp.propose_light_schedule()
        if sched is None:
            if not quiet:
                QMessageBox.information(self, "Light schedule", "No light transitions were found in the loaded data.")
            return
        self.lights_on.setTime(QTime(sched.lights_on.hour, sched.lights_on.minute))
        self.lights_off.setTime(QTime(sched.lights_off.hour, sched.lights_off.minute))
        self._on_light_changed()
        self.statusBar().showMessage(f"Light schedule proposed from the light-sensor column: {sched.label}. Edit if needed.")

    # --------------------------------------------------------------- window
    def _reset_window(self, common_only: bool) -> None:
        span = self.exp.common_valid_span() if common_only else self.exp.full_span()
        if span is None:
            span = self.exp.full_span()
        if span is None:
            return
        self._window_user_set = False
        self._set_window_widgets(*span)
        self._apply_window()

    def _set_window_widgets(self, start: pd.Timestamp, end: pd.Timestamp) -> None:
        for w, ts in ((self.win_start, start), (self.win_end, end)):
            w.blockSignals(True)
            w.setDateTime(_to_qdatetime(ts))
            w.blockSignals(False)

    def _on_window_edited(self) -> None:
        self._window_user_set = True
        self._apply_window()
        self._refresh()

    def _apply_window(self) -> None:
        try:
            self.exp.set_window(_to_timestamp(self.win_start.dateTime()), _to_timestamp(self.win_end.dateTime()))
        except ValueError as exc:
            self.exp.window = None
            self.window_info.setText(f"<span style='color:#b00'>{exc}</span>")
            return
        self._update_window_info()

    def _update_window_info(self) -> None:
        if self.exp.window is None:
            self.window_info.setText("")
            return
        start, end = self.exp.window
        days = (end - start) / pd.Timedelta(days=1)
        text = f"{days:.2f} days. "
        warns = self.exp.window_warnings()
        if warns:
            text += "<br><span style='color:#b36b00'>" + "<br>".join(warns) + "</span>"
        else:
            text += "All monitors have complete data in the window."
        self.window_info.setText(text)

    # --------------------------------------------------------------- groups
    def _draw_qc_markers(self, ax, animals: list[str]) -> None:
        qc = self._current_qc()
        if qc is None:
            return
        excluded = self.exp.excluded_for(self.current_qc_block())
        row_of = {a: i for i, a in enumerate(animals)}
        q = qc[qc["animal_id"].isin(row_of)]
        dead = q[(q["status"] == DEAD) & q["time_of_death"].notna()]
        if len(dead):
            ax.scatter(mdates.date2num(pd.DatetimeIndex(dead["time_of_death"])), [row_of[a] + 0.5 for a in dead["animal_id"]],
                       marker="x", color="red", s=18, lw=1.2, label=f"time of death ({self.current_qc_block()})", zorder=3)
        poss = q[(q["status"] == POSSIBLY_DEAD) & q["last_activity_in_block"].notna()]
        if len(poss):
            ax.scatter(mdates.date2num(pd.DatetimeIndex(poss["last_activity_in_block"])), [row_of[a] + 0.5 for a in poss["animal_id"]],
                       marker="x", color="orange", s=18, lw=1.2, label="possibly dead (last activity)", zorder=3)
        flagged = [row_of[a] + 0.5 for a in q.loc[(q["outlier"] != "") | q["animal_id"].isin(excluded), "animal_id"]]
        if flagged:
            ax.scatter([ax.get_xlim()[0]] * len(flagged), flagged, marker=">", color="orange", s=20, clip_on=False,
                       label="outlier / excluded by you", zorder=3)
        if len(dead) or len(poss) or flagged:
            self.figure.legend(loc="outside lower center", ncol=3, fontsize=8, frameon=False)

    def _refresh_monitor_combos(self) -> None:
        ids = [str(m) for m in sorted(self.exp.monitors)]
        for r in range(self.group_table.rowCount()):
            combo = self.group_table.cellWidget(r, 1)
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(ids)
            if current in ids:
                combo.setCurrentText(current)
            combo.blockSignals(False)

    def _add_group_row(self, group: str = "", monitor: int | None = None, spec: str = "") -> None:
        r = self.group_table.rowCount()
        self.group_table.insertRow(r)
        self.group_table.setItem(r, 0, QTableWidgetItem(group if isinstance(group, str) else ""))
        combo = QComboBox()
        combo.addItems([str(m) for m in sorted(self.exp.monitors)])
        if monitor is not None:
            combo.setCurrentText(str(monitor))
        self.group_table.setCellWidget(r, 1, combo)
        self.group_table.setItem(r, 2, QTableWidgetItem(spec))

    def _remove_group_row(self) -> None:
        for r in sorted({i.row() for i in self.group_table.selectedIndexes()}, reverse=True):
            self.group_table.removeRow(r)
        self._sync_info_table()

    def _sync_info_table(self, *_) -> None:
        """One row per group name of the group table, keeping what was already typed."""
        cells = [self.group_table.item(r, 0) for r in range(self.group_table.rowCount())]
        names = list(dict.fromkeys(c.text().strip() for c in cells if c is not None and c.text().strip()))
        t = self.info_table
        old = [t.item(r, 0).text() for r in range(t.rowCount())]
        if names == old:
            return
        gone, new = [n for n in old if n not in names], [n for n in names if n not in old]
        if len(gone) == 1 and len(new) == 1 and new[0] not in self._group_info:  # renamed group
            self._group_info[new[0]] = self._group_info.pop(gone[0], {})
        t.blockSignals(True)
        t.setRowCount(len(names))
        for r, name in enumerate(names):
            label = QTableWidgetItem(name)
            label.setFlags(Qt.ItemIsEnabled)
            t.setItem(r, 0, label)
            for c, f in enumerate(INFO_FIELDS, start=1):
                t.setItem(r, c, QTableWidgetItem(self._group_info.get(name, {}).get(f, "")))
        t.blockSignals(False)

    def _on_info_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            return
        name = self.info_table.item(item.row(), 0).text()
        self._group_info.setdefault(name, {})[INFO_FIELDS[item.column() - 1]] = item.text().strip()
        self.exp.groups.info = self._current_info()
        self._rebuild_results()

    def _current_info(self) -> dict[str, dict[str, str]]:
        return {g: dict(v) for g, v in self._group_info.items()}

    def _groups_from_table(self) -> GroupSet:
        gs = GroupSet()
        for r in range(self.group_table.rowCount()):
            name = (self.group_table.item(r, 0).text() if self.group_table.item(r, 0) else "").strip()
            spec = (self.group_table.item(r, 2).text() if self.group_table.item(r, 2) else "").strip()
            combo = self.group_table.cellWidget(r, 1)
            if not name and not spec:
                continue
            if not combo.currentText():
                raise ValueError(f"Row {r + 1}: load a monitor first")
            try:
                gs.add_spec(name, int(combo.currentText()), spec)
            except ValueError as exc:
                raise ValueError(f"Row {r + 1}: {exc}") from exc
        return gs

    def _on_apply_groups(self, quiet: bool = False) -> None:
        try:
            groups = self._groups_from_table()
            groups.info = self._current_info()
            self.exp.groups = groups
        except ValueError as exc:
            if not quiet:
                QMessageBox.warning(self, "Invalid groups", str(exc))
            return
        n = len(self.exp.groups.animals())
        self.statusBar().showMessage(f"{len(self.exp.groups)} group(s), {n} animals." if n else "No groups defined: showing all channels.")
        self._refresh()

    def _on_save_groups(self) -> None:
        self._on_apply_groups()
        path, _ = QFileDialog.getSaveFileName(self, "Save groups", "groups.json", "JSON (*.json)")
        if path:
            self.exp.groups.save_json(path)

    def _on_load_groups(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Load groups", "", "JSON (*.json)")
        if path:
            self.set_groups(GroupSet.load_json(path))

    def set_groups(self, gs: GroupSet) -> None:
        self.group_table.setRowCount(0)
        self.info_table.setRowCount(0)
        self._group_info = {g: dict(v) for g, v in gs.info.items()}
        for name, mon, spec in gs.spec_rows():
            self._add_group_row(name, mon, spec)
        self._on_apply_groups()

    # ------------------------------------------------------------------- QC
    def qc_settings(self) -> QCSettings:
        return QCSettings(
            inactivity_hours=self.qc_hours.value(),
            look_past_window=self.qc_look_past.isChecked(),
            possible_death_hours=self.qc_possible.value(),
            outlier_mad=self.qc_mad.value(),
            revival_min_active=self.qc_revival.value(),
        )

    def _refresh(self) -> None:
        """Re-run QC for the current inputs, then update the table and the plot."""
        self._mark_results_stale()
        self.exp.qc = None
        if self.exp.monitors and self.exp.analysis_blocks():
            try:
                self.exp.qc = run_qc_blocks(self.exp, self.qc_settings())
            except ValueError as exc:
                self.statusBar().showMessage(f"QC not run: {exc}")
        self._refresh_block_combo()
        if hasattr(self, "pl_block"):
            self._refresh_plot_choices()
        self._fill_qc_table()
        self._redraw()

    def _refresh_block_combo(self) -> None:
        names = [b.name for b in self.exp.analysis_blocks()]
        combo = self.qc_block_combo
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(names)
        if current in names:
            combo.setCurrentText(current)
        combo.blockSignals(False)

    def current_qc_block(self) -> str:
        return self.qc_block_combo.currentText() or DEFAULT_BLOCK

    def _current_qc(self) -> pd.DataFrame | None:
        if self.exp.qc is None:
            return None
        return self.exp.qc[self.exp.qc["block"] == self.current_qc_block()]

    def _fill_qc_table(self) -> None:
        t = self.qc_table
        t.blockSignals(True)
        t.setRowCount(0)
        qc = self._current_qc()
        excluded = self.exp.excluded_for(self.current_qc_block())
        if qc is None:
            self.qc_summary.setText("Load monitors and set a window to run death detection.")
            t.blockSignals(False)
            return
        t.setRowCount(len(qc))
        for r, rec in enumerate(qc.itertuples(index=False)):
            auto = rec.status in (DEAD, NO_DATA)
            check = QTableWidgetItem()
            flags = Qt.ItemIsUserCheckable | (Qt.NoItemFlags if auto else Qt.ItemIsEnabled)
            check.setFlags(flags)
            check.setCheckState(Qt.Checked if auto or rec.animal_id in excluded else Qt.Unchecked)
            check.setData(Qt.UserRole, rec.animal_id)
            t.setItem(r, 0, check)
            for c, (_, attr, fmt) in enumerate(QC_COLUMNS[1:], start=1):
                val = getattr(rec, attr)
                text = "" if val is None or (isinstance(val, float) and np.isnan(val)) or val is pd.NaT else fmt(val)
                item = QTableWidgetItem(text)
                if rec.status == DEAD or rec.status == NO_DATA:
                    item.setForeground(Qt.darkRed)
                elif rec.status == POSSIBLY_DEAD or rec.outlier:
                    item.setForeground(Qt.darkYellow)
                t.setItem(r, c, item)
        t.blockSignals(False)
        self._update_qc_summary()

    def _update_qc_summary(self) -> None:
        if self.exp.qc is None:
            return
        summ = summarize(self.exp.qc, self.exp.excluded_manual, self.current_qc_block())
        lines = [
            f"<b>{g.group}</b>: {g.total} animals — {g.dead} dead, {g.no_data} without data, "
            f"{g.possibly_dead} possibly dead, {g.outliers} activity outliers, "
            f"{g.manually_excluded} excluded by you → <b>{g.analysed} analysed</b>"
            for g in summ.itertuples()
        ]
        self.qc_summary.setText("<br>".join(lines))

    def _on_exclusion_toggled(self, item: QTableWidgetItem) -> None:
        if item.column() != 0 or not (item.flags() & Qt.ItemIsEnabled):
            return
        aid = item.data(Qt.UserRole)
        excluded = self.exp.excluded_for(self.current_qc_block())
        if item.checkState() == Qt.Checked:
            excluded.add(aid)
        else:
            excluded.discard(aid)
        self._mark_results_stale()
        self._update_qc_summary()
        self._redraw()

    def _on_clear_exclusions(self) -> None:
        self.exp.excluded_for(self.current_qc_block()).clear()
        self._mark_results_stale()
        self._fill_qc_table()
        self._redraw()

    def _on_export_qc(self) -> None:
        if self.exp.qc is None:
            QMessageBox.information(self, "Export", "Nothing to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export deaths and QC", "deaths_qc.csv", "CSV (*.csv)")
        if path:
            export_qc_csv(self.exp.qc, self.exp.excluded_manual, path)
            self.statusBar().showMessage(f"Saved {Path(path).name}")

    # ----------------------------------------------------------------- plot
    def _redraw(self) -> None:
        self.figure.clear()
        ax = self.figure.add_subplot(111)
        if not self.exp.monitors or self.exp.window is None:
            ax.text(0.5, 0.5, "Load DAM monitor files to see an overview", ha="center", va="center", transform=ax.transAxes)
            ax.set_axis_off()
            self.canvas.draw_idle()
            return
        ov = build_overview(self.exp, bin_minutes=60)
        cmap = matplotlib_cmap()
        x0 = mdates.date2num(ov.bin_starts[0])
        x1 = mdates.date2num(ov.bin_starts[-1] + pd.Timedelta(minutes=ov.bin_minutes))
        im = ax.imshow(
            np.log1p(ov.matrix),
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            extent=(x0, x1, len(ov.animals), 0),
        )
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
        n = len(ov.animals)
        if n <= 40:
            ax.set_yticks(np.arange(n) + 0.5)
            ax.set_yticklabels(ov.animals, fontsize=6)
        else:
            ax.set_yticks([])
            ax.set_ylabel(f"{n} animals (group / monitor / channel order)")
        # group separators
        for i in range(1, n):
            if ov.group_of_row[i] != ov.group_of_row[i - 1]:
                ax.axhline(i, color="white", lw=1.5)
        if self.exp.groups.names:
            ticks, labels = [], []
            start = 0
            for i in range(1, n + 1):
                if i == n or ov.group_of_row[i] != ov.group_of_row[start]:
                    ticks.append((start + i) / 2)
                    labels.append(ov.group_of_row[start])
                    start = i
            ax2 = ax.secondary_yaxis("right")
            ax2.set_yticks(ticks)
            ax2.set_yticklabels(labels, fontsize=9)
        for b in self.exp.blocks:
            for t_ in (b.start, b.end):
                xv = mdates.date2num(t_)
                if x0 <= xv <= x1:
                    ax.axvline(xv, color="white", lw=1, ls="--")
            xm = mdates.date2num(b.start + (b.end - b.start) / 2)
            if x0 <= xm <= x1:
                ax.text(xm, -0.5, b.name, ha="center", va="bottom", fontsize=7, clip_on=False)
        self._draw_qc_markers(ax, ov.animals)
        cbar = self.figure.colorbar(im, ax=ax, pad=0.08)
        cbar.set_label("log(1 + mean counts/min per hour)")
        ax.set_title("Activity per animal (grey = no valid data)", fontsize=11, pad=16 if self.exp.blocks else 6)
        self.canvas.draw_idle()


def _fmt_time(v) -> str:
    return f"{pd.Timestamp(v):%Y-%m-%d %H:%M}"


# (header, attribute, formatter); first column is the exclusion checkbox
QC_COLUMNS = [
    ("Exclude", None, None),
    ("Animal", "animal_id", str),
    ("Group", "group", str),
    ("Status", "status", str),
    ("Time of death", "time_of_death", _fmt_time),
    ("Day", "days_from_block_start", lambda v: f"{v:.2f}"),
    ("Final inactivity (h)", "final_inactivity_h", lambda v: f"{v:.1f}"),
    ("Counts/min", "mean_counts_per_min", lambda v: f"{v:.3f}"),
    ("Robust z", "robust_z", lambda v: f"{v:+.2f}"),
    ("Outlier", "outlier", str),
    ("Notes", "notes", str),
]


def matplotlib_cmap():
    import matplotlib

    cmap = matplotlib.colormaps["viridis"].copy()
    cmap.set_bad("#bdbdbd")
    return cmap
