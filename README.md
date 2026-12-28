# DAM Analyzer

A desktop app to analyse locomotor activity recorded with TriKinetics *Drosophila* Activity
Monitors (DAM2, 1-minute bins) under light-dark cycles. It combines in one place:

* **Quality control**: missing-data handling, death detection (with time of death), activity outliers,
  per-block exclusions.
* **Sleep and activity**: sleep amount, bouts, latency, activity and waking activity
  (SleepMat definitions), sleep depth by bout duration, P(Wake) / P(Doze), brief awakenings.
* **Anticipation**: SleepMat anticipation index and PHASE-style anticipation phase.
* **Rhythm robustness**: IS, IV, RA (M10 / L5), Lomb-Scargle power at 24 h and 12 h, autocorrelation
  rhythmicity index; optional Rtivity-compatible IS / IV / RA.
* **Blocks**: analyse long experiments (e.g. 90 days) week by week with user-defined periods.
* **Survival**: Kaplan-Meier curves by group with log-rank tests.
* **Plots**: group time courses, average day, average actograms, spaghetti plots, boxplots with
  individual points, bout-onset heatmaps, hypnograms.
* **Export**: one CSV row per animal and block with every parameter (animals not analysed are
  kept, with empty results), plus QC and survival tables.

## Download (no Python needed)

Ready-to-use builds are attached to each [release](https://github.com/joseduhart/dam-analyzer/releases):

* **macOS (Apple Silicon)**: `DAM-Analyzer-<version>-macOS-arm64.dmg` — open it and drag
  *DAM Analyzer* to Applications.
* **Windows (64-bit)**: `DAM-Analyzer-<version>-Windows.zip` — unzip it anywhere and run
  `DAM Analyzer.exe` inside the folder (keep the whole folder together).

The builds are not signed with paid certificates, so the first time you open the app the system warns you:

* **macOS**: the app is blocked the first time. Open *System Settings → Privacy & Security*, scroll to
  the message about *DAM Analyzer* and click **Open Anyway** (on older macOS versions: right-click the
  app → **Open**). This is needed only once.
* **Windows**: SmartScreen shows "Windows protected your PC". Click **More info → Run anyway**.

Intel Macs and Linux: run from source (below).

## Run from source

Requires Python 3.10 or newer. Create the virtual environment **outside** cloud-synced folders
(OneDrive, Dropbox, iCloud), which can break the Qt libraries.

```bash
# macOS / Linux
python3 -m venv ~/dam_env
source ~/dam_env/bin/activate
pip install -e ".[dev]"            # run inside the dam-analyzer folder
dam-analyzer
```

```bat
:: Windows (Command Prompt)
python -m venv %USERPROFILE%\dam_env
%USERPROFILE%\dam_env\Scripts\activate
pip install -e ".[dev]"
dam-analyzer
```

Run the tests with `pytest`. `dam-analyzer --self-test` (also works with the downloaded app) runs a
quick end-to-end check and exits with code 0 if everything works. To also run the test that uses real files, set `DAM_EXAMPLE_DIR` to a
folder containing `Monitor82.txt`.

## Using the app

1. **Monitors**: add up to 8 DAM monitor files; type the experiment name and the age of the animals
   when the recording starts.
2. **Light schedule**: proposed from the light sensor; correct it if needed (any photoperiod).
3. **Analysis window** and, optionally, **blocks** (e.g. one per week).
4. **Groups**: assign channels of each monitor to groups and, optionally, describe each group
   (genotype, sex, diet); save / load everything as JSON.
5. **Deaths and outliers**: review the *Deaths & QC* tab per block and tick animals to exclude.
6. **Analysis**: set the parameters and press *Run analysis*; results in the *Results* tab, export as CSV.
7. **Plots** tab: choose a plot and a block; save figures (PNG / PDF / SVG) and the plotted data (CSV).

## Methods and conventions

* **DAM2 files**: tab-separated, 1-minute bins, 32 channels (columns 10-41), light sensor in
  column 9, monitor status in column 3.
* **Missing data**: rows with status ≠ 1 (e.g. 51 = monitor not responding, 24 = restart) and
  minutes absent from the file are `NaN`, never zero activity. Monitors that stop responding are
  padded with zeros and status 51 by the DAM software; those minutes are not valid data.
* **Animal ids**: `M082C03` = monitor 82, channel 3.
* **Analysis window**: free start and end date-time chosen by the user, half-open `[start, end)`.
* **Light schedule**: clock times of lights-on / lights-off (any photoperiod, e.g. 12:12 or 14:10);
  ZT0 = lights-on. Proposed from the light-sensor column and editable.
* **Groups**: any channel of any monitor can be assigned to one group; unassigned channels are not analysed.
* **Death**: a final run of >= X h of inactivity (valid minutes; missing minutes are neutral) inside the
  window, optionally confirmed with data after the window end. Time of death = last active minute in the
  window (window start if the animal never moved in it). Dead animals are excluded automatically.
  Animals that moved again after >= X h of inactivity are noted for review; final inactivity cut short by
  the end of the data is flagged as "possibly dead". See `qc.py` for the exact rules.
* **Reactivation**: activity after >= X h of inactivity counts as real only with >= N active minutes
  (default 10) in the next 24 h; otherwise it is treated as an artefact (handling) and the death stands.
* **Activity outliers**: per group, on mean counts per valid minute, among animals that are not dead:
  |x - median| > k x 1.4826 x MAD (default k = 3). Flagged only; the user decides whether to exclude.
* **Sleep / activity** (SleepMat definitions): sleep = >= 5 min of zero counts; values per day or per
  light / dark phase are normalised by valid time; bouts are assigned to the phase in which they start.
* **Sleep depth** (bout duration, doi:10.1016/j.cub.2026.01.015): Light < 30 min, Intermediate 30-60 min,
  Deep >= 60 min (editable), per day and per light / dark phase, plus the fraction of sleep that is Deep.
* **Fragmentation**: P(Wake) / P(Doze) (Wiggin et al. 2020) from 1-min counts; brief awakenings
  (1-N min of wake between two sleep bouts, N = 1-5) per day and per hour of sleep.
* **Anticipation index** (SleepMat): activity in the last 3 h / last 6 h before the transition - 0.5,
  on the animal's average day.
* **Anticipation phase** (PHASE): peak of the Savitzky-Golay-smoothed average day (order 3, 241 min)
  closest to lights-on / lights-off; the average day is treated as circular. Peak
  prominence is given in counts/min and normalised by the animal's mean activity (`_norm`). See `analysis.py`.
* **IS, IV, RA** (Rtivity / Witting 1990 / Van Someren 1999): IS and IV on ZT-aligned bins (default 60 min;
  bins with < 80 % valid minutes are missing); RA = (M10 - L5) / (M10 + L5) on the circular 1-min average day,
  with M10 / L5 values and onsets (ZT). See `rhythms.py`.
* **Spectral power** (generalized Lomb-Scargle at fixed periods): fraction of variance explained by
  24 h, 12 h and 24 + 12 h sinusoids, and `LS_fraction_12h` = 12 h / (24 h + 12 h) (bimodality).
* **Autocorrelation** (Levine et al. 2002): `AC_24h` (second correlogram peak, lags 20-28 h), `RI`
  (third peak, lags 44-52 h) and the 95 % limit 2/sqrt(N), on linearly detrended binned data.
* **Blocks** (optional): user-defined periods with their own start / end (or "split window into N
  whole-day blocks"). Each block is analysed independently: deaths, outliers and manual exclusions are
  per block. Results and QC tables have one row per animal and block.
* **Results file**: one row per animal and block, analysed or not. `status` (alive, dead, possibly dead,
  empty = channel without any activity, no data), `alive` (1 / 0, at the end of the block),
  `manually_excluded`, `survival_excluded`. Dead or excluded animals have empty analysis cells (read as
  missing by R and pandas). `age_block_start`, `age_block_end`, `age_at_death` (whole recording, same in
  every block), `days_to_death` = `age_at_death` - `age_block_end` (animals alive at the end of the block),
  `death_observed` (0 = censored, with `age_at_censoring`). `individual_id` = experiment + animal, unique
  across experiments; `genotype`, `sex` and `diet` come from the group description. See `results.py`.
* **Survival** (whole recording, independent of blocks): Kaplan-Meier per group on age
  (age at start + days of recording), empty channels excluded, any animal can be excluded by the user
  ("Exclude animals…" in the Plots tab), animals not dead censored, median
  survival and log-rank tests (overall and pairwise, uncorrected). See `survival.py`.
* **Plots** (Plots tab, `plots.py`): activity and sleep over days and average day (mean ± SEM), average
  double-plotted actograms, spaghetti (each day's profile overlaid, optional average day), boxplots with
  points for any parameter, bout onsets per ZT hour, hypnograms, survival curves. Figures save as
  PNG / PDF / SVG and the plotted data as CSV.
* **Rtivity-compatible IS / IV / RA** (optional): as Rtivity computes them via the ActCR R package:
  1-min data, complete lights-on to lights-on days; IS on the days x 1440 matrix; IV and RA per day,
  then averaged (M10 / L5 do not cross ZT24). Days with <= 10 % missing minutes are filled with the
  animal's average day; days with more are dropped (Rtivity itself requires imputed data).

## Layout

```
src/dam_analyzer/
  dam_io.py       DAM file reader (MonitorData)
  lights.py       LightSchedule, ZT conversion, schedule inference
  groups.py       GroupSet (channel specs, JSON save/load)
  experiment.py   Experiment: monitors + groups + light + window
  overview.py     coarse activity overview
  qc.py           death detection, activity outliers, QC export
  survival.py     Kaplan-Meier, log-rank
  results.py      results table with every animal (status, exclusions, ages)
  plots.py        all figures (matplotlib, no Qt)
  analysis.py     sleep, activity, anticipation index and phase
  rhythms.py      IS, IV, RA, M10, L5, Lomb-Scargle, autocorrelation
  selftest.py     end-to-end check (--self-test)
  gui/            PySide6 interface
tests/            pytest (synthetic DAM files)
```


## Building the installers

The installers are built by GitHub Actions (`.github/workflows/build.yml`) when a release is
published on GitHub, and attached to that release; each build is checked with `--self-test`. Locally: `pip install . pyinstaller` and
`python packaging/build.py`.

## Citing

If you use DAM Analyzer in a publication, please cite it (see `CITATION.cff`, or the
"Cite this repository" button on GitHub) and the original methods it implements:

* Sisobhan S. et al. (2022) SleepMat: a new behavioral analysis software program for sleep and
  circadian rhythms. *Sleep* 45(12): zsac195.
* Silva R.F.O. et al. (2022) Automated analysis of activity, sleep, and rhythmic behaviour in various
  animal species with the Rtivity software. *Sci Rep* 12: 4179.
* Persons J.L. et al. (2022) PHASE: an open-source program for the analysis of *Drosophila* phase,
  activity and sleep under entrainment. *J Biol Rhythms* 37(4): 455-467.
* Witting W. et al. (1990) *Biol Psychiatry* 27: 563-572; Van Someren E.J.W. et al. (1999)
  *Chronobiol Int* 16: 505-518 (IS, IV, RA).
* Levine J.D. et al. (2002) Signal analysis of behavioral and molecular cycles. *BMC Neurosci* 3: 1.
* Wiggin T.D. et al. (2020) Covert sleep-related biological processes are revealed by probabilistic
  analysis in *Drosophila*. *PNAS* 117: 10024-10034.

No code from these programs is included: the methods were implemented from the publications.

## License

MIT (see `LICENSE`). Third-party components and their licenses are listed in `THIRD_PARTY_NOTICES.md`.
