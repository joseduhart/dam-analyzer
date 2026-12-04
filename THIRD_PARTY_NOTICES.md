# Third-party software

DAM Analyzer is distributed under the MIT License (see `LICENSE`). The stand-alone builds
bundle the following libraries, each under its own license:

| Component | License | Website |
|---|---|---|
| Qt for Python (PySide6, shiboken6) and the Qt libraries | LGPL-3.0 | https://www.qt.io/qt-for-python |
| NumPy | BSD-3-Clause | https://numpy.org |
| pandas | BSD-3-Clause | https://pandas.pydata.org |
| SciPy | BSD-3-Clause | https://scipy.org |
| Matplotlib | Matplotlib License (PSF-based, BSD-style) | https://matplotlib.org |
| python-dateutil, tzdata, pytz, contourpy, cycler, kiwisolver, pyparsing, pillow, fonttools, packaging | BSD / MIT / Apache-2.0 / HPND (see each project) | https://pypi.org |
| Python | PSF License | https://www.python.org |

**Qt / PySide6 (LGPL-3.0).** The Qt and PySide6 libraries are included unmodified as separate
dynamic libraries inside the application folder (the app is built with PyInstaller in
"one-folder" mode), so they can be replaced by other compatible versions. The source code of
Qt and PySide6 is available from https://download.qt.io and https://code.qt.io/cgit/pyside/pyside-setup.git.
The full text of the LGPL-3.0 is available at https://www.gnu.org/licenses/lgpl-3.0.html.
