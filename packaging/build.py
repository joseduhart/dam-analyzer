"""Build the stand-alone app with PyInstaller and package it for the current system.

    pip install . pyinstaller
    python packaging/build.py

Output in ``dist/``: a .dmg on macOS, a .zip on Windows, a .tar.gz on Linux. The app is
built as a folder (``--onedir``), not a single file, so that the Qt / PySide6 libraries
(LGPL-3.0) stay as separate, replaceable files.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import PyInstaller.__main__

from dam_analyzer import __version__

ROOT = Path(__file__).resolve().parents[1]
DIST, BUILD = ROOT / "dist", ROOT / "build"
NAME = "DAM Analyzer"
SLUG = f"DAM-Analyzer-{__version__}"


def run_pyinstaller() -> None:
    sep = os.pathsep
    PyInstaller.__main__.run([
        str(ROOT / "packaging" / "launch.py"),
        "--name", NAME,
        "--windowed",
        "--onedir",
        "--noconfirm",
        "--clean",
        "--distpath", str(DIST),
        "--workpath", str(BUILD),
        "--specpath", str(BUILD),
        "--collect-submodules", "dam_analyzer",
        "--add-data", f"{ROOT / 'LICENSE'}{sep}.",
        "--add-data", f"{ROOT / 'THIRD_PARTY_NOTICES.md'}{sep}.",
        "--exclude-module", "tkinter",
        "--exclude-module", "pytest",
        "--osx-bundle-identifier", "io.github.joseduhart.damanalyzer",
    ])


def package() -> Path:
    system = platform.system()
    if system == "Darwin":
        app = DIST / f"{NAME}.app"
        stage = BUILD / "dmg"
        shutil.rmtree(stage, ignore_errors=True)
        stage.mkdir(parents=True)
        shutil.copytree(app, stage / app.name, symlinks=True)
        os.symlink("/Applications", stage / "Applications")
        out = DIST / f"{SLUG}-macOS-{platform.machine()}.dmg"
        out.unlink(missing_ok=True)
        subprocess.run(["hdiutil", "create", "-volname", NAME, "-srcfolder", str(stage),
                        "-ov", "-format", "UDZO", str(out)], check=True)
        return out
    folder = DIST / NAME
    if system == "Windows":
        out = DIST / f"{SLUG}-Windows.zip"
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in folder.rglob("*"):
                z.write(f, Path(NAME) / f.relative_to(folder))
        return out
    out = DIST / f"{SLUG}-Linux-{platform.machine()}.tar.gz"
    with tarfile.open(out, "w:gz") as t:
        t.add(folder, arcname=NAME)
    return out


if __name__ == "__main__":
    run_pyinstaller()
    print("Packaged:", package())
