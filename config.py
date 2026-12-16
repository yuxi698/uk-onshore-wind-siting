"""Shared paths and settings for the UK onshore wind siting pipeline.

Run the scripts from the repository root, in numerical order:
    00_download_data.py -> 01_explore_existing.py -> 02_build_criteria.py -> ...
All paths are relative to this file, so the folder can be moved or unzipped anywhere.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROVIDED = ROOT / "datasets"                 # files supplied with the coursework brief
DL = ROOT / "datasets" / "downloaded"        # open data fetched by 00_download_data.py
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for _p in (DL, FIG, TAB):
    _p.mkdir(parents=True, exist_ok=True)

BNG = "EPSG:27700"                           # British National Grid, metres
# Analysis grid: 1 km cells covering the extent of the supplied terrain raster.
X0, Y0, X1, Y1 = 0, 0, 660_000, 1_230_000    # west, south, east, north (m)
CELL = 1_000
NX, NY = (X1 - X0) // CELL, (Y1 - Y0) // CELL

# A 500 MW farm needs the high-capacity backbone: only lines of 275 kV and above count as "the grid".
GRID_MIN_KV = 275
