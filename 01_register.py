"""Clean the REPD Q3 2026 extract for the wind calibration and the register audit.

Stage 02 reads the result to calibrate the wind model. Stage 22 builds Figures 1 and 2 from it.
Input : datasets/downloaded/repd_q3_2026.csv, extracted from inputs.zip.
Output: outputs/tables/repd_clean.pkl, one row per source row with numeric MW and coordinates.
"""

import pandas as pd

from config import DL, TAB

STATUS = {
    "Operational": "Operational",
    "Under Construction": "Under construction",
    "Awaiting Construction": "Planned",
    "Application Submitted": "Planned",
    "Appeal Lodged": "Planned",
}


def number(column):
    """Read figures written with thousands separators. Leave blanks and text as missing."""
    return pd.to_numeric(column.astype(str).str.replace(",", ""), errors="coerce")


d = pd.read_csv(DL / "repd_q3_2026.csv", encoding="cp1252", low_memory=False)
d.columns = [c.strip() for c in d.columns]
d["mw"] = number(d["Installed Capacity (MWelec)"])
d["x"], d["y"] = number(d["X-coordinate"]), number(d["Y-coordinate"])
d["Country"] = d["Country"].str.strip()
d["status"] = d["Development Status (short)"].map(STATUS)
d["year"] = pd.to_datetime(d["Operational"], dayfirst=True, errors="coerce").dt.year
d.to_pickle(TAB / "repd_clean.pkl")
print(f"{len(d)} planning records cleaned, {d.status.notna().sum()} operating or in development.")
