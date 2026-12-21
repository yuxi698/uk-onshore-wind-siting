"""Wind speed -> capacity factor.

Three ideas, all explained in the report (section 3.2):

1. Height. Speeds are moved to hub height with the power law from the coursework helper (exponent 1/7).
2. Distribution. The data are MEAN speeds and a power curve is strongly non-linear, so a Rayleigh distribution is
   assumed around each mean and the power curve is integrated over it.
3. Technology. The existing fleet is modelled with turbines typical of its age (four size classes read from REPD),
   new sites with one modern low-wind turbine. Power curves come from the Open Energy Platform turbine library
   (saved by 00_download_data.py); the 2.5 MW curve from the coursework helper is kept for comparison.

The existing fleet is then used to CALIBRATE the wind speeds: one multiplier per wind dataset is chosen so that the
modelled fleet reproduces the load factor actually measured by DESNZ.
"""

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from config import DL

HELLMAN = 1 / 7  # power-law exponent (coursework helper; Peterson and Hennessey, 1978)
LOSSES = 0.15  # wake + availability + electrical losses, share of gross output
OBSERVED_FLEET_CF = 0.250  # DUKES 2026 Table 6.3: UK onshore wind load factor, mean of 2021-2025

# representative turbine and hub height for each size class of the existing fleet (class limits in MW per turbine)
FLEET_CLASSES = [  # (upper limit MW, turbine in the library, hub height m)
    (1.5, "E48/800", 55),
    (2.6, "V80/2000", 75),
    (3.7, "V112/3300", 80),
    (99.0, "V117/3600", 90),
]
NEW_TURBINE, NEW_HUB = (
    "E-141/4200",
    129,
)  # modern low-wind turbine; hub 129 m + 70.5 m blade = 199.5 m tip height

# power curve from the coursework helper: output (kW) of a 2.5 MW turbine at 0, 1, ..., 24 m/s
HELPER_CURVE = np.array(
    [
        0,
        0,
        0,
        102,
        257,
        471,
        750,
        1194,
        1713,
        2227,
        2465,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2500,
        2400,
        2250,
    ],
    dtype=float,
)

_V = np.linspace(0, 35, 701)  # integration grid for wind speed, m/s
_MEANS = np.linspace(0, 20, 401)  # mean speeds for which a capacity factor is tabulated


def _library():
    lib = {"helper 2.5 MW": (np.arange(25.0), HELPER_CURVE)}
    f = DL / "turbine_power_curves.csv"
    if f.exists():
        for name, g in pd.read_csv(f).groupby("turbine"):
            lib[name] = (g.wind_speed.to_numpy(), g.power_kw.to_numpy())
    return lib


CURVES = _library()


def _table(turbine):
    """Gross capacity factor of one turbine for every mean speed in _MEANS (Rayleigh-distributed wind)."""
    ws, kw = CURVES[turbine]
    p = np.interp(_V, ws, kw, left=0.0, right=0.0) / kw.max()
    out = np.zeros_like(_MEANS)
    for i, m in enumerate(_MEANS[1:], start=1):
        sigma = m * np.sqrt(2 / np.pi)
        pdf = _V / sigma**2 * np.exp(-(_V**2) / (2 * sigma**2))
        out[i] = np.trapezoid(p * pdf, _V)
    return out


_TABLES = {t: _table(t) for t in CURVES}


def to_height(speed, from_m, to_m):
    """Power-law extrapolation of wind speed between two heights."""
    return speed * (to_m / from_m) ** HELLMAN


def capacity_factor(mean_speed_at_hub, turbine=NEW_TURBINE, losses=LOSSES):
    """Net capacity factor for an array of mean hub-height wind speeds."""
    return np.interp(mean_speed_at_hub, _MEANS, _TABLES[turbine]) * (1 - losses)


def fleet_class(turbine_mw):
    """Index of the fleet size class for each turbine rating (unknown ratings go to the commonest class, 1.5-2.6 MW)."""
    mw = np.where(np.isnan(turbine_mw), 2.0, turbine_mw)
    return np.searchsorted([c[0] for c in FLEET_CLASSES], mw, side="right").clip(
        0, len(FLEET_CLASSES) - 1
    )


def fleet_cf(speed_at_ref, ref_height, cls, scale=1.0):
    """Net capacity factor of each existing farm: its class turbine at its class hub height, wind speeds times `scale`."""
    out = np.zeros(len(cls))
    for i, (_, turbine, hub) in enumerate(FLEET_CLASSES):
        m = cls == i
        out[m] = capacity_factor(to_height(speed_at_ref[m], ref_height, hub) * scale, turbine)
    return out


def calibrate(speed_at_ref, ref_height, cls, mw):
    """Wind-speed multiplier that makes the capacity-weighted fleet capacity factor equal the measured one."""

    def gap(scale):
        return (
            np.average(fleet_cf(speed_at_ref, ref_height, cls, scale), weights=mw)
            - OBSERVED_FLEET_CF
        )

    return brentq(gap, 0.3, 3.0)


if __name__ == "__main__":
    print("net capacity factor by mean hub-height wind speed")
    print("m/s   " + "  ".join(f"{t:>13s}" for t in CURVES))
    for v in (5, 6, 7, 8, 9, 10):
        print(f"{v:3d}   " + "  ".join(f"{capacity_factor(v, t):13.3f}" for t in CURVES))
