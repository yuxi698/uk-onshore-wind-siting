"""Shared site-selection logic (used by 04_select_sites.py and 04b_robustness.py).

A 500 MW farm is not a point: at 5 MW per km2 it needs about 100 km2 of developable land. Every location is
therefore scored by its "site quality": the suitability of the 100th-best developable square kilometre within
10 km. A place only scores well if it can actually hold the whole farm.
"""
import numpy as np
from scipy.signal import fftconvolve

from config import CELL, NX, NY, OUT, TAB, X0, Y1

N_SITES, SITE_MW = 20, 500
DENSITY = 5.0                      # MW per km2 of site area
NEED = int(SITE_MW / DENSITY)      # km2 (= cells) each farm needs
RADIUS = 10                        # km: the farm must fit inside this radius
MIN_SPACING = 2 * RADIUS           # km between site centres, verify shared boundary cells separately
MAX_PER_REGION = 4                 # sites per region (2 GW)
MAX_NI = 1                         # Northern Ireland is a separate, small transmission system
SCOT_SPLIT_Y = 700_000             # northing that roughly separates SSEN Transmission (north) from SP Transmission (south)

L = dict(np.load(OUT / "layers.npz"))  # cache layers once instead of inflating on every access
_names = dict(line.split("=") for line in (TAB / "02_names.txt").read_text(encoding="utf-8").splitlines())
NATIONS, REGIONS = _names["nations"].split("|"), _names["regions"].split("|")
NI_REGION, SCOT_REGION = REGIONS.index("Northern Ireland") + 1, REGIONS.index("Scotland") + 1
ZONE = L["region"].astype("int16")                     # selection zones: ITL1 regions, Scotland split in two
ZONE[(ZONE == SCOT_REGION) & (np.arange(NY)[:, None] < (Y1 - SCOT_SPLIT_Y) // CELL)] = 100
ZONE_NAMES = {i + 1: n for i, n in enumerate(REGIONS)}
ZONE_NAMES[SCOT_REGION], ZONE_NAMES[100] = "Scotland (south)", "Scotland (north)"
SCOTLAND = NATIONS.index("Scotland") + 1

_yy, _xx = np.ogrid[-RADIUS:RADIUS + 1, -RADIUS:RADIUS + 1]
DISK = (_xx ** 2 + _yy ** 2 <= RADIUS ** 2).astype("float32")


def site_quality(s, step=0.02, floor=1.0):
    """Suitability of the NEED-th best developable cell within RADIUS of every cell (NaN where the farm cannot fit).

    Many cells share the same value (it moves in steps), so a small tie-breaker is added: the mean suitability of the
    developable land inside the radius. Among equally good locations the one with more good land around it wins.
    """
    q = np.full(s.shape, np.nan, "float32")
    filled = np.nan_to_num(s, nan=0.0)
    for t in np.arange(5.0, floor - 1e-9, -step):
        count = fftconvolve((filled >= t).astype("float32"), DISK, mode="same")
        q[np.isnan(q) & (count >= NEED - 0.5)] = t
    q += 1e-3 * fftconvolve(filled, DISK, mode="same") / DISK.sum()
    q[~L["land"]] = np.nan                                 # a site centre must be on land
    return q


def pick(q, cap_regions=True, scot_max=None, skip_nations=(), n=N_SITES):
    """Greedy selection from the best site quality downwards. Returns [(row, col, quality), ...].

    Each round takes the best remaining cell, then removes everything within MIN_SPACING of it; a zone (or Scotland)
    that has reached its cap is removed as a whole.
    """
    q = np.nan_to_num(q, nan=-1.0).copy()
    for nat in skip_nations:
        q[L["nation"] == NATIONS.index(nat) + 1] = -1
    if scot_max == 0:
        q[L["nation"] == SCOTLAND] = -1
    rows, cols = np.ogrid[:NY, :NX]
    chosen, per_zone, n_scot = [], {}, 0
    while len(chosen) < n:
        r, c = divmod(int(q.argmax()), NX)
        if q[r, c] <= 0:
            break
        zone, nat = int(ZONE[r, c]), int(L["nation"][r, c])
        chosen.append((r, c, round(float(q[r, c]), 2)))
        q[(rows - r) ** 2 + (cols - c) ** 2 < MIN_SPACING ** 2] = -1
        per_zone[zone] = per_zone.get(zone, 0) + 1
        n_scot += nat == SCOTLAND
        if cap_regions and per_zone[zone] >= (MAX_NI if zone == NI_REGION else MAX_PER_REGION):
            q[ZONE == zone] = -1
        if scot_max is not None and n_scot >= scot_max:
            q[L["nation"] == SCOTLAND] = -1
    return chosen


def footprint(s, r, c):
    """The NEED best developable cells within RADIUS of (r, c): boolean mask on the full grid."""
    r0, r1, c0, c1 = max(r - RADIUS, 0), min(r + RADIUS + 1, NY), max(c - RADIUS, 0), min(c + RADIUS + 1, NX)
    win = np.where(DISK[r0 - r + RADIUS:r1 - r + RADIUS, c0 - c + RADIUS:c1 - c + RADIUS] > 0, np.nan_to_num(s[r0:r1, c0:c1], nan=-1), -1)
    idx = np.argsort(win.ravel())[::-1][:NEED]
    m = np.zeros(s.shape, bool)
    rr, cc = np.unravel_index(idx, win.shape)
    ok = win[rr, cc] > 0
    m[rr[ok] + r0, cc[ok] + c0] = True
    return m


def cell_xy(r, c):
    return X0 + (c + 0.5) * CELL, Y1 - (r + 0.5) * CELL


def same_site(r, c, chosen):
    """True if (r, c) lies within MIN_SPACING of any site in `chosen`."""
    return any((r - a) ** 2 + (c - b) ** 2 <= MIN_SPACING ** 2 for a, b, *_ in chosen)
