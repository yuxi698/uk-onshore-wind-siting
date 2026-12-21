"""Continuous existing-wind exclusion at turbine centres in British National Grid metres."""

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist

ACTIVE = ("Operational", "Under Construction", "Awaiting Construction")
XY = ["x", "y"]
DENSITY = 5.0
BUFFER_M = 1000.0
ROTOR_M = 70.5
PROXY_MW = 4.2


def wind_circles(register, missing_mw=None, rotor_m=0.0):
    """Defaults reproduce the cell screen. Optional allowances apply at layout stage only."""
    active = register.loc[register.detail.isin(ACTIVE)]
    if missing_mw is not None:
        active = active.fillna({"mw": missing_mw})
    farms = active.dropna(subset=["mw", "easting_m", "northing_m"]).copy()
    farms["radius_m"] = BUFFER_M + rotor_m + 1000 * np.sqrt(farms.mw / (DENSITY * np.pi))
    return farms.reset_index(drop=True)


def clearance(points, farms):
    """Signed minimum gap to a circle edge. The nearest centre need not control."""
    centres = farms[["easting_m", "northing_m"]].to_numpy()
    radii = farms.radius_m.to_numpy()
    if not len(farms):
        raise ValueError("No wind projects with known locations and capacity")
    xy = points[XY].to_numpy()
    gap = np.empty(len(points))
    index = np.empty(len(points), dtype=int)
    for start in range(0, len(points), 1024):
        chunk = slice(start, start + 1024)
        distance = cdist(xy[chunk], centres) - radii
        index[chunk] = distance.argmin(axis=1)
        gap[chunk] = distance.min(axis=1)
    return gap, index


def relocate(layout, candidates, farms):
    """Keep every valid centre. Move flagged points in site/x/y order without using yield."""
    gap, nearest = clearance(layout, farms)
    flagged = layout.loc[gap < 0].copy()
    flagged["gap_m"] = gap[gap < 0]
    flagged["ref_id"] = farms.ref_id.to_numpy()[nearest[gap < 0]]
    flagged = flagged.sort_values(["site", "x", "y"])
    kept = layout.loc[gap >= 0]
    pitch = pdist(layout[XY]).min()
    result = layout.copy()
    available = candidates.loc[clearance(candidates, farms)[0] >= 0].sort_values(XY)
    used = kept[XY].to_numpy().tolist()
    for i, row in flagged.iterrows():
        options = available.loc[available.site == row.site]
        xy = options[XY].to_numpy()
        spacing = cKDTree(used).query(xy)[0]
        valid = spacing >= pitch - 1e-7
        if not valid.any():
            raise ValueError(f"No eligible replacement at {row.site}, {row.x}, {row.y}")
        travel = np.hypot(xy[:, 0] - row.x, xy[:, 1] - row.y)
        j = np.argmin(np.where(valid, travel, np.inf))
        result.loc[i] = options.iloc[j]
        used.append(xy[j])
    flagged[["new_x", "new_y"]] = result.loc[flagged.index, XY].to_numpy()
    flagged["move_m"] = np.hypot(flagged.x - flagged.new_x, flagged.y - flagged.new_y)
    assert pdist(result[XY]).min() >= pitch - 1e-7
    assert clearance(result, farms)[0].min() >= 0
    return result, flagged, available
