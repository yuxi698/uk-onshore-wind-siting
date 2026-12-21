"""Hourly resource and array tests. The power curve is fixed, wind and wake losses are scenarios."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from pyproj import Proj
from config import ROOT, OUT
from wind_model import CURVES, NEW_TURBINE, FLEET_CLASSES, fleet_class, to_height
from scipy.optimize import brentq

q = OUT / "evidence"
weather = np.load(ROOT / "hourly.npz")
p = pd.read_csv(OUT / "recommended/portfolio.csv")
positions = pd.read_csv(q / "layout.csv")
assert np.array_equal(weather["site"], p.site)


def power(v, model=NEW_TURBINE):
    a, b = CURVES[model]
    return np.interp(v, a, b, left=0, right=0) / b.max()


# Match complete April–March years at historical farms. All hours are UTC.
eng = pd.read_csv(ROOT / "english_sample.csv")
assert np.array_equal(weather["ref"], eng.ref)
u = pd.DatetimeIndex(weather["validation_utc"])
v = weather["validation_ws"]
obs = pd.read_csv(ROOT / "farm_years.csv")
rows = []
for i, r in enumerate(eng.itertuples()):
    _, model, hub = FLEET_CLASSES[fleet_class(np.array([r.turbine]))[0]]
    z = power(to_height(v[:, i], 100, hub), model)
    for year in range(2022, 2026):
        ix = (u >= f"{year}-04-01") & (u < f"{year + 1}-04-01")
        rows.append(
            dict(
                ref=r.ref,
                year=year,
                hrs=ix.sum(),
                gross=100 * z[ix].mean(),
                block=int(r.east // 100000) * 100 + int(r.north // 100000),
                east=r.east,
                north=r.north,
            )
        )
t = pd.DataFrame(rows).merge(
    obs, left_on=["ref", "year"], right_on=["ref", "start_year"], validate="one_to_one"
)
t["observed"] = t.mwh * 100 / t.hrs / t.mw
assert abs(t.observed - t.lf_reported).max() < 0.11
t["physical"] = 0.85 * t.gross
# Time-forward cross validation. For each held-out farm drop earlier observations
# from the same block or within 50 km, keeping the test year out in its entirety.
pred = []
for r in t.itertuples():
    d = np.hypot(t.east - r.east, t.north - r.north)
    a = t[(t.year < r.year) & (t.block != r.block) & (d > 50000)]
    if a.empty:
        pred.append([0, 0, np.nan, np.nan, np.nan])
        continue
    pred.append(
        [
            len(a),
            a.ref.nunique(),
            a.observed.mean(),
            r.physical + (a.observed - a.physical).mean(),
            d[a.index].min() / 1000,
        ]
    )
t[["training", "farms", "training_mean", "adjusted", "min_sep"]] = pred
# For sites where local operating history exists, use only preceding complete years.
for i, r in t.iterrows():
    prev = t[(t.ref == r.ref) & (t.year < r.year)]
    t.loc[i, "past_mean"] = prev.observed.mean()
    t.loc[i, "local"] = r.physical + (prev.observed - prev.physical).mean()
t.to_csv(q / "validation_panel.csv", index=False)
records = []
for year, df in [("full", t), ("forward", t[t.year > 2022])] + list(t.groupby("year")):
    for k in ["physical", "adjusted", "training_mean", "fixed", "past_mean", "local"]:
        y = df[k] if k != "fixed" else pd.Series(25.0, index=df.index)
        err = y - df.observed
        if err.isna().any():
            continue
        records.append(
            dict(
                year=year,
                method=k,
                n=len(df),
                farms=df.ref.nunique(),
                observed=df.observed.mean(),
                prediction=y.mean(),
                mae=err.abs().mean(),
                rmse=np.sqrt((err**2).mean()),
                bias=err.mean(),
                r=df.observed.corr(y) if y.std() > 0 else np.nan,
            )
        )
res = pd.DataFrame(records)
print(res.round(3).to_string(index=False), flush=True)
res.to_csv(q / "errors.csv", index=False)
# Cross-project wakes are included where aligned, up to 20 rotor diameters.
# At each receiving project use that project's ERA5 cell for the uniform inflow.
D = 141.0
R = D / 2
z = to_height(weather["ws"].astype(float), 100, 129)
wd = weather["direction"]
grid = Proj("EPSG:27700")
xy = positions[["x", "y"]].to_numpy()
sector = np.zeros(wd.shape, dtype=int)


def overlap(r, b):
    # Share of rotor area within a circular wake.
    v = np.zeros_like(b)
    v[b <= r - R] = 1
    use = (b > r - R) & (b < r + R)
    d = b[use]
    a = r[use]
    phi = np.arccos(np.clip((d * d + R * R - a * a) / (2 * d * R), -1, 1))
    theta = np.arccos(np.clip((d * d + a * a - R * R) / (2 * d * a), -1, 1))
    v[use] = (R * R * phi + a * a * theta - d * R * np.sin(phi)) / (np.pi * R * R)
    return v


def directional_loss(row, i):
    receivers = xy[positions.site == row.site]
    sources = xy[cdist(xy, receivers).min(axis=1) < 21 * D]
    delta = receivers[:, None, :] - sources[None, :, :]
    out = []
    for j in range(36):
        direction = np.deg2rad(j * 10)
        along = -np.sin(direction) * delta[:, :, 0] - np.cos(direction) * delta[:, :, 1]
        side = np.abs(np.cos(direction) * delta[:, :, 0] - np.sin(direction) * delta[:, :, 1])
        j0, k0 = np.where((along > 0) & (along <= 20 * D) & (side < D + 0.1 * along))
        x = along[j0, k0]
        h = side[j0, k0]
        deficits = []
        for kw, ct in [(0.075, 0.8), (0.05, 0.8), (0.10, 0.8), (0.075, 0.6)]:
            radius = R + kw * x
            loss = (1 - np.sqrt(1 - ct)) * (R / radius) ** 2 * overlap(radius, h)
            deficits.append(np.sqrt(np.bincount(j0, loss**2, minlength=119)))
        out.append(deficits)
    return np.asarray(out)


vals = []
actual = np.zeros_like(z)
for i, r in enumerate(p.itertuples()):
    conv = grid.get_factors(r.lon, r.lat).meridian_convergence
    sector[:, i] = np.floor(((wd[:, i] - conv) % 360 + 5) / 10).astype(int) % 36
    di = directional_loss(r, i)
    gross = power(z[:, i])
    row = dict(
        site=r.site,
        ws129=z[:, i].mean(),
        mode=int(np.argmax(np.bincount(sector[:, i])) * 10),
        free=gross.mean(),
    )
    for m, name in enumerate(["base", "slow", "fast", "low_ct"]):
        speed = z[:, i, None] * np.maximum(0, 1 - di[sector[:, i], m])
        gen = power(speed).mean(axis=1)
        row["wake_" + name] = 1 - gen.sum() / gross.sum()
        if m == 0:
            actual[:, i] = gen
    vals.append(row)
a = pd.DataFrame(vals)
a["era_net"] = actual.mean(axis=0) * 0.94
a["density_cf"] = p.cf
L = np.load(OUT / "layers.npz")["cf_B"]
indices = (1229 - positions.y // 1000).astype(int), (positions.x // 1000).astype(int)
a["point_cf"] = pd.Series(L[indices]).groupby(positions.site).mean().to_numpy()
A = (1 - 1.076**-25) / 0.076
for k in ["base", "slow", "fast", "low_ct"]:
    a[k + "_cf"] = p.cf * (1 - a["wake_" + k]) * 0.94 / 0.85
for k in ["base_cf", "slow_cf", "fast_cf", "low_ct_cf", "point_cf", "era_net"]:
    a["npv_" + k] = p.node_npv + (a[k] - p.cf) * 4380 * 0.07224 * A
    print(k, round(a["npv_" + k].sum(), 3), (a["npv_" + k] > 0).sum(), round(a[k].sum() * 4.38, 4))
print(
    a[["site", "mode", "base_cf", "point_cf", "wake_base", "npv_base_cf"]]
    .round(4)
    .to_string(index=False)
)
a.to_csv(q / "wake.csv", index=False)
# Hold annual resource constant for timing tests. Cap instantaneous exports at 500 MW.

h = np.zeros_like(z)
for i in range(20):
    scale = brentq(lambda s: np.minimum(1, actual[:, i] * s).mean() - p.cf[i], 0, 10)
    h[:, i] = 500 * np.minimum(1, actual[:, i] * scale)
np.savez_compressed(q / "profiles.npz", net=h, raw=actual, sector=sector, utc=weather["utc"])
assert np.allclose(h.sum(axis=0) / 1000, p.gen_gwh, atol=1e-4)
