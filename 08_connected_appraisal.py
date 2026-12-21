"""Re-evaluate the connected shortlist and its robustness. Reference step before the exchange.
Works with the released compact inputs. Stores supporting tables under outputs/baseline.
The 07 centre score is preserved: the 100th eligible score is an upper bound
on the worst score of an actual connected footprint. Cells must share edges.
"""

import heapq
import json
import numpy as np
import pandas as pd
import pyogrio
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist
from shapely.geometry import Point
from config import OUT, TAB, PROVIDED, BNG
from siting import L, DISK, NEED, RADIUS, NATIONS, pick, cell_xy

out = OUT / "baseline"
out.mkdir(exist_ok=True)
suit = np.load(OUT / "suitability.npz")
s0 = suit["s0"]
base = pd.read_csv(TAB / "07_connected.csv")
ref = base[["row", "col"]].to_numpy()
masks = np.load(OUT / "connected_footprints.npz")["masks"]
assert len(base) == 20 and masks.sum() == 2000 and (masks.sum(0) <= 1).all()
assert pdist(ref).min() >= 20 and all(
    ndi.label(m)[1] == 1 and m.sum() == 100 and L["avail"][m].all() for m in masks
)
line = pyogrio.read_dataframe(
    PROVIDED / "uk_transmission_lines.geojson", columns=["voltage"]
).to_crs(BNG)
kv = (
    line.voltage.fillna("0")
    .str.split(";")
    .apply(lambda v: max([float(i) for i in v if i.replace(".", "").isdigit()] or [0]))
    / 1000
)
hv = line[kv >= 275]


def line_km(p):
    i = hv.sindex.nearest(p)[1][0]
    return round(float(hv.geometry.iloc[i].distance(p)) / 1000, 1)


def component(a):
    lab, n = ndi.label(a)
    sizes = np.bincount(lab.ravel(), minlength=n + 1)
    sizes[0] = 0
    return int(sizes.max()), (sizes >= NEED)[lab]


def window(a, y, x):
    return a[y : y + 2 * RADIUS + 1, x : x + 2 * RADIUS + 1]


class Grid:
    def __init__(self, valid):
        self.valid = valid
        self.pad = np.pad(valid, RADIUS)
        self.candidates = (fftconvolve(valid.astype("f"), DISK, mode="same") >= NEED - 0.5) & L[
            "land"
        ]
        self.connected = np.zeros_like(valid)
        for y, x in zip(*np.where(self.candidates)):
            self.connected[y, x] = component(window(self.pad, y, x) & (DISK > 0))[0] >= NEED
        self.y, self.x = np.where(self.connected)
        dr, dc = np.where(DISK)
        loc = np.pad(
            np.where(valid, np.arange(valid.size, dtype="int32").reshape(valid.shape), -1),
            RADIUS,
            constant_values=-1,
        )
        ij = loc[self.y[:, None] + dr, self.x[:, None] + dc]
        ij.sort(axis=1)
        self.ij = ij[:, -int(np.max((ij >= 0).sum(1))) :].copy()
        print(
            "eligible cells, candidate centres, viable centres",
            valid.sum(),
            self.candidates.sum(),
            self.connected.sum(),
            flush=True,
        )

    def quality(self, s):
        field = np.where(self.valid, s, 0.0)
        windows = np.append(field.ravel(), 0.0)[self.ij]
        windows.partition(-NEED, axis=1)
        levels = np.arange(5.0, 1.0 - 1e-9, -0.02)[::-1].copy()
        if field.dtype == np.float32:
            levels = levels.astype("f")
        j = np.searchsorted(levels, windows[:, -NEED], side="right") - 1
        q = np.full(s.shape, np.nan, "f")
        q[self.y, self.x] = levels[j]
        q += 1e-3 * fftconvolve(field, DISK, mode="same") / DISK.sum()
        return q

    def grow(self, s, y, x):
        allowed = component(window(self.pad, y, x) & (DISK > 0))[1]
        sub = window(s, y, x)
        i, j = np.unravel_index(np.where(allowed, sub, -np.inf).argmax(), sub.shape)
        heap = [(-sub[i, j], i, j)]
        used = np.zeros_like(allowed)
        n = 0
        while n < NEED:
            _, i, j = heapq.heappop(heap)
            if used[i, j]:
                continue
            used[i, j] = True
            n += 1
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= u < len(used) and 0 <= v < len(used) and allowed[u, v] and not used[u, v]:
                    heapq.heappush(heap, (-sub[u, v], u, v))
        assert ndi.label(used)[1] == 1
        a, b = np.where(used)
        return a + y - RADIUS, b + x - RADIUS


def hits(ch, r):
    dist = cdist(ref, np.asarray(ch)[:, :2])
    i, j = linear_sum_assignment(np.where(dist <= r, dist, 1e5))
    matched = np.zeros(len(ref), dtype=bool)
    matched[i] = dist[i, j] <= r
    return matched


def ann(r, n=25):
    return (1 - (1 + r) ** (-n)) / r


A = ann(0.076)


def price_table(
    cf,
    grid,
    nations,
    price=72.24,
    r=0.076,
    yield_scale=1,
    build=1300,
    benefit=0,
    stress=False,
    tail=False,
    omit_line=False,
    brief=False,
):
    e = cf * 4380 * yield_scale
    if stress:
        e = e * np.where(nations == "Scotland", 0.72, 0.995)
    k = (80 + build + 316) * 0.5 + grid * (0 if omit_line else 2.08)
    op = 19.95 + benefit * 0.0005
    end = 15.95
    if brief:
        r = 0.05
        price = 103 / 1.30
        k = (1000 + grid * 0.295) / 1.30
        op = end = 0
    a = ann(r)
    pvc = k + op * a + end / (1 + r) ** 25
    rev = e * price / 1000
    tailpv = (e * (67.60 - price) / 1000) * (a - ann(r, 20)) if tail else 0.0
    n = rev * a + tailpv - pvc
    lc = pvc * 1000 / (e * a)
    return (
        dict(
            capex_bn=k.sum() / 1000,
            energy_twh=e.sum() / 1000,
            revenue_bn=rev.sum() / 1000,
            npv_bn=n.sum() / 1000,
            lcoe=np.average(lc, weights=e),
            positive=int((n > 0).sum()),
            annual_gap_m=np.maximum(-n / a, 0).sum(),
        ),
        n,
        lc,
    )


def cases(t):
    args = (t.cf.to_numpy(), t.grid_km.to_numpy(), t.nation.to_numpy())
    rows = []
    for label, kw in [
        ("Flat price", {}),
        ("20 + 5", dict(tail=True)),
        ("Low price", dict(price=67.60)),
        ("Brief price", dict(price=103 / 1.30)),
        ("All brief", dict(brief=True)),
        ("Low discount", dict(r=0.05)),
        ("High discount", dict(r=0.089)),
        ("High construction", dict(build=1700)),
        ("Yield -10%", dict(yield_scale=0.90)),
        ("Community", dict(benefit=5000)),
        ("No line", dict(omit_line=True)),
        ("Delivered", dict(stress=True)),
        ("20 + 5 delivered", dict(stress=True, tail=True)),
    ]:
        summary, npv, lcoe = price_table(*args, **kw)
        rows.append(dict(case=label, **summary))
        if not kw:
            np.testing.assert_allclose(npv, t.npv_m, atol=0.00001)
            np.testing.assert_allclose(lcoe, t.lcoe, atol=0.00001)
    return pd.DataFrame(rows)


case = cases(base)
print(case.round(4).to_string(index=False))
case.to_csv(out / "finance.csv", index=False)


def evaluate_selection(name, grid, s, variant="B", **kw):
    q = grid.quality(s)
    chosen = pick(q, **kw)
    if len(chosen) < 20:
        print(name, "shortlist underfilled", len(chosen))
    co = np.array(chosen)[:, :2].astype(int)
    if name == "C":
        np.testing.assert_array_equal(ref, co)
    rows = []
    pad = np.pad(s, RADIUS, constant_values=np.nan)
    footprint = np.zeros_like(L["land"])
    for k, (y, x) in enumerate(co):
        a, b = grid.grow(pad, y, x)
        assert not footprint[a, b].any()
        footprint[a, b] = True
        if name == "C":
            assert masks[k, a, b].all()
        km = line_km(Point(*cell_xy(a.mean(), b.mean())))
        cf = round(float(L["cf_" + variant][a, b].mean()), 4)
        rows.append(
            dict(
                rank=k + 1,
                row=y,
                col=x,
                nation=NATIONS[int(L["nation"][y, x]) - 1],
                grid_km=km,
                cf=cf,
                mean_index=s[a, b].mean(),
                min_index=s[a, b].min(),
                high=int((s[a, b] >= 3.5).sum()),
                peat=100 * L["peat_share"][a, b].mean(),
                slope=L["slope"][a, b].mean(),
                people5=L["pop5"][a, b].mean(),
                landscape_km=L["d_scenic"][a, b].mean(),
                wind_score=L["s_wind_" + variant][a, b].mean()
                if variant != "B"
                else L["s_wind"][a, b].mean(),
                grid_score=L["s_grid"][a, b].mean(),
                population_score=L["s_people"][a, b].mean(),
            )
        )
    t = pd.DataFrame(rows)
    t.to_csv(out / ("selection_" + name + ".csv"), index=False)
    if name == "C":
        np.testing.assert_allclose(t.grid_km, base.grid_km)
        np.testing.assert_allclose(t.cf, base.cf)
    args = t.cf.to_numpy(), t.grid_km.to_numpy(), t.nation.to_numpy()
    c, _, _ = price_table(*args)
    stress = price_table(*args, stress=True)[0]
    twh = 4.38 * t.cf
    return dict(
        case=name,
        sites=len(chosen),
        eligible=grid.valid.sum(),
        viable=grid.connected.sum(),
        kept_exact=hits(chosen, 0).sum(),
        kept_5=hits(chosen, 5).sum(),
        kept_20=hits(chosen, 20).sum(),
        **{n: int((t.nation == n).sum()) for n in NATIONS},
        cf=t.cf.mean(),
        km=t.grid_km.mean(),
        **c,
        output_scot=twh[t.nation == "Scotland"].sum(),
        delivered_twh=stress["energy_twh"],
        stress_npv=stress["npv_bn"],
    )


g = Grid(L["avail"])
np.savez_compressed(out / "viability.npz", connected=g.connected, candidates=g.candidates)
land = []
for i, n in enumerate(NATIONS, 1):
    m = L["nation"] == i
    land.append(
        dict(
            nation=n,
            eligible=(m & g.valid).sum(),
            high=(m & (s0 >= 3.5)).sum(),
            candidates=(m & g.candidates).sum(),
            connected=(m & g.connected).sum(),
        )
    )
pd.DataFrame(land).to_csv(out / "scale.csv", index=False)
print(land)
tests = [
    evaluate_selection("C", g, s0),
    evaluate_selection("free", g, s0, cap_regions=False),
    evaluate_selection("EW", g, s0, skip_nations=("Scotland", "Northern Ireland")),
]
for k, label in [(1, "equal"), (2, "technical"), (3, "social"), (4, "wind_A"), (5, "wind_C")]:
    s = suit["s" + str(k)]
    this = g if k <= 3 else Grid(np.isfinite(s))
    tests.append(
        evaluate_selection(label, this, s, variant=("A" if k == 4 else "C" if k == 5 else "B"))
    )
for label, condition in [
    ("residents10", L["pop"] <= 10),
    ("slope10pct", L["slope"] <= np.degrees(np.arctan(0.1))),
    ("peat0", L["peat_share"] == 0),
]:
    valid = g.valid & condition
    tests.append(evaluate_selection(label, Grid(valid), np.where(valid, s0, np.nan)))
t = pd.DataFrame(tests)
t.to_csv(out / "policies.csv", index=False)
print(t.round(3).to_string(index=False))


def parity(a, b):
    # Non-Scottish loss fixed at 0.5%. Equate delivered output of two layouts.
    a, b = t.iloc[a], t.iloc[b]
    return 0.005 + 0.995 * (a.energy_twh - b.energy_twh) / (a.output_scot - b.output_scot)


stats = dict(
    unpaid_loss=1 - case.lcoe[0] / 72.24,
    scot_vs_EW=parity(0, 2),
    scot_vs_free=parity(1, 0),
    scot_unpaid_break_even=0.005
    + (case.energy_twh[0] * (1 - case.lcoe[0] / 72.24 - 0.005)) / t.output_scot[0],
)
# 10,000 draws with common assumptions and independent site-specific CF errors.
rng = np.random.default_rng(7)
N = 10000
build, dev, r, price = [
    rng.triangular(*v, (N, 1))
    for v in [(1000, 1300, 1700), (40, 80, 210), (0.065, 0.076, 0.089), (67.6, 72.24, 92.0)]
]
gen = (
    np.clip(
        base.cf.to_numpy()[None, :] * rng.normal(1, 0.05, (N, 1)) + rng.normal(0, 0.05, (N, 20)),
        0.05,
        0.65,
    )
    * 4380
)
pv = (
    0.5 * (build + dev + 316)
    + 2.08 * base.grid_km.to_numpy()[None, :]
    + 19.95 * ann(r)
    + 15.95 / (1 + r) ** 25
)
npv = gen * price * ann(r) / 1000 - pv
net = npv.sum(axis=1) / 1000
lcoe = pv * 1000 / (gen * ann(r))
mc = base.copy()
mc["Ppositive"] = (npv > 0).mean(0)
mc["L05"], mc["L95"] = np.quantile(lcoe, [0.05, 0.95], axis=0)
mc["gap_m"] = (-mc.npv_m / A).clip(lower=0)
mc["delivered_gwh"] = mc.generation_gwh * np.where(mc.nation == "Scotland", 0.72, 0.995)
mc["grid_capex_m"] = mc.grid_km * 2.08
mc["npv_paid_m"] = mc.npv_m - (mc.generation_gwh - mc.delivered_gwh) * 0.07224 * A
mc["break_cf"] = mc.lcoe * mc.cf / 72.24
stats.update(
    npv_intervals=np.quantile(net, [0.05, 0.5, 0.95]).tolist(),
    joint_positive=(net > 0).mean(),
    fixed_positive=((gen * 72.24 * ann(r) / 1000 - pv).sum(1) > 0).mean(),
    low_positive=((gen * 67.60 * ann(r) / 1000 - pv).sum(1) > 0).mean(),
)
np.save(out / "npv_draws.npy", net)
mc.to_csv(out / "projects.csv", index=False)
print("Before weight test", stats, flush=True)
# Test the connected rule itself. The 0.02 resolution stays fixed.
# Eligibility does not depend on weights. One-to-one matching maximises the number within each radius.
rng = np.random.default_rng(42)
keys = pd.read_csv(TAB / "03_ahp_weights.csv").key
stack = np.stack([L["s_" + k] for k in keys])
a0 = pd.read_csv(TAB / "03_ahp_matrix.csv", index_col=0).to_numpy()
iu = np.triu_indices(7, 1)
kept = []
draws = []
for i in range(300):
    a = np.ones((7, 7))
    a[iu] = np.clip(a0[iu] * np.exp(rng.normal(0, 0.30, 21)), 1 / 9, 9)
    a.T[iu] = 1 / a[iu]
    w = (a / a.sum(0)).mean(1)
    scores = np.tensordot(w, stack, axes=1)
    ch = pick(g.quality(scores))
    assert len(ch) == 20
    kept.append([hits(ch, k) for k in (0, 5, 20)])
    draws.extend([(i + 1, int(y), int(x)) for y, x, _ in ch])
    if i % 75 == 74:
        print("Connected draws", i + 1, flush=True)
h = np.array(kept)
freq = pd.DataFrame(h.mean(0).T, columns=["exact", "within5", "within20"])
freq.insert(0, "site", base.site)
freq.to_csv(out / "matches.csv", index=False)
pd.DataFrame(draws, columns=["draw", "row", "col"]).to_csv(out / "centres.csv", index=False)
stats.update(
    kept=h.sum(2).mean(0).tolist(),
    stable5=int((freq.within5 >= 0.90).sum()),
    stable20=int((freq.within20 >= 0.90).sum()),
)
(out / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf8")
print(stats)


KEYS = list(keys)
w0 = pd.read_csv(TAB / "03_ahp_weights.csv").weight.to_numpy()
pool = pd.read_csv(TAB / "04_candidate_pool.csv")
X = pool[
    [f"score_{k}" for k in KEYS]
].to_numpy()  # all criteria are "larger is better" scores (1-5)
V = X / np.sqrt((X**2).sum(axis=0)) * w0  # vector-normalised, weighted decision matrix
d_best, d_worst = np.sqrt(((V - V.max(0)) ** 2).sum(1)), np.sqrt(((V - V.min(0)) ** 2).sum(1))
pool["topsis"] = (d_worst / (d_best + d_worst)).round(4)
pool["rank_wsum"] = pool.mean_suitability.rank(ascending=False, method="first").astype(int)
pool["rank_topsis"] = pool.topsis.rank(ascending=False, method="first").astype(int)
pool["rank_quality"] = pool["rank"]
pool[
    [
        "site",
        "area",
        "nation",
        "site_quality",
        "mean_suitability",
        "topsis",
        "rank_quality",
        "rank_wsum",
        "rank_topsis",
    ]
].to_csv(TAB / "04b_topsis.csv", index=False)
rho = float(pool.mean_suitability.corr(pool.topsis, method="spearman"))
