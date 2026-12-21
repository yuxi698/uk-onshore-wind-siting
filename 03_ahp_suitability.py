"""Step 3 - AHP weights and the composite suitability index.

Inputs : outputs/layers.npz (step 2)
Outputs: tables/03_ahp_matrix.csv, tables/03_ahp_weights.csv, tables/03_suitability_classes.csv,
         outputs/suitability.npz (base index + alternative weightings), outputs/suitability_index.tif,
         figures/fig5_suitability.png

The pairwise judgements below use Saaty's 1-9 scale: the entry in row i, column j says how much more important
factor i is than factor j. Only the upper triangle is typed; the lower triangle is its reciprocal.
"""

import sys

import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.transform import from_origin

from config import BNG, CELL, FIG, NX, NY, OUT, TAB, X0, Y1
from style import INK, INK2, SEA, bar_axes, base_map, load_countries, plt, scale_bar, setup_style
from matplotlib.patches import Patch

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
EXTENT = (X0, X0 + NX * CELL, Y1 - NY * CELL, Y1)
KEYS = ["wind", "grid", "people", "slope", "landscape", "landcover", "road"]
LABELS = [
    "Wind resource",
    "Grid proximity",
    "Distance from people",
    "Slope",
    "Landscape setting",
    "Land cover",
    "Road access",
]
UPPER = {  # (row, column): judgement
    ("wind", "grid"): 2,
    ("wind", "people"): 3,
    ("wind", "slope"): 4,
    ("wind", "landscape"): 4,
    ("wind", "landcover"): 5,
    ("wind", "road"): 6,
    ("grid", "people"): 2,
    ("grid", "slope"): 3,
    ("grid", "landscape"): 3,
    ("grid", "landcover"): 4,
    ("grid", "road"): 4,
    ("people", "slope"): 2,
    ("people", "landscape"): 2,
    ("people", "landcover"): 3,
    ("people", "road"): 3,
    ("slope", "landscape"): 1,
    ("slope", "landcover"): 2,
    ("slope", "road"): 2,
    ("landscape", "landcover"): 2,
    ("landscape", "road"): 2,
    ("landcover", "road"): 1,
}
RANDOM_INDEX = {
    3: 0.58,
    4: 0.90,
    5: 1.12,
    6: 1.24,
    7: 1.32,
    8: 1.41,
    9: 1.45,
}  # Saaty's random consistency index


def ahp(upper, keys):
    n = len(keys)
    A = np.ones((n, n))
    for (r, c), v in upper.items():
        i, j = keys.index(r), keys.index(c)
        A[i, j], A[j, i] = v, 1 / v
    w_mean = (A / A.sum(axis=0)).mean(
        axis=1
    )  # the lecture method: normalise each column, average each row
    vals, vecs = np.linalg.eig(A)
    k = np.argmax(vals.real)
    w_eig = np.abs(vecs[:, k].real)
    w_eig /= w_eig.sum()  # Saaty's principal-eigenvector method (reported for comparison)
    lam = float((A @ w_mean / w_mean).mean())
    ci = (lam - n) / (n - 1)
    return A, w_mean, w_eig, lam, ci, ci / RANDOM_INDEX[n]


A, w, w_eig, lam, ci, cr = ahp(UPPER, KEYS)
pd.DataFrame(A, index=LABELS, columns=LABELS).round(3).to_csv(TAB / "03_ahp_matrix.csv")
wt = pd.DataFrame(
    dict(factor=LABELS, key=KEYS, weight=w.round(4), weight_eigenvector=w_eig.round(4))
)
wt.to_csv(TAB / "03_ahp_weights.csv", index=False)
print(pd.DataFrame(A, index=KEYS, columns=KEYS).round(2).to_string())
print(wt.to_string(index=False))
print(
    f"lambda_max {lam:.3f}  CI {ci:.4f}  CR {cr:.4f}  ({'consistent' if cr <= 0.10 else 'NOT consistent'}: threshold 0.10)"
)
(TAB / "03_ahp_consistency.txt").write_text(
    f"lambda_max={lam:.4f}\nCI={ci:.4f}\nRI={RANDOM_INDEX[len(KEYS)]}\nCR={cr:.4f}\n",
    encoding="utf-8",
)

# alternative weightings for the sensitivity test in step 4
SCHEMES = {
    "AHP (base case)": w,
    "Equal weights": np.full(len(KEYS), 1 / len(KEYS)),
    "Techno-economic": np.array(
        [0.40, 0.25, 0.05, 0.10, 0.05, 0.05, 0.10]
    ),  # wind, grid, road and slope dominate
    "Social-environmental": np.array(
        [0.20, 0.10, 0.25, 0.05, 0.25, 0.10, 0.05]
    ),  # people and landscape dominate
}
L = np.load(OUT / "layers.npz")
avail, land, nation = L["avail"], L["land"], L["nation"]
stack = np.stack([L[f"s_{k}"] for k in KEYS])
suit = {}
for name, ww in SCHEMES.items():
    s = np.tensordot(ww / ww.sum(), stack, axes=1).astype("float32")
    suit[name] = np.where(avail, s, np.nan)
# the same AHP weights applied to the two other wind datasets (their own wind score and their own developable land)
for v, label in (("A", "Wind data: supplied only"), ("C", "Wind data: Global Wind Atlas")):
    st = stack.copy()
    st[KEYS.index("wind")] = L[f"s_wind_{v}"]
    suit[label] = np.where(L[f"avail_{v}"], np.tensordot(w, st, axes=1).astype("float32"), np.nan)
base = suit["AHP (base case)"]
np.savez_compressed(
    OUT / "suitability.npz",
    **{f"s{i}": v for i, v in enumerate(suit.values())},
    names=np.array(list(suit)),
)
with rasterio.open(
    OUT / "suitability_index.tif",
    "w",
    driver="GTiff",
    height=NY,
    width=NX,
    count=1,
    dtype="float32",
    crs=BNG,
    transform=from_origin(X0, Y1, CELL, CELL),
    nodata=np.nan,
    compress="deflate",
) as dst:
    dst.write(base, 1)

# suitability classes
BINS = [1, 2.5, 3.0, 3.5, 4.0, 5.01]
NAMES = ["Low (<2.5)", "Moderate (2.5–3.0)", "Good (3.0–3.5)", "High (3.5–4.0)", "Very high (≥4.0)"]
nation_names = (
    (TAB / "02_names.txt").read_text(encoding="utf-8").splitlines()[0].split("=")[1].split("|")
)
rows = []
for i, nm in enumerate(NAMES):
    m = (base >= BINS[i]) & (base < BINS[i + 1])
    rows.append(
        dict(
            {
                "class": nm,
                "km2": int(m.sum()),
                "share_of_uk_land_pct": round(100 * m.sum() / land.sum(), 2),
            },
            **{n: int((m & (nation == j + 1)).sum()) for j, n in enumerate(nation_names)},
        )
    )
cls = pd.DataFrame(rows)
cls.to_csv(TAB / "03_suitability_classes.csv", index=False)
print(cls.to_string(index=False))
print(
    "base index on developable land: mean %.2f, p5 %.2f, p95 %.2f, max %.2f"
    % (np.nanmean(base), *np.nanpercentile(base, [5, 95]), np.nanmax(base))
)
for name, s in suit.items():
    ok = avail & np.isfinite(s)
    print(
        f"  {name:30s} Spearman vs base: {pd.Series(s[ok]).corr(pd.Series(base[ok]), method='spearman'):.3f}"
    )

# ------------------------------------------------------------------ Figure 5
countries = load_countries()
cols = ["#cce3fd", "#84b9f3", "#338ced", "#17559f", "#082650"]
fig = plt.figure(figsize=(7.2, 5.8))
ax = fig.add_axes([0.0, 0.0, 0.5, 1.0])
ax.set_facecolor(SEA)
ax.imshow(
    np.ma.masked_where(~land, np.where(avail, 0, 1)),
    extent=EXTENT,
    cmap=ListedColormap(["#f3f1ec", "#dcdad4"]),
    vmin=0,
    vmax=1,
    interpolation="nearest",
    zorder=2,
)
im = ax.imshow(
    np.ma.masked_invalid(base),
    extent=EXTENT,
    cmap=ListedColormap(cols),
    norm=BoundaryNorm(BINS, len(cols)),
    interpolation="nearest",
    zorder=3,
)
base_map(ax, countries, face="none", edge="#8f8f8f", lw=0.3)
scale_bar(ax)
axl = fig.add_axes([0.53, 0.58, 0.45, 0.36])
axl.axis("off")

axl.legend(
    handles=[Patch(facecolor=c, label=n) for c, n in zip(cols[::-1], NAMES[::-1])]
    + [Patch(facecolor="#dcdad4", label="Excluded by a constraint")],
    loc="upper left",
    frameon=False,
    title="Suitability index (1–5)",
    alignment="left",
    fontsize=8.5,
    title_fontsize=9,
)
axb = fig.add_axes([0.64, 0.10, 0.33, 0.36])
top = cls.set_index("class").loc[["High (3.5–4.0)", "Very high (≥4.0)"], nation_names].sum()
order = top.sort_values().index
axb.barh(order, top[order].values / 1000, color="#17559f", height=0.6)
for j, n in enumerate(order):
    axb.text(
        top[n] / 1000 + top.max() / 1000 * 0.02,
        j,
        f"{top[n]:,.0f} km²",
        va="center",
        fontsize=8.5,
        color=INK,
    )
bar_axes(axb)
axb.set_xlim(0, top.max() / 1000 * 1.45)
axb.set_xlabel("Area scoring 3.5 or more (thousand km²)")
axb.set_title("High and very high suitability", loc="left", fontweight="bold")
fig.savefig(FIG / "fig5_suitability.png")
plt.close(fig)

# AHP weights bar (small figure used beside the matrix in the report)
fig, ax = plt.subplots(figsize=(4.2, 2.3))
o = np.argsort(w)
ax.barh(np.array(LABELS)[o], w[o] * 100, color="#257de0", height=0.62)
for j, i in enumerate(o):
    ax.text(w[i] * 100 + 0.6, j, f"{w[i] * 100:.1f}%", va="center", fontsize=8.5, color=INK)
bar_axes(ax)
ax.set_xlim(0, w.max() * 100 * 1.2)
ax.set_xlabel("AHP weight (%)")
ax.set_title(
    f"Consistency ratio = {cr:.3f} (acceptable below 0.10)", loc="left", fontsize=8.5, color=INK2
)
fig.savefig(FIG / "fig5b_ahp_weights.png")
plt.close(fig)
print("saved suitability and figure 5")
