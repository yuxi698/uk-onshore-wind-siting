"""Rescore fixed footprints under the same AHP draws as stage 08 and re-optimise.

The only change to the original feasible set is the mean preference test.
Existing placements and cash flows are held fixed. All figures use GBP millions.
"""

import importlib
import numpy as np
import pandas as pd
from config import TAB, OUT

a = importlib.import_module("15_portfolios")
a.q = OUT / "robustness"
a.q.mkdir(exist_ok=True)
portfolio = pd.read_csv(OUT / "recommended" / "portfolio.csv")
cells = np.load(a.p / "cells.npy")
keys = pd.read_csv(TAB / "03_ahp_weights.csv").key
layers = np.load(OUT / "layers.npz")
X = np.stack([layers["s_" + key].ravel()[cells].mean(axis=1, dtype=float) for key in keys], axis=1)
rng = np.random.default_rng(42)
matrix = pd.read_csv(TAB / "03_ahp_matrix.csv", index_col=0).to_numpy()
iu = np.triu_indices(7, 1)
draws = []
for _ in range(300):
    z = np.ones((7, 7))
    z[iu] = np.clip(matrix[iu] * np.exp(rng.normal(0, 0.30, 21)), 1 / 9, 9)
    z.T[iu] = 1 / z[iu]
    draws.append((z / z.sum(0)).mean(1))
scores = X @ np.array(draws).T
ref = scores[portfolio.id]
pass_count = (scores >= 3).sum(axis=1)
sites = portfolio[["site", "id", "mean_score"]].copy()
sites[["p05", "p50", "p95"]] = np.percentile(ref, [5, 50, 95], axis=1).T
sites["pass_count"] = pass_count[portfolio.id]
data = pd.DataFrame(draws, columns=keys)
data["sites_passing"] = (ref >= 3).sum(0)
data["lowest_score"] = ref.min(0)
data.to_csv(a.q / "draws.csv", index=False)
print("All 20 pass together", (data.sites_passing == 20).sum(), flush=True)


# At least k/300 passes is equivalent to a threshold on the (301-k)th order statistic.
def optimise(case, values):
    a.m["mean_score"] = values[a.m.id]
    selected = a.solve(case, zone=6, extra="safe>0")
    results.append(
        dict(
            case=case,
            reference_pass=int((values[portfolio.id] >= 3).sum()),
            optimal_count=len(selected),
            retained=int(selected.id.isin(portfolio.id).sum()),
            selected_value_m=selected.safe.sum() if len(selected) == 20 else np.nan,
        )
    )
    return selected


results = []
for case, w in {
    "equal": np.full(7, 1 / 7),
    "technical": [0.40, 0.25, 0.05, 0.10, 0.05, 0.05, 0.10],
    "social": [0.20, 0.10, 0.25, 0.05, 0.25, 0.10, 0.05],
}.items():
    values = X @ w
    sites[case] = values[portfolio.id]
    optimise(case, values)
sites.to_csv(a.q / "preferences.csv", index=False)
for k in [285, 300]:
    values = np.partition(scores, 300 - k, axis=1)[:, 300 - k]
    assert np.array_equal(values >= 3, pass_count >= k)
    optimise("pass_" + str(k), values)

# Feasibility over the union supplies an upper bound for every individual draw.
optimise("union", scores.max(1))
pd.DataFrame(results).to_csv(a.q / "decisions.csv", index=False)
print(sites.round(3).to_string(index=False))
print(pd.DataFrame(results).to_string(index=False))

# Trace the changes by unique catalogue ID. Rows in a new solution are ordered
# geographically, so a site label alone would not establish a match.
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle, Patch

alt = pd.read_csv(a.q / "social.csv")
old = portfolio[~portfolio.id.isin(alt.id)].copy()
new = alt[~alt.id.isin(portfolio.id)].copy()
assert len(old) == len(new) == 2
palette = ["#b5441b", "#087c74", "#b6d8e4"]
ink = "#10324e"
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
fig.subplots_adjust(wspace=0.17, bottom=0.19, top=0.82)
rows = []
for ax, record in zip(axes, old.itertuples()):
    repl = new[new.station == record.station].iloc[0]
    s, t = set(cells[record.id]), set(cells[int(repl.id)])
    rows.append(
        dict(
            site=record.site,
            old_id=record.id,
            new_id=int(repl.id),
            common_km2=len(s & t),
            centre_shift_km=np.hypot(record.row - repl.row, record.col - repl.col),
            neighbour_mean_before=record.people5,
            neighbour_mean_after=repl.people5,
            scenic_km_before=record.scenic_km,
            scenic_km_after=repl.scenic_km,
            cost_m=record.safe - repl.safe,
            score_before=float(sites.loc[sites.id == record.id, "social"].iloc[0]),
            score_after=repl.mean_score,
        )
    )
    for group, color in zip([s - t, t - s, s & t], palette):
        for z in group:
            ax.add_patch(
                Rectangle(
                    (z % 660, 1229 - z // 660),
                    1,
                    1,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.55,
                )
            )
    cx, cy = record.col + 0.5, 1229.5 - record.row
    ax.set(xlim=(cx - 15, cx + 15), ylim=(cy - 12, cy + 12), aspect="equal")
    ax.set_xticks(np.arange(np.ceil((cx - 15) / 5) * 5, cx + 15, 5))
    ax.set_yticks(np.arange(np.ceil((cy - 12) / 5) * 5, cy + 12, 5))
    ax.set_axisbelow(True)
    ax.grid(color="#e5edf2", lw=0.65)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, pad=3, labelsize=10.5, colors="#4d6275")
    ax.set_title(
        f"{record.site}   {record.area}   /   {len(s & t)} km² retained",
        pad=10,
        fontsize=13,
        color=ink,
        weight="bold",
    )
    ax.annotate(
        "N",
        xy=(cx + 12, cy + 10),
        xytext=(cx + 12, cy + 6.5),
        va="top",
        ha="center",
        weight="bold",
        color=ink,
        arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.2),
    )
axes[0].set_ylabel("Northing (km)", color=ink, fontsize=11)
fig.legend(
    handles=[
        Patch(facecolor=c, label=label)
        for c, label in zip(palette, ["Original only", "Alternative only", "Shared cells"])
    ],
    loc="lower center",
    ncol=3,
    frameon=False,
    fontsize=12,
    labelcolor=ink,
)
fig.savefig(
    a.q / "figA3_preferences.png", dpi=320, facecolor="white", bbox_inches="tight", pad_inches=0.04
)
plt.close(fig)
pd.DataFrame(rows).to_csv(a.q / "substitutions.csv", index=False)
