"""Reconcile UK statistics and register entries. Build report Figures 1, 2 and F2.

The REPD key crosswalk is indexed from zero before any row filters. The only
exclusion is a repeated full source row. Missing capacity and location are
handled independently. Keep pixels across coasts in both density panels.
"""

from config import ROOT, OUT, TAB
from style import load_countries
import numpy as np
import pandas as pd

folder = OUT / "context"
folder.mkdir(exist_ok=True)
power = pd.read_csv(ROOT / "electricity_2025.csv")
uk = power[power.area == "UK"].set_index("technology")
assert np.allclose(
    uk[["MW", "GWh"]],
    power[power.area != "UK"].groupby("technology")[["MW", "GWh"]].sum().loc[uk.index],
)
raw = pd.read_pickle(TAB / "repd_clean.pkl")
key = pd.read_csv(ROOT / "wind_keys.csv").set_index("source_row")
reg = raw.join(key, how="inner", validate="one_to_one")
assert (reg.detail == reg["Development Status (short)"]).all()
assert reg.loc[reg.duplicate == 1, "ref_id"].tolist() == [7679]
assert (reg.ref_id.duplicated().astype(int) == reg.duplicate).all()
reg = reg[reg.duplicate == 0].copy()
reg["located"] = reg.x.notna() & reg.y.notna()
reg["reported"] = reg.mw.notna()
reg["spatial_mw"] = reg.mw.where(reg.located)
reg["type"] = reg["Technology Type"].str.split().str[1]
for name, cols in [("stages", ["type", "detail"]), ("nations", ["type", "Country", "detail"])]:
    t = reg.groupby(cols).agg(
        records=("ref_id", "size"),
        located=("located", "sum"),
        reported=("reported", "sum"),
        known_MW=("mw", "sum"),
        mapped_MW=("spatial_mw", "sum"),
    )
    t.round(4).to_csv(folder / (name + ".csv"))
reg.loc[
    ~reg.located | ~reg.reported, ["ref_id", "type", "detail", "Country", "name", "mw", "x", "y"]
].to_csv(folder / "missing.csv", index=False)
on = reg[reg.type == "Onshore"]
assert (len(on), on.located.sum(), on.reported.sum()) == (1509, 1504, 1419)
assert np.isclose(on[on.status == "Planned"].mw.sum(), 18531.49)
assert np.isclose(on.loc[~on.located, "mw"].sum(), 382.3)
assert np.isclose(on.loc[on.ref_id.isin([4011, 4178]), "mw"].sum(), 522.8)


def aggregate(frame, size, dx=0, dy=0):
    a = frame.assign(e=np.floor(frame.x / 1000 / size - dx), n=np.floor(frame.y / 1000 / size - dy))
    return a.groupby(["e", "n"]).agg(MW=("mw", "sum"), records=("ref_id", "size")).reset_index()


def half(v):
    return int(np.searchsorted(v.cumsum(), v.sum() / 2) + 1)


records, cells = [], {}
for stage in ["operating", "including_construction"]:
    t = reg[reg.detail.eq("Operational") if stage == "operating" else reg.status.ne("Planned")]
    assert t.located.all() and t.reported.all()
    for name, frame in t.groupby("type"):
        for side in [15, 25, 50]:
            for dx in [0, 0.5]:
                for dy in [0, 0.5]:
                    c = aggregate(frame, side, dx, dy)
                    assert np.isclose(c.MW.sum(), frame.mw.sum()) and c.records.sum() == len(frame)
                    if stage == "operating" and side == 25 and dx == 0 and dy == 0:
                        cells[name] = c
                        c.assign(east_km=c.e * 25, north_km=c.n * 25).to_csv(
                            folder / (name.lower() + "_25km.csv"), index=False
                        )
                    v = np.sort(c.MW.to_numpy())[::-1]
                    records.append(
                        dict(
                            stage=stage,
                            type=name,
                            km=side,
                            shift_e=dx,
                            shift_n=dy,
                            records=len(frame),
                            median_MW=frame.mw.median(),
                            occupied=len(v),
                            half_cells=half(v),
                            top5_pct=100 * v[:5].sum() / v.sum(),
                            peak_MW=v.max(),
                            total_MW=v.sum(),
                            count_half_cells=half(np.sort(c.records.to_numpy())[::-1]),
                        )
                    )
tests = pd.DataFrame(records)
tests["occupied_pct_to_half"] = 100 * tests.half_cells / tests.occupied
tests.to_csv(folder / "sensitivity.csv", index=False)
print(tests.query("shift_e==0 and shift_n==0").round(3).to_string(index=False))
print(
    tests.groupby(["stage", "type", "km"])
    .agg({"half_cells": ["min", "max"], "top5_pct": ["min", "max"]})
    .round(1)
)
for name, t in cells.items():
    print(name, t.nlargest(5, "MW").to_string(index=False))


from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patheffects as pe
from matplotlib.lines import Line2D

ink, blue, teal, rust, grey, grid = "#10324e", "#1065a7", "#007d73", "#b84518", "#4d6275", "#d7e2e9"
plum = "#7c468a"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11.4,
        "text.color": ink,
        "axes.labelcolor": ink,
        "ytick.color": grey,
        "xtick.color": grey,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)
land = load_countries()
land.geometry = land.geometry.scale(xfact=0.001, yfact=0.001, origin=(0, 0))


def save(fig, name):
    fig.savefig(
        folder / (name + ".png"), dpi=320, bbox_inches="tight", pad_inches=0.04, facecolor="white"
    )
    plt.close(fig)


def map_base(ax):
    land.plot(ax=ax, facecolor="#eef2f3", edgecolor="#95aab9", linewidth=0.46)
    ax.set(xlim=(-35, 755), ylim=(-93, 1235), aspect="equal")
    ax.set_axis_off()
    ax.plot([497, 697], [-58, -58], lw=1.4, color=ink)
    ax.plot([497, 497, 697, 697], [-49, -63, -63, -49], lw=1.3, color=ink)
    ax.text(597, -37, "200 km", ha="center", fontsize=10.6)
    ax.annotate(
        "", xy=(688, 1156), xytext=(688, 1043), arrowprops=dict(arrowstyle="-|>", color=ink, lw=1.5)
    )
    ax.text(688, 1165, "N", ha="center", weight="bold", fontsize=10.5)


def label(ax, x, y, u, v, txt, col=ink, side="left"):
    ax.annotate(
        txt,
        (x, y),
        (u, v),
        ha=side,
        va="center",
        fontsize=10.35,
        weight="bold",
        color=col,
        arrowprops=dict(arrowstyle="-", color=col, lw=0.88, shrinkB=2),
        path_effects=[pe.withStroke(linewidth=2.8, foreground="white")],
        zorder=8,
    )


def hdr(ax, name, detail, color):
    ax.text(
        0.5,
        1.09,
        name,
        transform=ax.transAxes,
        ha="center",
        weight="bold",
        fontsize=13.9,
        color=color,
    )
    ax.text(0.5, 1.025, detail, transform=ax.transAxes, ha="center", fontsize=11.2, color=grey)


# Keep the official REPD coordinates unchanged and overlay external evidence.
loc = pd.read_csv(ROOT / "location_audit.csv")
audit = on.loc[~on.located, ["ref_id", "detail", "mw"]].merge(
    loc, on="ref_id", how="outer", validate="one_to_one", indicator=True
)
assert audit["_merge"].eq("both").all() and len(audit) == 5
xy = audit[["easting_m", "northing_m"]].to_numpy() / 1000
chosen = np.load(OUT / "recommended/final_cells.npz")["cells"].ravel()
points = np.column_stack((chosen % 660 + 0.5, 1229.5 - chosen // 660))
from scipy.spatial.distance import cdist

audit["km_to_selected_cell"] = cdist(xy, points).min(axis=1)
audit["nominal_buffer_km"] = 1 + np.sqrt(audit.mw / 5 / np.pi)
assert (
    audit.km_to_selected_cell.dropna()
    > audit.loc[audit.km_to_selected_cell.notna(), "nominal_buffer_km"] + 1
).all()
audit.drop(columns="_merge").to_csv(folder / "external_locations.csv", index=False)
# All locatable onshore records. Use binned symbols to keep small schemes visible.
fig = plt.figure(figsize=(10, 8.32))
for i, (stage, colour) in enumerate(
    zip(["Operational", "Under construction", "Planned"], [blue, teal, rust])
):
    t = on[on.status == stage]
    ax = fig.add_axes([0.004 + i * 0.334, 0.344, 0.321, 0.585])
    map_base(ax)
    hdr(
        ax,
        stage,
        f"{t.located.sum() + (4 if i == 2 else 0)} mapped   /   {t.mw.sum() / 1000:.2f} GW known",
        colour,
    )
    for status, c in (
        [("Awaiting Construction", rust), ("Application Submitted", plum)]
        if i == 2
        else [(t.detail.iloc[0], colour)]
    ):
        z = t[t.located & (t.detail == status)].sort_values("mw", ascending=False)
        b = z[z.reported]
        ax.scatter(
            b.x / 1000,
            b.y / 1000,
            s=np.select([b.mw < 20, b.mw < 100], [10, 40], default=105),
            linewidths=0.36,
            facecolors=c,
            edgecolors="white",
            alpha=0.80,
            zorder=4,
        )
        b = z[~z.reported]
        ax.scatter(
            b.x / 1000, b.y / 1000, s=17, facecolors="none", edgecolors=c, linewidths=0.82, zorder=5
        )
    if i == 0:
        label(ax, 443, 1162, 235, 1160, "Viking", side="right")
        label(ax, 302, 621, 506, 677, "Clyde")
    if i == 1:
        label(ax, 207, 70, 12, 188, "Cornwall")
    if i == 2:
        for rec in audit.dropna(subset=["easting_m"]).itertuples():
            center = rec.basis == "centre"
            ax.scatter(
                rec.easting_m / 1000,
                rec.northing_m / 1000,
                marker="D" if center else "^",
                edgecolor=ink,
                facecolor="#fff9bf",
                lw=1,
                s=63,
                zorder=7,
            )
        for h, (marker, title) in enumerate([("D", "Site centre"), ("^", "Proxy")]):
            ax.scatter(
                [495],
                [856 - 65 * h],
                s=56,
                marker=marker,
                edgecolor=ink,
                facecolor="#fff9bf",
                lw=1,
                zorder=7,
            )
            ax.text(531, 856 - 65 * h, title, va="center", fontsize=10.6, weight="bold", color=ink)
        for j, (col, name) in enumerate([(rust, "Consented"), (plum, "Submitted")]):
            ax.scatter([1], [1149 - 71 * j], s=44, color=col)
            ax.text(37, 1149 - 71 * j, name, va="center", fontsize=11.2, color=col, weight="bold")
for x in [0.332, 0.666]:
    fig.add_artist(Line2D([x, x], [0.34, 0.985], transform=fig.transFigure, color=grid, lw=1))
lg = fig.add_axes([0.0, 0.275, 1, 0.056])
lg.set(xlim=(0, 1), ylim=(0, 1))
lg.axis("off")
lg.text(0.01, 0.5, "Capacity per record", va="center", weight="bold", fontsize=11.6)
for x, s, txt in [
    (0.285, 10, "<20 MW"),
    (0.46, 40, "20–<100 MW"),
    (0.675, 105, "≥100 MW"),
    (0.86, 17, "Unknown"),
]:
    lg.scatter(x, 0.5, s=s, facecolors=ink if s != 17 else "none", edgecolors=ink, lw=0.75)
    lg.text(x + 0.022, 0.5, txt, va="center", fontsize=11.2)

# Same four technologies, different quantities. The printed units identify each scale.
for j, (metric, title, col) in enumerate(
    [("MW", "Capacity at end of 2025  ·  GW", blue), ("GWh", "Generation in 2025  ·  TWh", teal)]
):
    x0 = 0.005 + j * 0.505
    ax = fig.add_axes([x0, 0.004, 0.49, 0.262])
    ax.set(xlim=(0, 1), ylim=(-0.5, 5.0))
    ax.axis("off")
    ax.plot([0, 1], [4.95, 4.95], lw=1.3, color=grid)
    ax.text(0, 4.22, title, va="center", color=ink, weight="bold", fontsize=12.1)
    series = uk[metric] / 1000
    for k, name in enumerate(["Solar PV", "Onshore wind", "Offshore wind", "Hydro"]):
        y = 3.12 - k * 0.99
        ax.text(0.0, y, name, va="center", fontsize=11.4)
        ax.barh(y, 0.49 * series[name] / series.max(), height=0.48, left=0.336, color=col)
        ax.text(
            0.972, y, f"{series[name]:.2f}", va="center", ha="right", weight="bold", fontsize=11.3
        )
save(fig, "fig1_register")

# A single discrete legend on two identical map frames, including coastal cells.
fig = plt.figure(figsize=(10.2, 5.64))
colours = ["#c0dfed", "#69b6ce", "#22879f", "#11486f", "#ba4117"]
edges = [20, 100, 250, 500]
for i, (name, c) in enumerate(zip(["Onshore", "Offshore"], [blue, rust])):
    ax = fig.add_axes([0.001 + 0.321 * i, 0.116, 0.313, 0.77])
    map_base(ax)
    t = cells[name]
    hdr(ax, name, f"{t.records.sum()} records   /   {t.MW.sum() / 1000:.2f} GW", c)
    for r in t.itertuples():
        ax.add_patch(
            Rectangle(
                (r.e * 25, r.n * 25),
                25,
                25,
                fc=colours[np.searchsorted(edges, r.MW, side="right")],
                ec="white",
                lw=0.28,
                zorder=3,
            )
        )
    if i == 0:
        label(ax, 261, 639, 492, 751, "Whitelee")
        label(ax, 313, 613, 540, 602, "Clyde")
    else:
        label(ax, 638, 461, 695, 566, "Hornsea 2", side="right")
        label(ax, 351, 901, 462, 947, "Moray")
ax = fig.add_axes([0.69, 0.26, 0.292, 0.51])
ax.set(xlim=(0, 40), ylim=(0, 103), xticks=np.arange(0, 41, 10), yticks=[0, 25, 50, 75, 100])
ax.tick_params(length=0, pad=5, labelsize=10.5)
ax.spines[["left", "bottom"]].set_color(grid)
ax.set_axisbelow(True)
ax.grid(axis="y", color=grid, lw=0.85)
ax.set_xlabel("Highest-capacity cells", labelpad=6, fontsize=11.2)
ax.axhline(50, ls="--", lw=1.1, color=grey)
for name, c in [("Offshore", rust), ("Onshore", blue)]:
    v = np.sort(cells[name].MW.to_numpy())[::-1]
    y = 100 * np.cumsum(v) / v.sum()
    n = half(v)
    ax.step(np.arange(len(y) + 1), np.r_[0, y], where="post", color=c, lw=2.4)
    ax.scatter(n, y[n - 1], color=c, s=45, zorder=4)
    ax.annotate(
        str(n),
        (n, 50),
        (0, -20),
        textcoords="offset points",
        ha="center",
        weight="bold",
        color=c,
        fontsize=12.5,
    )
fig.text(0.834, 0.958, "Share of capacity", weight="bold", fontsize=13.7, ha="center")
fig.text(0.834, 0.906, "Cumulative UK total (%)", ha="center", fontsize=11.5, color=grey)
fig.text(0.75, 0.815, "Offshore", ha="center", weight="bold", fontsize=11.5, color=rust)
fig.text(0.91, 0.815, "Onshore", ha="center", weight="bold", fontsize=11.5, color=blue)
ax = fig.add_axes([0.0, 0.00, 1, 0.086])
ax.set(xlim=(0, 1), ylim=(0, 1))
ax.axis("off")
ax.text(0.012, 0.46, "MW per 25 km square", va="center", weight="bold", fontsize=11.5)
for x, c, txt in zip(
    [0.259, 0.406, 0.559, 0.72, 0.889],
    colours,
    [">0–<20", "20–<100", "100–<250", "250–<500", "≥500"],
):
    ax.add_patch(Rectangle((x, 0.22), 0.031, 0.49, fc=c))
    ax.text(x + 0.041, 0.46, txt, va="center", fontsize=10.9)
save(fig, "fig2_density")

# National points may coincide even after an exact repeat has been removed.
# Export one row per REPD ID and map close-ups of the three stage panels.
on[["ref_id", "detail", "Country", "x", "y", "mw"]].rename(
    columns={"x": "easting_m", "y": "northing_m"}
).to_csv(folder / "onshore.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(10, 3.05))
fig.subplots_adjust(top=0.81, wspace=0.29, bottom=0.14, left=0.04, right=0.985)
for i, (ax, title, stage, c, extent) in enumerate(
    zip(
        axs,
        ["Whitelee cell", "Cornwall", "Northern Ireland"],
        ["Operational", "Under construction", "Planned"],
        [blue, teal, rust],
        [(250, 275, 625, 650), (130, 258, 0, 128), (-3, 182, 441, 626)],
    )
):
    west, east, south, north = extent
    land.plot(ax=ax, facecolor="#edf3f5", edgecolor="#9bafbc", linewidth=0.55)
    ax.set(xlim=(west, east), ylim=(south, north), aspect="equal", xlabel="Easting (km)", ylabel="")
    ax.tick_params(length=0, pad=3, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(color="#ccdce4", lw=0.45)
    for sp in ax.spines.values():
        sp.set_color(grid)
    t = on[
        on.located
        & (on.status == stage)
        & on.x.between(west * 1000, east * 1000, inclusive="left")
        & on.y.between(south * 1000, north * 1000, inclusive="left")
    ]
    if i == 2:
        t = t[t.Country == "Northern Ireland"]
    assert len(t) == [13, 2, 200][i]
    ax.set_title(title, color=c, fontsize=13.3, fontweight="bold", pad=22)
    ax.text(
        0.5,
        1.038,
        f"{len(t)} records",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        color=grey,
        fontsize=10.8,
    )
    if i == 0:
        ax.set_xticks([250, 260, 270])
        ax.set_yticks([630, 640, 650])
        groups = t.groupby(["x", "y"]).mw.agg(["size", "sum"]).reset_index()
        ax.scatter(
            groups.x / 1000, groups.y / 1000, color=c, s=36, edgecolors="white", lw=0.5, zorder=2
        )
        label(ax, 271.915, 639.557, 272.6, 629, "Kype Muir", side="right")
        label(ax, 256.8, 645.435, 261.8, 646.4, "Whitelee")
    if i == 1:
        ax.set_xticks([150, 200, 250])
        ax.set_yticks([0, 50, 100])
        ax.scatter(t.x / 1000, t.y / 1000, color=c, s=45, edgecolors="white", lw=0.5, zorder=2)
        label(ax, 216, 88, 203, 109, "0.9 MW", side="right")
        label(ax, 199, 54, 211, 26, "4.3 MW")
    if i == 2:
        ax.set_xticks([0, 50, 100, 150])
        ax.set_yticks([450, 500, 550, 600])
        for status, col in [("Awaiting Construction", rust), ("Application Submitted", plum)]:
            b = t[t.detail == status]
            ax.scatter(
                b.x / 1000, b.y / 1000, s=16, c=col, edgecolors="white", linewidth=0.32, alpha=0.88
            )
axs[0].set_ylabel("Northing (km)", color=ink, fontsize=10.5)
save(fig, "figF2_details")
