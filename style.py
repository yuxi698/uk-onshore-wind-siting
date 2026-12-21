"""Plot style and small map helpers shared by all figure scripts."""

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from config import BNG, DL, X0, X1, Y0, Y1

matplotlib.use("Agg")


# categorical hues (max three on a map), text inks, neutrals
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LAND, SEA, NODATA = "#f3f1ec", "#e6eef4", "#d9d9d9"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#0e3d7e", "#082650"]
)
SEQ_WARM = LinearSegmentedColormap.from_list(
    "seq_orange", ["#fff3ea", "#fdd3b8", "#f9a472", "#f47230", "#b8480f", "#6e2804"]
)


def setup_style():
    plt.rcParams.update(
        {
            "font.family": ["Segoe UI", "Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "text.color": INK,
            "axes.labelcolor": INK2,
            "xtick.color": INK2,
            "ytick.color": INK2,
            "axes.edgecolor": AXIS,
            "axes.linewidth": 0.8,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def load_countries():
    """UK nations in British National Grid (ONS, generalised boundaries)."""
    g = gpd.read_file(DL / "ons_countries_2025.geojson").to_crs(BNG)
    name = [c for c in g.columns if c.upper().startswith("CTRY") and c.upper().endswith("NM")][0]
    return g.rename(columns={name: "country"})[["country", "geometry"]]


def base_map(ax, countries, sea=True, edge="#b5b5b5", face=LAND, lw=0.4):
    """Draw the UK outline and frame the standard map window."""
    if sea:
        ax.set_facecolor(SEA)
    countries.plot(ax=ax, color=face, edgecolor=edge, linewidth=lw, zorder=1)
    ax.set_xlim(X0 - 10_000, X1 + 10_000)
    ax.set_ylim(Y0, Y1 - 10_000)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for s in ax.spines.values():
        s.set_color(AXIS)
        s.set_linewidth(0.8)


def scale_bar(ax, km=100, x=0.06, y=0.035):
    x0 = X0 + x * (X1 - X0)
    y0 = Y0 + y * (Y1 - Y0)
    ax.plot(
        [x0, x0 + km * 1000], [y0, y0], color=INK, linewidth=1.8, solid_capstyle="butt", zorder=30
    )
    ax.text(
        x0 + km * 500,
        y0 + 9_000,
        f"{km} km",
        ha="center",
        va="bottom",
        fontsize=8,
        color=INK,
        zorder=30,
    )


def bar_axes(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(length=0)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
