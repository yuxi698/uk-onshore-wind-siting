"""Step 4b - how robust is the choice of sites to the subjective part of the method?

1. Monte Carlo on the AHP judgements. Every pairwise judgement is multiplied by a random log-normal factor
   (sigma = 0.30, i.e. a judgement of 3 mostly falls between about 2 and 4.5), the weights are recomputed, and the
   whole site selection is repeated. After N_DRAWS repetitions each base site has a selection frequency.
   (Approach: Feizizadeh, Jankowski and Blaschke, 2014.)
2. A second ranking method. The 60 best non-overlapping candidate sites are ranked again with TOPSIS
   (Hwang and Yoon, 1981) instead of the weighted sum, using the same AHP weights.

Outputs: tables/04b_mc_site_frequency.csv, tables/04b_mc_weights.csv, tables/04b_topsis.csv, tables/04b_summary.csv,
         outputs/mc_selection_count.npy, figures/fig8_robustness.png
"""
import sys
import time

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from config import CELL, FIG, NX, NY, OUT, TAB, X0, Y1
from siting import L, MIN_SPACING, cell_xy, pick, same_site, site_quality
from style import BLUE, INK, INK2, ORANGE, SEQ, bar_axes, base_map, load_countries, plt, scale_bar, setup_style

sys.stdout.reconfigure(encoding="utf-8")
setup_style()
N_DRAWS, SIGMA, SEED = 300, 0.30, 42
KEYS = pd.read_csv(TAB / "03_ahp_weights.csv").key.tolist()
LABELS = pd.read_csv(TAB / "03_ahp_weights.csv").factor.tolist()
A0 = pd.read_csv(TAB / "03_ahp_matrix.csv", index_col=0).to_numpy()
w0 = pd.read_csv(TAB / "03_ahp_weights.csv").weight.to_numpy()
stack = np.stack([L[f"s_{k}"] for k in KEYS])
avail = L["avail"]
sites = pd.read_csv(TAB / "04_sites.csv")
base_sites = list(zip(sites.row, sites.col))


def weights_from(A):
    return (A / A.sum(axis=0)).mean(axis=1)


# ------------------------------------------------------------------ 1. Monte Carlo on the pairwise judgements
# Avoid repeating 61 convolutions per draw. The set of eligible cells is fixed.
# Cache the eligible neighbours of each possible centre, obtain the 100th order
# statistic by partition, then apply the identical thresholds and FFT tie-break.
from siting import DISK, NEED, RADIUS
from scipy.signal import fftconvolve
thresholds = np.arange(5.,2.-1e-9,-.05)[::-1].copy()
rr0,cc0=np.where((fftconvolve(avail.astype("float32"),DISK,mode="same") >= NEED-.5)&L["land"])
dr,dc=np.where(DISK)
padded=np.pad(np.where(avail,np.arange(avail.size,dtype="int32").reshape(avail.shape),-1),RADIUS,constant_values=-1)
idx=padded[rr0[:,None]+dr,cc0[:,None]+dc]
idx.sort(axis=1)
idx=idx[:,-int(np.max((idx>=0).sum(1))):].copy()
del padded
def quality_fixed_mask(s):
    filled=np.nan_to_num(s,nan=0.)
    windows=np.append(filled.ravel(),0.)[idx]
    windows.partition(-NEED,axis=1)
    j=np.searchsorted(thresholds,windows[:,-NEED],side="right")-1
    q=np.full(s.shape,np.nan,"float32")
    q[rr0,cc0]=np.where(j>=0, thresholds[j],np.nan)
    q+=1e-3*fftconvolve(filled,DISK,mode="same")/DISK.sum()
    return q
rng = np.random.default_rng(SEED)
n = len(KEYS)
iu = np.triu_indices(n, 1)
hits = np.zeros(len(base_sites), int)
count = np.zeros((NY, NX), "float32")            # how often each cell is the centre of a selected site
W, same, t0 = [], [], time.time()
centres=[]
for d in range(N_DRAWS):
    A = np.ones((n, n))
    A[iu] = np.clip(A0[iu] * np.exp(rng.normal(0, SIGMA, len(iu[0]))), 1 / 9, 9)
    A.T[iu] = 1 / A[iu]
    w = weights_from(A)
    W.append(w)
    suit = np.where(avail, np.tensordot(w, stack, axes=1), np.nan)
    q=quality_fixed_mask(suit)
    if d in (0,1,2):
        assert np.array_equal(q,site_quality(suit,step=.05,floor=2.),equal_nan=True)
        print("Full threshold grid matches partition implementation for draw",d+1,flush=True)
    ch=pick(q)
    assert len(ch)==len(base_sites)
    centres.extend([(d+1, r, c) for r,c,_ in ch])
    for r, c, _ in ch:
        count[r, c] += 1
    hit = np.array([same_site(r, c, ch) for r, c in base_sites])
    hits += hit
    same.append(int(hit.sum()))
    if (d + 1) % 25 == 0:
        print(f"  draw {d + 1}/{N_DRAWS}  ({time.time() - t0:.0f} s)  mean sites kept so far {np.mean(same):.1f}", flush=True)
W = np.array(W)
np.save(OUT / "mc_selection_count.npy", count)
pd.DataFrame(centres,columns=["draw","row","col"]).to_csv(TAB/"04b_mc_centres.csv",index=False)
freq = sites[["site", "area", "nation", "region", "site_quality", "capacity_factor"]].copy()
freq["mc_frequency_pct"] = (100 * hits / N_DRAWS).round(1)
freq.to_csv(TAB / "04b_mc_site_frequency.csv", index=False)
wt = pd.DataFrame(dict(factor=LABELS, base=w0.round(3), mean=W.mean(0).round(3), p5=np.percentile(W, 5, axis=0).round(3),
                       p95=np.percentile(W, 95, axis=0).round(3)))
wt.to_csv(TAB / "04b_mc_weights.csv", index=False)
print(freq.to_string(index=False))
print(wt.to_string(index=False))

# ------------------------------------------------------------------ 2. TOPSIS on the candidate pool
pool = pd.read_csv(TAB / "04_candidate_pool.csv")
X = pool[[f"score_{k}" for k in KEYS]].to_numpy()                 # all criteria are "larger is better" scores (1-5)
V = X / np.sqrt((X ** 2).sum(axis=0)) * w0                          # vector-normalised, weighted decision matrix
d_best, d_worst = np.sqrt(((V - V.max(0)) ** 2).sum(1)), np.sqrt(((V - V.min(0)) ** 2).sum(1))
pool["topsis"] = (d_worst / (d_best + d_worst)).round(4)
pool["rank_wsum"] = pool.mean_suitability.rank(ascending=False, method="first").astype(int)
pool["rank_topsis"] = pool.topsis.rank(ascending=False, method="first").astype(int)
pool["rank_quality"] = pool["rank"]
pool[["site", "area", "nation", "site_quality", "mean_suitability", "topsis", "rank_quality", "rank_wsum", "rank_topsis"]].to_csv(
    TAB / "04b_topsis.csv", index=False)
rho = float(pool.mean_suitability.corr(pool.topsis, method="spearman"))
top20 = len(set(pool.nsmallest(20, "rank_wsum").site) & set(pool.nsmallest(20, "rank_topsis").site))
summary = pd.DataFrame([dict(
    mc_draws=N_DRAWS, mc_sigma=SIGMA, mean_sites_kept=round(float(np.mean(same)), 1), min_sites_kept=int(np.min(same)),
    p5_sites_kept=int(np.percentile(same, 5)), sites_selected_in_90pct=int((freq.mc_frequency_pct >= 90).sum()),
    sites_selected_in_50pct=int((freq.mc_frequency_pct >= 50).sum()), topsis_spearman=round(rho, 3), topsis_top20_overlap=top20)])
summary.to_csv(TAB / "04b_summary.csv", index=False)
print(summary.T.to_string(header=False))

# ------------------------------------------------------------------ Figure 8
countries = load_countries()
fig = plt.figure(figsize=(7.2, 5.6))
ax = fig.add_axes([0.0, 0.0, 0.50, 1.0])
base_map(ax, countries)
rr, cc = np.nonzero(count)
order = np.argsort(count[rr, cc])
xs, ys = cell_xy(rr[order], cc[order])
ax.scatter(xs, ys, s=4 + 60 * count[rr, cc][order] / N_DRAWS, color=ORANGE, alpha=0.35, linewidth=0, zorder=3)
sc = ax.scatter(sites.x, sites.y, c=freq.mc_frequency_pct, cmap=SEQ, vmin=0, vmax=100, s=34, edgecolor=INK, linewidth=0.6, zorder=5)
for _, s in sites.loc[sites.site.isin(["S14","S20"])].iterrows():
    ax.annotate(s.site, (s.x, s.y), xytext=(5, 5), textcoords="offset points", fontsize=6.3, color=INK, zorder=6)
scale_bar(ax)
cax = ax.inset_axes([0.05, 0.94, 0.38, 0.018])
cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
cb.set_label("Base centre within 20 km (%)", fontsize=7.5)
cb.ax.tick_params(labelsize=7)
cb.outline.set_visible(False)
ax.legend(handles=[Line2D([], [], marker="o", linestyle="", markersize=6, markerfacecolor=ORANGE, alpha=0.5, markeredgecolor="none",
                          label="Site centres chosen in any draw")], loc="lower right", frameon=True, framealpha=0.9, edgecolor="none", fontsize=7.5)
axb = fig.add_axes([0.62, 0.45, 0.36, 0.49])
srt = freq.sort_values("mc_frequency_pct")
axb.barh(srt.site, srt.mc_frequency_pct, color=[BLUE if v >= 50 else ORANGE for v in srt.mc_frequency_pct], height=0.66)
bar_axes(axb)
axb.set_xlim(0, 100)
axb.tick_params(labelsize=7)
axb.set_xlabel("Share of 300 draws (%)")
axb.set_title("Base centres with a nearby match", loc="left", fontweight="bold")
axw = fig.add_axes([0.72, 0.07, 0.26, 0.24])
o = np.argsort(w0)
axw.hlines(np.arange(n), wt.p5[o] * 100, wt.p95[o] * 100, color="#9a9a9a", linewidth=2.2)
axw.scatter(w0[o] * 100, np.arange(n), color=BLUE, s=16, zorder=3)
axw.set_yticks(np.arange(n))
axw.set_yticklabels(np.array(LABELS)[o], fontsize=7)
bar_axes(axw)
axw.tick_params(labelsize=7)
axw.set_xlabel("Weight (%) and 5–95% interval", fontsize=7.5)
fig.savefig(FIG / "fig8_robustness.png")
plt.close(fig)
print("saved robustness tables and figure 8")
