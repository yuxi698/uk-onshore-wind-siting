"""Plot Figure 6C using the published footprints and the removal table."""
from pathlib import Path
from zipfile import ZipFile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
with ZipFile(here.parent.parent/'reference.zip') as z:
    sites = pd.read_csv(z.open('recommended/portfolio.csv'))
    cells = np.load(z.open('recommended/final_cells.npz'))['cells']
tests = pd.read_csv(here/'results/cell_tests.csv').set_index('cell_id')
assert len(tests) == 672 and tests.index.is_unique
colours = ['#f3f7fa', '#b5cadb', '#007573', '#c73d0d']
labels = ['Other cells', 'One-cell swap possible', 'No swap found']
fig, axes = plt.subplots(2, 10, figsize=(13, 3.65))
for site, ids, ax in zip(sites.itertuples(), cells, axes.flat):
    land = np.zeros((21,21), dtype=int)
    row, col = np.divmod(ids, 660)
    flags = tests.eligible_replacement.reindex(ids)
    land[row - site.row + 10, col - site.col + 10] = flags.map({True:2,False:3}).fillna(1).to_numpy()
    assert np.count_nonzero(land) == 100
    ax.imshow(land, origin='upper', interpolation='nearest', cmap=ListedColormap(colours), vmin=0, vmax=3)
    ax.set_axis_off()
    ax.text(.5, -.04, site.site, ha='center', va='top', weight='bold', transform=ax.transAxes)
fig.subplots_adjust(left=.015, right=.985, top=.84, bottom=.13, wspace=.07, hspace=.33)
fig.text(.019,.922,'Land shared by all feasible catalogue portfolios', weight='bold', fontsize=12)
fig.legend([Patch(color=c) for c in colours[1:]], labels, loc='upper right', bbox_to_anchor=(.99,.992), ncol=3, frameon=False)
fig.text(.02,.02,'Each square is 1 km². North is up. Each test removes one cell independently. Contains Ordnance Survey data © Crown copyright and database right 2026.', fontsize=8)
fig.savefig(here/'results/figure_6c.pdf')
