"""Test the area implied by a cell score floor under UK grid adjacency and 10 km discs."""
from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.signal import fftconvolve
from scipy.spatial.distance import pdist

HERE = Path(__file__).resolve().parent
DY, DX = np.ogrid[-10:11, -10:11]
DISC = DX**2 + DY**2 <= 100
COUNTRY = {1:"England", 2:"Northern Ireland", 3:"Scotland", 4:"Wales"}


def score(root):
    with ZipFile(root / 'reference.zip') as z:
        matrix = pd.read_csv(z.open('initial/03_ahp_matrix.csv'), index_col=0).to_numpy()
        factors = list(pd.read_csv(z.open('initial/03_ahp_weights.csv')).key)
        old = pd.read_csv(z.open('final/original.csv'))
        with np.load(BytesIO(z.read('recommended/final_cells.npz'))) as src:
            sites, selected = src['site'], src['cells']
    # Restore exact reciprocals using the integer upper triangle as in stage 03.
    a = np.triu(matrix) + np.tril(1 / matrix.T, -1)
    weights = (a / a.sum(axis=0)).mean(axis=1)
    with ZipFile(root / 'inputs.zip') as z, np.load(BytesIO(z.read('outputs/layers.npz'))) as src:
        covars = np.stack([src['s_' + name] for name in factors])
        raw = np.tensordot(weights / weights.sum(), covars, axes=1).astype('float32')
        s = np.where(src['avail'], raw, np.nan)
        land, nations = src['land'], src['nation']
    assert s.shape == (1230, 660) and np.isfinite(s).sum() == 35598
    assert (s >= 3.5).sum() == 4697 and (s >= 4).sum() == 654
    assert (s.ravel()[selected] >= 3.5).sum() == 874
    return s, land, nations, old, sites, selected


def check(root, out):
    s, land, nations, old, sites, selected = score(root)
    out.mkdir(parents=True, exist_ok=True)
    summary, positions, details, shapes = [], [], [], []
    for threshold in [3.25, 3.50, 3.75, 4.00]:
        mask = s >= threshold
        patches, n = label(mask)  # four neighbours, edges only
        sizes = np.bincount(patches.ravel())[1:]
        # Optimistic bound, allowing corner contact or ignoring connectivity.
        diagonal, m = label(mask, np.ones((3,3), dtype=bool))
        diag_sizes = np.bincount(diagonal.ravel())[1:]
        summary.append(dict(cell_min=threshold, km2=int(mask.sum()),
                            area_bound=int(mask.sum()//100), edge_patches=n,
                            edge_largest=int(sizes.max()), edge_patches_ge100=int(sum(sizes>=100)),
                            edge_bound=int(sum(sizes//100)), corner_bound=int(sum(diag_sizes//100))))
        if threshold != 3.50:
            continue
        assert n == 1259 and sorted(sizes[sizes>=100]) == [104,114,127,137]
        # Round away FFT roundoff and visit every UK land centre with sufficient high-scoring area.
        centres = land & (np.rint(fftconvolve(mask, DISC, mode='same')) >= 100)
        pad = np.pad(patches, 10)
        for r,c in zip(*np.where(centres)):
            piece = pad[r:r+21,c:c+21]
            groups,count = label((piece>0) & DISC)
            group_sizes = np.bincount(groups.ravel())[1:]
            for j in np.flatnonzero(group_sizes>=100):
                membership = np.unique(piece[groups==j+1])
                assert len(membership) == 1
                positions.append(dict(patch=int(membership[0]), row=r, col=c, easting_m=1000*c+500,
                                      northing_m=1229500-1000*r, in_disc_km2=int(group_sizes[j])))
        choices = pd.DataFrame(positions)
        assert set(choices.patch) == set(np.where(sizes>=100)[0]+1)
        for p in sorted(choices.patch.unique()):
            local = choices[choices.patch==p]
            best = local.sort_values(['in_disc_km2','row','col'],ascending=[False,True,True]).iloc[0]
            # Map to the initial C identifiers only for orientation.
            distances = np.hypot(old.row-best.row, old.col-best.col)
            nearest = old.loc[distances.idxmin()]
            region = np.unique(nations[patches==p])
            assert len(region)==1
            cells = np.argwhere(patches==p)
            for y,x in cells:
                shapes.append(dict(patch=p, easting_m=1000*x+500, northing_m=1229500-1000*y))
            shared = (patches.ravel()[selected]==p).sum(axis=1)
            details.append(dict(patch=p, country=COUNTRY[int(region[0])], area_km2=int(sizes[p-1]),
                    max_contiguous_in_disc_km2=best.in_disc_km2, qualifying_centres=len(local),
                    best_centre_easting_m=best.easting_m, best_centre_northing_m=best.northing_m,
                    nearest_C=nearest.site, nearest_C_area=nearest.area, distance_to_C_km=distances.min(),
                    overlap_N=' '.join(f'{name}({amount})' for name,amount in zip(sites,shared) if amount>0)))
        exact = pd.DataFrame(details)
        separation = pdist(exact[['best_centre_easting_m','best_centre_northing_m']]).min()/1000
        assert separation > 20 and len(exact)==summary[-1]['edge_bound']
        print('Land centres with 100 high-scoring cells within 10 km', int(centres.sum()))
        print('Centres with connected cells', len(choices.drop_duplicates(['row','col'])))
        print('Minimum separation between representative centres in km',separation)
        print(exact.to_string(index=False))
    for name, rows in [('bounds',summary),('patches',details),('centres',positions),('cells',shapes)]:
        pd.DataFrame(rows).to_csv(out/f'{name}.csv', index=False, float_format='%.5f')
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == '__main__':
    ap = ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=HERE.parent.parent, help='Repository root')
    ap.add_argument('--out', type=Path, default=HERE/'results')
    args = ap.parse_args()
    check(args.root, args.out)
