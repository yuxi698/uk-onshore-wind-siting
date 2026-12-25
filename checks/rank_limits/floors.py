"""Find where a suitability floor starts to cost money or capacity.

Rebuild the profitable pool from the archive, then solve the twenty-site allocation at each
mean AHP floor. If twenty projects cannot fit, report the largest feasible number instead.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from check_rank_limits import data, verify


def allocate(pool, need=20):
    """Maximise NPV for exactly `need` projects, or the project count when that is infeasible."""
    t = pool.sort_values(['node_npv', 'id'], ascending=[False, True])
    t = t.drop_duplicates(['row', 'col', 'station', 'zone']).reset_index(drop=True)
    xy, n = t[['row', 'col']].to_numpy(), len(t)
    tree = cKDTree(xy)
    groups = [(np.arange(n), need)]
    groups += [(i, 6) for i in t.groupby('zone').indices.values()]
    groups += [(i, 2) for i in t.groupby('station').indices.values()]
    # Tiles too small for two centres tighten the first relaxation.
    for a in (0, 7):
        for b in (0, 7):
            groups += [(i, 1) for i in t.groupby([(t.row+a)//14, (t.col+b)//14]).indices.values() if len(i) > 1]
    for count in (False, True):
        cost = -np.ones(n) if count else -t.node_npv.to_numpy()
        while True:
            rows = np.repeat(np.arange(len(groups)), [len(i) for i, _ in groups])
            cols = np.concatenate([i for i, _ in groups])
            m = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(groups), n)).tocsc()
            lower = np.zeros(len(groups))
            lower[0] = 0 if count else need
            res = milp(cost, integrality=np.ones(n), bounds=Bounds(0, 1),
                       constraints=LinearConstraint(m, lower, [b for _, b in groups]),
                       options={'mip_rel_gap': 1e-8})
            if res.status == 2:
                break
            assert res.success, res.message
            pick = np.flatnonzero(res.x > .5)
            clash = np.argwhere(np.triu(squareform(pdist(xy[pick])) <= 20, 1))
            if not len(clash):
                return t.loc[pick], not count
            # Any two centres within 10 km of a common midpoint conflict.
            for i, j in pick[clash]:
                groups.append((np.array(tree.query_ball_point((xy[i]+xy[j])/2, 10+1e-8)), 1))


def main(root, dest):
    pool, cells = data(root)
    base = set(pool.loc[pool.proposed, 'id'])
    rows = []
    for floor in (0, 3, 3.05, 3.09, 3.10, 3.11, 3.12, 3.15, 3.20, 3.25):
        y, full = allocate(pool[pool.ahp >= floor])
        verify(pool, y.id, cells, len(y))
        rows.append(dict(floor=floor, variants=int((pool.ahp >= floor).sum()), projects=len(y),
                         capacity_gw=len(y)/2, npv_m=round(y.node_npv.sum(), 3) if full else None,
                         lowest_score=round(y.ahp.min(), 4), same_sites=set(y.id) == base))
    out = pd.DataFrame(rows)
    assert out.projects.tolist() == [20]*6 + [19, 19, 18, 17]
    assert out.same_sites.tolist() == [True]*4 + [False]*6
    dest.mkdir(exist_ok=True, parents=True)
    out.to_csv(dest/'floors.csv', index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results')
    args = parser.parse_args()
    main(args.root, args.out)
