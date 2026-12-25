"""Recover the entire feasible-count staircase from the shared quota of 7,281."""
from pathlib import Path
from zipfile import ZipFile
import argparse
import numpy as np
import pandas as pd
from check_rank_limits import compatible, data, ordered, verify, bounds, quartets


def first_triple(y):
    """Each allowed three-project group has two sites assigned to one station."""
    best = np.inf
    count = 0
    for name in ('Creyke Beck', 'Osbaldwick'):
        a, b = y[y.station == name], y[y.station != name]
        i, j = np.where(np.triu(compatible(a, a), 1))
        cross = compatible(a, b)
        h, k = np.where(cross[i] & cross[j])
        ia, ib, ic = a.iloc[i[h]], a.iloc[j[h]], b.iloc[k]
        entry = np.maximum.reduce([ia.quota.to_numpy(), ib.quota.to_numpy(), ic.quota.to_numpy()])
        count += int((entry <= 7281).sum())
        if len(entry) and entry.min() < best:
            ix = entry.argmin()
            best = int(entry[ix])
            ids = [int(t.id.iloc[ix]) for t in (ia, ib, ic)]
    return count, best, ids


def main(root, dest):
    dest.mkdir(exist_ok=True, parents=True)
    pool, cells = data(root)
    assert int((pool.ahp >= 3.25).sum()) == 7281
    _, caps = bounds(pool)
    assert caps.sum() - caps.loc['East (England)'] - caps.loc['Yorkshire and The Humber'] == 15
    _, fours = quartets(pool)
    rows, steps, witnesses = [], [], []
    for method, target in [('ahp', 17), ('topsis', 19)]:
        national = ordered(pool, method)
        east = national.loc[national.zone == 'East (England)']
        assert east.station.nunique() == 1 and east.station.iloc[0] == 'Walpole (_A)'
        k = int(east.quota.min())
        y = national.query('zone=="Yorkshire and The Humber"').drop_duplicates(['row','col','station'])
        triples, first, group = first_triple(y)
        four = int(fours[method+'_k'].min())
        with ZipFile(root/'reference.zip') as z:
            ref = pd.read_csv(z.open(f'comparison/strict_{method}.csv'))
        witness = verify(pool, ref.id, cells, target)
        assert national[national.id.isin(ref.id)].quota.max() <= 7281
        n_y = int((witness.zone == 'Yorkshire and The Humber').sum())
        n_e = int((witness.zone == 'East (England)').sum())
        assert n_e == int(k <= 7281) and n_y == 2 + int(triples > 0)
        rows.append(dict(method=method, quota=7281, walpole_first=k,
                         east_count=n_e, yorkshire_choices=int((y.quota<=7281).sum()),
                         yorkshire_triples=triples, triple_first=first, yorkshire_count=n_y, total=target))
        # Upper bounds for the other five zones are already met by both strict allocations.
        other = witness[~witness.zone.isin(['East (England)', 'Yorkshire and The Humber'])]
        assert len(other) == 15
        pair = witness[witness.zone == 'Yorkshire and The Humber'].id.tolist()
        for q in sorted({7281, k, first, four}):
            if q < 7281:
                continue
            if q == four:
                # The main script supplies and checks the full twenty-site witnesses.
                n = 20
            else:
                n = 15 + (k <= q) + 2 + (first <= q)
                ids = other.id.tolist() + (group if first <= q else pair)
                if k <= q:
                    ids.append(east.id.iloc[0])
                selected = verify(pool, ids, cells, n).merge(national[['id','quota']], on='id')
                assert selected.quota.max() <= q
                witnesses.append(selected.assign(method=method, first_quota=q))
            steps.append(dict(method=method, quota=q, count=n))
    assert [r['yorkshire_triples'] for r in rows] == [0,512]
    df = pd.DataFrame(rows)
    df.to_csv(dest/'strict.csv', index=False)
    pd.DataFrame(steps).to_csv(dest/'steps.csv', index=False)
    pd.concat(witnesses).to_csv(dest/'step_witnesses.csv', index=False)
    print(df.to_string(index=False))
    print(pd.DataFrame(steps).to_string(index=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'results')
    args = parser.parse_args()
    main(args.root, args.out)
