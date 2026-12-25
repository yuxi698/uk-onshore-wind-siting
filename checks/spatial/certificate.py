"""Independent certificate of the exact mandatory cell count in the retained AHP catalogue.

The lower bound uses elementary counting and complete enumeration of the
Yorkshire four-site sets. The upper bound checks actual feasible portfolios.
The calculations use integer coordinates. No optimisation library is needed.
"""
from itertools import product
import numpy as np
import pandas as pd


def certify(pool,cells,ind,proof):
    """Return the universal footprint intersection as a set of flattened grid cells."""
    # The portfolio and the eight witness portfolios are checked against the
    # full catalogue rules. The pool has already passed the per-variant GIS screens.
    assert len(pool)==len(cells)==8895 and pool.id.is_unique
    assert pool.index.equals(pd.RangeIndex(len(pool)))
    assert pool.retained_A.all() and pool.node_npv.min()>0
    assert (np.diff(np.sort(cells,axis=1),axis=1)>0).all() and cells.shape[1]==100
    rc=pool[['row','col']].to_numpy(dtype=np.int64)
    def distant(u):
        pts=rc[u]
        return ((pts[:,None,:]-pts[None,:,:])**2).sum(2)>400
    def check(u):
        assert len(u)==20 and len(set(u))==20
        assert pool.zone.iloc[u].value_counts().max()<=6
        assert pool.station.iloc[u].value_counts().max()<=2
        assert distant(u)[np.triu_indices(20,1)].all()
        covered=set(cells[u].ravel())
        assert len(covered)==2000
        return covered
    upper = check(ind)
    key = pool.reset_index().set_index('id')['index'].to_dict()
    intersection=[check([key[i] for i in row]) for row in proof.to_numpy()]
    upper=set.intersection(*intersection)
    # Each zone cannot exceed the sum of its per-station upper bounds, capped
    # at six. If these sum to 20, all seven zones must hit their own bounds.
    lo=set()
    caps={}
    for zone,group in pool.groupby('zone'):
        by_station={}
        for station,entries in group.groupby('station'):
            u=entries.drop_duplicates(['row','col']).index.to_numpy()
            by_station[station]=2 if distant(u).any() else 1
        caps[zone]=min(6,sum(by_station.values()))
        if sum(by_station.values())<=6:
            # Every GSP in this zone must reach the indicated bound.
            for station,entries in group.groupby('station'):
                if by_station[station]==1:
                    common=set.intersection(*(set(cells[j]) for j in entries.index))
                    assert common.isdisjoint(lo)
                    lo.update(common)
    assert sum(caps.values())==20 and len(lo)==423
    # The remaining lower bound comes entirely from two Yorkshire GSPs.
    york='Yorkshire and The Humber'
    yt=pool[pool.zone==york]
    assert caps[york]==4 and set(yt.station)=={'Creyke Beck','Osbaldwick'}
    sets=[]
    for _,part in yt.groupby('station'):
        groups=list(part.groupby(['row','col']).groups.values())
        u=np.array([vals[0] for vals in groups])
        i,j=np.where(np.triu(distant(u),k=1))
        sets.append([(groups[x],groups[y]) for x,y in zip(i,j)])
    # Cross-station distances depend on centres, so keep all footprint
    # variants in a centre-station class until after spacing is checked.
    A,B=sets
    a=np.array([[x[0],y[0]] for x,y in A]);b=np.array([[x[0],y[0]] for x,y in B])
    mask=distant(np.arange(len(pool))[pool.zone.to_numpy()==york])
    local=np.full(len(pool),-1,dtype=int);local[yt.index]=np.arange(len(yt))
    a,b=local[a],local[b]
    count,variants=0,0
    forced=set(cells[ind[pool.zone.iloc[ind].to_numpy()==york]].ravel())
    other=ind[pool.zone.iloc[ind].to_numpy()!=york]
    for i,(x,y) in enumerate(b):
        compatible=mask[x]&mask[y]
        for j in np.flatnonzero(compatible[a[:,0]]&compatible[a[:,1]]):
            count+=1
            for four in product(*A[j],*B[i]):
                variants+=1
                check(np.r_[other,list(four)])
                forced.intersection_update(cells[list(four)].ravel())
    print('Yorkshire centre pairs per station',len(A),len(B))
    print('Feasible centre sets and variants',count,variants)
    print('Singleton core and Yorkshire core',len(lo),len(forced))
    assert count==11 and variants==432 and len(forced)==249
    assert lo.isdisjoint(forced)
    lo.update(forced)
    assert lo==upper and len(lo)==672
    print('Verified',len(lo),'mandatory cells in 20-project allocations')
    return lo


