"""Reconstruct the profitable ranking pool from archived GIS outputs without a full run."""
from zipfile import ZipFile
from pathlib import Path
import heapq
import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.signal import fftconvolve
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist
import argparse

D = np.arange(-10,11)**2
DISK = (D[:,None]+D[None,:])<=100

def grow(field):
    lab, n = label(np.isfinite(field) & DISK)
    allowed = np.bincount(lab.ravel()) >= 100
    allowed[0] = False
    yes = allowed[lab]
    i, j = np.unravel_index(np.where(yes,field,-np.inf).argmax(), field.shape)
    queue, used = [(-field[i,j],i,j)], np.zeros_like(yes)
    k = 0
    while k < 100:
        _, i, j = heapq.heappop(queue)
        if used[i,j]:continue
        used[i,j] = True
        k += 1
        for u,v in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=u<=20 and 0<=v<=20 and yes[u,v] and not used[u,v]:
                heapq.heappush(queue, (-field[u,v],u,v))
    return np.where(used)

def data(root):
    with ZipFile(root/'inputs.zip') as z:
        names=dict(v.split('=') for v in z.read('outputs/tables/02_names.txt').decode().splitlines())
        L = dict(np.load(z.open('outputs/layers.npz')))
    reg=names['regions'].split('|')
    region = L['region'].copy()
    sc=reg.index('Scotland')+1
    region[(region==sc)&(np.arange(len(region))[:,None]<530)]=100
    regions = dict(enumerate(reg,1))
    regions[sc],regions[100]='Scotland (south)','Scotland (north)'
    with ZipFile(root/'reference.zip') as z:
        def read(n):return pd.read_csv(z.open(n+'.csv'))
        gsp=read('final/gsp_check').query('km_line<=2').reset_index(drop=True)
        pool=read('comparison/rankings')
        assert len(pool)==8951 and pool.id.is_unique
        mat=read('initial/03_ahp_matrix').iloc[:,1:].to_numpy()
        keys=read('initial/03_ahp_weights').key
        ref=read('recommended/portfolio')
    m=np.triu_indices(7,1)
    mat.T[m]=1/mat[m]
    w=(mat/mat.sum(0)).mean(1)
    score=np.tensordot(w/w.sum(),np.stack([L['s_'+k] for k in keys]),axes=1).astype('f')
    score[~L['avail']]=np.nan
    avail=np.pad(L['avail'],10)
    candidates=(fftconvolve(L['avail'].astype('f'),DISK.astype('f'),mode='same')>=99.5)&L['land']
    centers=[]
    for y,x in zip(*np.where(candidates)):
        lab,n=label(avail[y:y+21,x:x+21] & DISK)
        if (np.bincount(lab.ravel())[1:]>=100).any():centers.append((y,x))
    assert len(centers)==10989 and candidates.sum()==31627
    ids=pool.id.to_numpy()
    fields=[np.pad(np.where(L['avail'],(1-a)*score+a*L['s_wind'],np.nan),10,constant_values=np.nan)
            for a in (0.,.5,1.)]
    y,x=np.asarray(centers)[ids%len(centers)].T
    cells=[]
    for i,row,col in zip(ids,y,x):
        rr,cc=grow(fields[i//len(centers)][row:row+21,col:col+21])
        cells.append(np.ravel_multi_index((rr+row-10,cc+col-10),score.shape))
    cells=np.asarray(cells)
    assert np.max(abs(score.ravel()[cells].mean(axis=1)-pool.ahp))<1e-6
    assert (L['avail_A'].ravel()[cells] & L['avail_C'].ravel()[cells]).all()
    rr,cc=np.unravel_index(cells,score.shape)
    pool['row'],pool['col']=y,x
    pool['east'],pool['north']=cc.mean(1)+.5,1229.5-rr.mean(1)
    pool['zone']=[regions[k] for k in region[y,x]]
    for codes in (region,L['nation']):
        assert (codes.ravel()[cells]==codes[y,x,None]).all()
    assert (pool['zone']!='Northern Ireland').all()
    exposure=pd.read_csv(root/'exposure.csv').set_index('id')
    assert exposure.loc[ids,'n6_250'].min()>=119
    pool['cf']=L['cf_B'].ravel()[cells].mean(1).astype(float).round(4)
    distance,idx=cKDTree(gsp[['east','north']]).query(pool[['east','north']])
    pool['station']=gsp.region_name.to_numpy()[idx]
    cf=pool['cf']
    pool['node_npv']=(cf*4380*.07224-19.95)*(1-1.076**-25)/.076-848-2.6*distance-15.95/1.076**25
    assert pool.node_npv.min()>0
    assert pool.zone.ne('Wales').all()
    chosen=pool.set_index('id').loc[ref.id].reset_index(drop=False)
    for col in ['zone','station','row','col']:assert (chosen[col]==ref[col]).all()
    assert np.allclose(chosen.node_npv,ref.node_npv,atol=1e-5)
    return pool,cells

def ordered(pool, method):
    """A one-based quota position. Equal scores are ordered by catalogue ID."""
    p=pool.sort_values([method,'id'],ascending=[False,True]).reset_index(drop=True)
    p['quota']=np.arange(1,len(p)+1)
    return p

def verify(s, ids, cells, size, spacing=20):
    x=s.set_index('id').loc[ids]
    assert len(x)==size and x.index.is_unique
    assert x.station.value_counts().max()<=2 and x.zone.value_counts().max()<=6
    assert pdist(x[['row','col']]).min()>spacing and x.node_npv.min()>0
    loc=pd.Series(np.arange(len(s)),index=s.id)
    assert len(np.unique(cells[loc.loc[ids].values]))==100*size
    return x.reset_index()

def bounds(s):
    """Within each zone a station can take one if all its centres conflict, otherwise at most two."""
    groups=[]
    for (zone,station),x in s.groupby(['zone','station']):
        xy=x[['row','col']].drop_duplicates().to_numpy()
        d=pdist(xy).max(initial=0)
        groups.append([zone,station,len(x),len(xy),d,1 if d<=20 else 2])
    g=pd.DataFrame(groups,columns=['zone','station','variants','centres','diameter_km','station_bound'])
    b=g.groupby('zone').station_bound.sum().clip(upper=6)
    # Cross-zone conflicts can tighten an upper bound. The published solution
    # attains every bound, so the caps below are all jointly tight.
    assert b.sum()==20 and (b==s[s.proposed].groupby('zone').size()).all()
    return g,b

def compatible(x,y):
    return cdist(x[['row','col']],y[['row','col']],'sqeuclidean')>400

def quartets(pool):
    """Enumerate every legal pair for each Yorkshire station and test all cross-pairs."""
    zone=pool[pool.zone=='Yorkshire and The Humber']
    points=zone[['row','col','station']].drop_duplicates().sort_values(['station','row','col'])
    points=points.reset_index(drop=True)
    assert len(zone)==2076 and len(points)==739
    for method in ('ahp','topsis'):
        # Use national quota positions rather than a Yorkshire-only ranking.
        r=ordered(pool,method).drop_duplicates(['row','col','station','zone'])
        r=r[r.zone=='Yorkshire and The Humber']
        cols=['row','col','station','quota','id']
        points=points.merge(r[cols],on=cols[:3],validate='one_to_one',sort=False)
        points.rename(columns={'quota':method+'_k','id':method+'_id'},inplace=True)
    o=points[points.station=='Osbaldwick']
    c=points[points.station=='Creyke Beck']
    a,b=np.where(np.triu(compatible(o,o),k=1))
    i,j=np.where(np.triu(compatible(c,c),k=1))
    assert (len(a),len(i))==(645,25254)
    can=compatible(o,c)
    groups=[]
    for u,v in zip(a,b):
        ok=can[u]&can[v]
        keep=ok[i]&ok[j]
        for h,k in zip(i[keep],j[keep]):
            groups.append([o.index[u],o.index[v],c.index[h],c.index[k]])
    assert len(groups)==11 and len(np.unique(groups))==16
    rows=[]
    for ix in groups:
        z=points.loc[ix]
        rows.append(dict(zip(['o1','o2','c1','c2'],ix),ahp_k=z.ahp_k.max(),
                         topsis_k=z.topsis_k.max(),min_sq_km=pdist(z[['row','col']],'sqeuclidean').min()))
    q=pd.DataFrame(rows)
    assert q.min_sq_km.value_counts().to_dict()=={405.:8,401.:3}
    return points,q

def main(root,dest):
    dest.mkdir(exist_ok=True,parents=True)
    pool,cells=data(root)
    verify(pool,pool.loc[pool.proposed,'id'],cells,20)
    detail,b=bounds(pool)
    print(b)
    points,q=quartets(pool)
    with ZipFile(root/'reference.zip') as z:
        strict=pd.read_csv(z.open('comparison/strict_topsis.csv'))
    subset=verify(pool,strict.id,cells,19,20.125)
    assert subset.ahp.min()>3 and q.min_sq_km.max()<20.125**2
    for name,df in [('station_bounds',detail),('yorkshire',points),('quartets',q)]:
        df.to_csv(dest/(name+'.csv'),index_label='key')
    cutoffs=[]
    for method,expected in [('ahp',8509),('topsis',8716)]:
        p=ordered(pool,method)
        k=int(q[method+'_k'].min())
        assert k==expected
        # A quartet attaining the regional lower bound, the first qualifying
        # Harker and Walpole variants, and the remaining 14 proposed sites.
        idx=q.loc[q[method+'_k'].idxmin(),['o1','o2','c1','c2']].astype(int).to_list()
        pair=points.loc[idx,method+'_id'].tolist()
        area=p.station.isin(['Harker','Walpole (_A)'])
        other=p.proposed & ~area & p.zone.ne('Yorkshire and The Humber')
        ids=pair+p.loc[area].drop_duplicates('station').id.tolist()+p.loc[other,'id'].tolist()
        witness=verify(pool,ids,cells,20).merge(p[['id','quota']],on='id')
        assert witness.quota.max()==k
        witness.to_csv(dest/(method+'_witness.csv'),index=False)
        # A 19-project witness survives removal of the last admitted variant.
        assert (witness.quota<k).sum()==19
        assert p.iloc[k-2][method]>p.iloc[k-1][method]>p.iloc[k][method]
        cutoffs.append(dict(method=method,quota=k,fraction=k/len(p),score=p.iloc[k-1][method],
                            id=p.iloc[k-1].id,before=19,after=20))
        if method=='topsis':
            assert p.loc[p.id.isin(strict.id),'quota'].max()<=7281
    pd.DataFrame(cutoffs).to_csv(dest/'thresholds.csv',index=False)
    print(pd.DataFrame(cutoffs))
    print('All checks passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path.cwd())
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    main(args.root,args.out)
