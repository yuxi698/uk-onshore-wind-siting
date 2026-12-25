"""Test the intersection of feasible land allocations and single-cell redesigns."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.spatial.distance import cdist
from certificate import certify

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'rank_limits'))
from check_rank_limits import data

def screen(root):
    with ZipFile(root/'inputs.zip') as z:
        L=dict(np.load(z.open('outputs/layers.npz')))
        regions=dict(v.split('=') for v in z.read('outputs/tables/02_names.txt').decode().splitlines())
    with ZipFile(root/'reference.zip') as z:
        ref=pd.read_csv(z.open('recommended/portfolio.csv'))
        gsp=pd.read_csv(z.open('final/gsp_check.csv')).query('km_line<=2').reset_index(drop=True)
        layout=pd.read_csv(z.open('evidence/layout.csv'))
        mat=pd.read_csv(z.open('initial/03_ahp_matrix.csv'),index_col=0).to_numpy()
        keys=pd.read_csv(z.open('initial/03_ahp_weights.csv')).key
        official=np.load(z.open('recommended/final_cells.npz'))['cells']
    ii=np.triu_indices(7,1)
    mat.T[ii]=1/mat[ii]
    w=(mat/mat.sum(0)).mean(1)
    s=np.tensordot(w/w.sum(),np.stack([L['s_'+k] for k in keys]),axes=1).astype('float32')
    mask=L['avail'] & L['avail_A'] & L['avail_C']
    zone=L['region'].copy()
    sc=regions['regions'].split('|').index('Scotland')+1
    zone[(zone==sc)&(np.arange(len(zone))[:,None]<530)]=100
    return ref,gsp,layout,official,s,mask,zone,L

def redesign(root,pool,land,ind,core,out):
    ref,gsp,layout,official,s,mask,zone,L=screen(root)
    assert np.array_equal(land[ind],official)
    assert np.array_equal(pool.id.to_numpy()[ind],ref.id)
    assert np.array_equal(pool.station.to_numpy()[ind],ref.station)
    nrows,ncols=mask.shape
    ygrid,xgrid=np.ogrid[-10:11,-10:11]
    disc=(ygrid**2+xgrid**2<=100)
    ann=(1-1.076**-25)/.076
    coords=gsp[['east','north']].to_numpy()
    names=gsp.region_name.to_numpy()
    records=[]
    for site,cells in zip(ref.itertuples(),official):
        # Keep the same search centre, station name, zone and other 19 projects.
        y,x=site.row,site.col
        iy,ix=np.where(disc)
        iy+=y-10
        ix+=x-10
        assert (iy>=0).all() and (iy<nrows).all() and (ix>=0).all() and (ix<ncols).all()
        eligible=mask[iy,ix] & (zone[iy,ix]==zone[y,x]) & (L['nation'][iy,ix]==L['nation'][y,x])
        possible=np.setdiff1d((iy*ncols+ix)[eligible],cells)
        assert not np.isin(possible,official).any()
        assert 'Wales'!=site.nation
        if site.site=='N01':
            local=np.zeros((21,21),bool)
            local[disc]=eligible
            labels,count=label(local)
            assert eligible.sum()==144 and np.bincount(labels.ravel())[1:].max()==100
        used=set()
        machines=layout[layout.site==site.site]
        assert len(machines)==119 and site.n6_250-4>=119
        points=((1229-machines.y//1000)*660+machines.x//1000).to_numpy()
        assert np.isin(points,cells).all()
        yy,xx=np.divmod(cells,ncols)
        # A replacement must touch the remainder. A connected remainder may
        # accept any neighbour, a split remainder needs a bridge touching all parts.
        for old in sorted(core.intersection(cells)):
            a,b=divmod(old,ncols)
            kept=cells[cells!=old]
            current=np.zeros((23,23),bool)
            current[yy-y+11,xx-x+11]=True
            current[a-y+11,b-x+11]=False
            groups,n=label(current)
            aa,bb=np.divmod(possible,ncols)
            local_a,local_b=aa-y+11,bb-x+11
            adjacent=groups[local_a[:,None]+[-1,1,0,0],local_b[:,None]+[0,0,-1,1]]
            ok=np.ones(len(possible),bool)
            for j in range(1,n+1):
                ok &= (adjacent==j).any(axis=1)
            new=possible[ok]
            best=None
            if len(new):
                array=np.sort(np.column_stack((np.tile(kept,(len(new),1)),new)))
                score=s.ravel()[array].mean(1)
                cf=L['cf_B'].ravel()[array].mean(1).astype(float).round(4)
                rr,cc=np.divmod(array,ncols)
                xy=np.column_stack((cc.mean(1)+.5,1229.5-rr.mean(1)))
                lengths=cdist(xy,coords)
                near=lengths.argmin(axis=1)
                km=lengths.min(axis=1)
                value=(cf*4380*.07224-19.95)*ann-848-2.6*km-15.95/1.076**25
                accept=(names[near]==site.station)&(value>0)&(score>=3)
                if accept.any():
                    used.update(new[accept])
                    pick=np.where(accept,value,-np.inf).argmax()
                    best=int(new[pick]),value[pick]
                    test=current.copy()
                    test[best[0]//ncols-y+11,best[0]%ncols-x+11]=True
                    assert test.sum()==100 and label(test)[1]==1
            records.append(dict(site=site.site,row=a,col=b,cell_id=old,score=s[a,b],
                         turbines=int(sum(points==old)),eligible_replacement=best is not None,
                         replacement_cell=best[0] if best else None,
                         new_site_npv_m=best[1] if best else None,
                         fixed_layout=(best is not None and old not in points)))
        if site.site=='N20':
            assert len(used)==2
    frame=pd.DataFrame(records)
    frame['replacement_cell']=frame.replacement_cell.astype('Int64')
    frame.to_csv(out/'cell_tests.csv',index=False,float_format='%.7f')
    summary=frame.groupby('site').agg(shared=('cell_id','size'),
        below_35=('score',lambda x:(x<3.5).sum()), below_30=('score',lambda x:(x<3).sum()),
        replaceable=('eligible_replacement','sum'),retain_turbines=('fixed_layout','sum'))
    summary=summary.reindex(ref.site,fill_value=0)
    assert summary.sum().tolist()==[672,444,34,512,65]
    assert frame.replacement_cell.nunique()==33
    assert summary.loc['N20','replaceable']==86 and summary.loc['N01','replaceable']==0
    assert frame.loc[frame.site=='N20','replacement_cell'].nunique()==2
    print(summary)
    print(summary.sum())
    summary.to_csv(out/'site_summary.csv')

def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    pool,land=data(root)
    use=pool.retained_A.to_numpy()
    pool,land=pool[use].reset_index(drop=True),land[use]
    with ZipFile(root/'reference.zip') as z:
        ids=pd.read_csv(z.open('recommended/portfolio.csv')).id
    ind=pool.reset_index().set_index('id').loc[ids,'index'].to_numpy()
    mandatory=certify(pool,land,ind,pd.read_csv(HERE/'witness.csv'))
    redesign(root,pool,land,ind,mandatory,out)

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--root',type=Path,default=HERE.parent.parent)
    cli.add_argument('--out',type=Path,default=HERE/'results')
    args=cli.parse_args()
    run(args.root,args.out)
