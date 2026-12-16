"""Rebuild quantitative checks, the 20 footprint panels and the 1 km-scale siting diagnostics.
For a complete audit run after 04b and 05. Use --spatial during preparation for the spatial subset."""
import sys
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from scipy.spatial.distance import cdist, pdist
from scipy.optimize import linear_sum_assignment
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Circle
from config import OUT, TAB, FIG
from style import plt, setup_style, INK, BLUE, ORANGE
from siting import DISK, NATIONS, NEED, ZONE, ZONE_NAMES
setup_style()
L=dict(np.load(OUT/'layers.npz'))
S=np.load(OUT/'suitability.npz')['s0']
M=np.load(OUT/'site_footprints.npz')['masks']
print('Unique cells',M.any(0).sum(),'shared cells',(M.sum(0)>1).sum())
assert M.shape[0]==20 and (M.sum((1,2))==NEED).all() and M.any(0).sum()==2000
assert np.isfinite(S[M.any(0)]).all() and np.array_equal(L['avail'],np.isfinite(S))
rows=[]
for i,name in enumerate(NATIONS,1):
    m=(L['nation']==i)&L['avail']
    high=m&(S>=3.5)
    rows.append(dict(nation=name,eligible=m.sum(),high=high.sum(),top=(high&(S>=4)).sum(),share_high=high.sum()/m.sum()*100,
        index=S[m].mean(),cf_pct=L['cf'][m].mean()*100,grid_km=L['d_grid'][m].mean(),slope_degrees=L['slope'][m].mean(),
        **{k:L['s_'+k][m].mean() for k in ['wind','grid','people','slope','landscape','landcover','road']}))
summary=pd.DataFrame(rows).round(3)
summary.to_csv(TAB/'06_nations.csv',index=False)
print(summary.to_string(index=False))
# Current distribution of generating assets (the same technology filters as 01).
r=pd.read_csv(OUT.parent/'datasets/downloaded/repd_q3_2026.csv', encoding='cp1252',low_memory=False)
r.columns=r.columns.str.strip()
r=r.loc[r['Development Status (short)']=='Operational'].copy()
r['mw']=pd.to_numeric(r['Installed Capacity (MWelec)'].astype(str).str.replace(',',''), errors='coerce')
r['Country']=r.Country.str.strip()
r=r[~r['Technology Type'].isin(['Wind Offshore','Battery','Tidal Stream','Shoreline Wave','Tidal Lagoon','Pumped Storage Hydroelectricity',
                               'Hydrogen','Liquid Air Energy Storage','Compressed Air Energy Storage','Flywheels','Fuel Cell (Hydrogen)'])]
by=r.pivot_table(index='Country',columns='Technology Type',values='mw',aggfunc='sum',fill_value=0)
by['Total']=by.sum(axis=1)
by.to_csv(TAB/'06_existing_by_nation_mw.csv')
print(by[['Wind Onshore','Solar Photovoltaics','Total']])
print(r.loc[r['Site Name'].str.contains('Whitelee',na=False)&r['Technology Type'].eq('Wind Onshore'),['Site Name','mw']])
d=pd.read_csv(TAB/'04_sites.csv')
assert pdist(d[['row','col']].to_numpy()).min()>=20
print('spacing km (search centres, centroids)',pdist(d[['row','col']]).min(),pdist(d[['x','y']]).min()/1000)
buf=fftconvolve(np.isfinite(S).astype('f'),DISK,mode='same').round().astype(int)
fig,axes=plt.subplots(4,5,figsize=(8,7.6))
fig.subplots_adjust(top=.945,bottom=.085,left=.02,right=.985,hspace=.39,wspace=.11)
results=[]
for (_,v),m,ax in zip(d.iterrows(),M,axes.flat):
    y,x=v.row,v.col
    box=np.s_[y-11:y+12,x-11:x+12]
    mm=m[box]
    assert mm.sum()==100 and (mm[1:-1,1:-1]*DISK).sum()==100
    comp,n=ndi.label(mm)
    c8,k=ndi.label(mm,np.ones((3,3)))
    biggest=np.bincount(comp.ravel())[1:].max()
    candidates=int(buf[y,x])
    local=np.isfinite(S[box][1:-1,1:-1]) & (DISK>0)
    whole,num=ndi.label(local)
    maxeligible=int(np.bincount(whole.ravel())[1:].max())
    results.append(dict(site=v.site,eligible=candidates,largest_eligible4=maxeligible,above35=int((S[m]>=3.5).sum()),parts4=n,largest4=biggest,parts8=k,
        largest8=np.bincount(c8.ravel())[1:].max(),cells_in_centre_zone=int((ZONE[m]==ZONE[y,x]).sum()),
        min_score=float(S[m].min()),residents_in_cells=float(L['pop'][m].sum())))
    a=np.where(L['land'][box],1,0)
    a[np.isfinite(S[box])]=2
    a[mm]=3
    ax.imshow(a,interpolation='nearest',cmap=ListedColormap(['#dbedf6','#f1eee7','#b3d3ec','#145d98']),vmin=0,vmax=3)
    ax.add_patch(Circle((11,11),10,fill=False,lw=.65,color='#434d53'))
    ax.plot(11,11,marker='+',color='#e65b19',ms=6,mew=1.3)
    ax.set_title(f'{v.site}    {biggest} km²',loc='left',fontsize=9,weight='bold')
    ax.axis('off')
fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(['#145d98','#b3d3ec','#f1eee7','#dbedf6'],['Selected cell','Other eligible cell','Excluded land','Sea'])],
    loc='lower center',ncol=4,frameon=False,bbox_to_anchor=(.5,.01))
fig.savefig(FIG/'figB1_footprints.png')
plt.close(fig)
a=pd.DataFrame(results).round(3)
a.to_csv(TAB/'06_footprints.csv',index=False)
print(a.to_string(index=False))
print("Circles with at least 100 connected eligible cells:",d.site[a.largest_eligible4>=100].tolist())
print("Centroid grid distance",d.grid_km.mean())
print("Cells in footprint by zone, S13",[(ZONE_NAMES[int(z)],int((ZONE[M[12]]==z).sum())) for z in np.unique(ZONE[M[12]])])
q=np.load(OUT/"site_footprints.npz")["quality"]
print("Best centre quality in each nation",dict(zip(NATIONS,[float(np.nanmax(q[L["nation"]==i])) for i in range(1,5)])))
print('Median and range, largest connected component',a.largest4.median(),a.largest4.min(),a.largest4.max())
print('Mean CF of sets')
for ids in [[1,3,4,6],[2,7,14,16],[5,8,10,20],[9,12,13,17,19],[11,15,18]]:
    g=d.iloc[np.array(ids)-1]
    print(ids, g.capacity_factor.mean(),g.grid_km.mean(),g.grid_kv.tolist(),g.slope_deg.mean())
# Change only the Scottish cap and compare exact search centres, as IDs are ranks within portfolios.
f=pd.read_csv(TAB/'04_frontier_sites.csv').query('scot_max==8')
detail=d.merge(f,on=['row','col'],how='outer',indicator=True,suffixes=('_base','_front'))
print('Scotland-only cap vs base: unmatched',detail.loc[detail._merge!='both',['site_base','area_base','site_front','area_front','_merge']].to_string(index=False))
detail.to_csv(TAB/'06_cap_comparison.csv',index=False)
if '--spatial' in sys.argv: sys.exit(0)
mc=pd.read_csv(TAB/'04b_mc_centres.csv')
assert len(mc)==6000
matches=[]
for draw,g in mc.groupby('draw'):
    ds=cdist(d[['row','col']],g[['row','col']])
    row={'draw':draw}
    for radius in [0,5,10,20]:
        row[f'near_{radius}']=int((ds.min(1)<=radius).sum())
        ii,jj=linear_sum_assignment(np.where(ds<=radius,ds,1e5))
        row[f'unique_{radius}']=int((ds[ii,jj]<=radius).sum())
    matches.append(row)
matches=pd.DataFrame(matches)
matches.to_csv(TAB/'06_matching.csv',index=False)
print('Mean centres',matches.mean())
fin=pd.read_csv(TAB/'05_finance_sites.csv')
annual=500*8760*d.capacity_factor
factor=(1-1.076**-25)/.076
capital=848+2.08*d.grid_km
cost=capital+19.95*factor+15.95/1.076**25
npv=annual*72.24/1e6*factor-cost
assert np.allclose(npv,fin.npv_m,atol=.0051)
assert np.allclose(cost*1e6/(annual*factor),fin.lcoe,atol=.0051)
assert (npv>0).sum()==16
print('Independent annuity calculation: NPV million GBP',npv.sum(),'capex million GBP',capital.sum(),'LCOE',cost.sum()*1e6/(annual.sum()*factor))
print('Negative NPV sites',d.site[npv<0].to_list())
print('Audit complete')

