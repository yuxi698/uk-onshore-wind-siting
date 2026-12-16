"""Optional robustness check. Preserve base scores, greedily filter to connected opportunities
and grow each footprint from the highest-scoring viable cell. No change to the base case."""
import heapq
import numpy as np
import pandas as pd
import geopandas as gpd
import pyogrio
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist
from shapely.geometry import Point
from config import BNG, OUT, TAB, FIG, PROVIDED, DL, GRID_MIN_KV
from siting import L, DISK, NEED, RADIUS, ZONE, ZONE_NAMES, NATIONS, cell_xy, pick
from style import setup_style, plt, BLUE, ORANGE, INK, base_map, load_countries, scale_bar
setup_style()
scores=np.load(OUT/'suitability.npz')['s0']
q=np.load(OUT/'site_footprints.npz')['quality']
sites=pd.read_csv(TAB/'04_sites.csv')
lines=pyogrio.read_dataframe(PROVIDED/'uk_transmission_lines.geojson',columns=['voltage']).to_crs(BNG)
kv=lines.voltage.fillna('0').str.split(';').apply(lambda v:max([float(i) for i in v if i.replace('.','').isdigit()] or [0]))/1000
hv=lines[kv>=GRID_MIN_KV]
admin=gpd.read_file(DL/'ne_admin1_uk.gpkg').to_crs(BNG)
def box(y,x):
    return np.s_[y-RADIUS:y+RADIUS+1,x-RADIUS:x+RADIUS+1]
def feasible(y,x):
    inside=box(y,x)
    lab,n=ndi.label(np.isfinite(scores[inside]) & (DISK>0))
    ok=np.bincount(lab.ravel(),minlength=n+1)>=NEED
    ok[0]=False
    return ok[lab]
def grow(y,x):
    valid=feasible(y,x)
    sc=scores[box(y,x)]
    a,b=np.unravel_index(np.where(valid,sc,-np.inf).argmax(),valid.shape)
    heap=[(-sc[a,b],a,b)]
    done=np.zeros_like(valid)
    while done.sum()<NEED:
        _,i,j=heapq.heappop(heap)
        if done[i,j]: continue
        done[i,j]=True
        for u,v in ((i-1,j),(i+1,j),(i,j-1),(i,j+1)):
            if 0<=u<len(done) and 0<=v<len(done) and valid[u,v] and not done[u,v]:
                heapq.heappush(heap,(-sc[u,v],u,v))
    assert ndi.label(done)[1]==1
    return done
# Equivalent to filtering all infeasible centres before pick(), with invalid centres removed lazily.
while True:
    chosen=pick(q)
    assert len(chosen)==20
    failed=[(y,x) for y,x,_ in chosen if not feasible(y,x).any()]
    if not failed: break
    for y,x in failed:q[y,x]=np.nan
rows=[]
masks=[]
A=(1-1.076**-25)/.076
for k,(y,x,_) in enumerate(chosen,1):
    m=np.zeros_like(L['land'],dtype=bool)
    m[box(y,x)]=grow(y,x)
    masks.append(m)
    iy,ix=np.where(m)
    p=Point(*cell_xy(iy.mean(),ix.mean()))
    grid=round(hv.distance(p).min()/1000,1)
    loc=admin.iloc[admin.distance(p).values.argmin()]['name']
    cf=round(float(L['cf'][m].mean()),4)
    gen=500*8760*cf/1000
    capex=848+grid*2.08
    pv=capex+19.95*A+15.95/1.076**25
    geo=gpd.GeoSeries([p],crs=BNG).to_crs(4326)[0]
    rows.append(dict(site=f'C{k:02d}',area=loc,nation=NATIONS[L['nation'][y,x]-1],zone=ZONE_NAMES[ZONE[y,x]],row=y,col=x,
                     lat=geo.y,lon=geo.x,cf=cf,grid_km=grid,mean_index=scores[m].mean(),min_index=scores[m].min(),
                     generation_gwh=gen,capex_m=capex,revenue_m=gen*72.24/1e3,npv_m=gen*.07224*A-pv,lcoe=pv*1000/(gen*A)))
t=pd.DataFrame(rows)
assert (np.sum(masks,axis=0)<=1).all() and sum(m.sum() for m in masks)==2000
t.round(5).to_csv(TAB/'07_connected.csv',index=False)
np.savez_compressed(OUT/'connected_footprints.npz',masks=masks)
print(t.to_string(index=False))
dist=cdist(t[['row','col']],sites[['row','col']]).min(1)
print('Same centres',int((dist==0).sum()),'within 20 km',int((dist<=20).sum()))
print(t.nation.value_counts())
print(t[['generation_gwh','capex_m','revenue_m','npv_m']].sum())
print('LCOE',np.average(t.lcoe,weights=t.generation_gwh),'positive',int((t.npv_m>0).sum()))
fig=plt.figure(figsize=(7.7,4.8))
ax=fig.add_axes([0,0.035,.39,.94])
base_map(ax,load_countries())
scale_bar(ax)
for df,color,size,label in [(sites,ORANGE,40,'Base'),(t,BLUE,17,'Connected')]:
    mx,my=cell_xy(df.row,df.col)
    ax.scatter(mx,my,c=color,s=size,label=label,zorder=3,lw=0)
ax.legend(loc='upper left',fontsize=8,frameon=False)
ax=fig.add_axes([.495,.15,.49,.79])
ax.axvline(72.24,c=INK,lw=.9,ls='dashed')
ax.barh(t.site[::-1],t.lcoe[::-1],height=.63,color=[BLUE if z<72.24 else ORANGE for z in t.lcoe[::-1]])
ax.set_xlim(0,90)
for j,z in enumerate(t.lcoe[::-1]):ax.text(z+1,j,f'{z:.1f}',fontsize=7.2,va='center')
ax.set_xlabel('LCOE (£/MWh) against £72.24/MWh')
ax.set_title('Connected alternative',loc='left',weight='bold')
ax.set_frame_on(False)
ax.tick_params(length=0,labelsize=7.5)
fig.savefig(FIG/'figB2_connected.png')
plt.close(fig)

