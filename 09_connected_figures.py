"""Render the connected portfolio. Run after 08_connected_appraisal.py.
An optional --raw-root points to a local full analysis for the nine individual
exclusions. No raw conservation polygons are bundled with this release.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import pyogrio
from scipy import ndimage
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle,Circle
from matplotlib.colors import ListedColormap
from matplotlib.ticker import PercentFormatter
from config import OUT, TAB, PROVIDED, BNG
from style import load_countries
parser=argparse.ArgumentParser()
parser.add_argument('--raw-root',type=Path)
raw=parser.parse_args().raw_root
p=OUT/'v2'
dest=p/'figures'
dest.mkdir(exist_ok=True)
c=pd.read_csv(p/'projects.csv')
t=pd.read_csv(p/'policies.csv')
f=pd.read_csv(p/'finance.csv').set_index('case')
m=pd.read_csv(p/'matches.csv')
land=np.load(OUT/'layers.npz')['land']
score=np.load(OUT/'suitability.npz')['s0']
masks=np.load(OUT/'connected_footprints.npz')['masks']
uk=load_countries()
uk.geometry=uk.geometry.scale(xfact=.001,yfact=.001,origin=(0,0))
lines=pyogrio.read_dataframe(PROVIDED/'uk_transmission_lines.geojson',columns=['voltage']).to_crs(BNG)
kv=lines.voltage.fillna('0').str.split(';').apply(lambda v:max([float(i) for i in v if i.replace('.','').isdigit()] or [0]))/1000
hv=lines[kv>=275].copy()
hv.geometry=hv.geometry.scale(xfact=.001,yfact=.001,origin=(0,0))
ink='#10324e'
blue='#1065a7'
teal='#008378'
red='#b84518'
grey='#4d6275'
grid='#d7e2e9'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.5,'text.color':ink,'axes.labelcolor':ink,
 'axes.titlecolor':ink,'axes.edgecolor':grid,'xtick.color':grey,'ytick.color':grey,'axes.titleweight':'bold',
 'axes.titlesize':10.5,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,
 'axes.axisbelow':True,'xtick.major.size':0,'ytick.major.size':0,'axes.titlepad':8,'legend.frameon':False})
def save(fig,n):
    fig.savefig(dest/(n+'.png'),dpi=320,bbox_inches='tight',pad_inches=.04)
    plt.close(fig)
extent=(0,660,0,1230)
def frame(ax,box=(-7,674,0,1220),lines=False):
    ax.set_facecolor('#eff5fa')
    uk.plot(ax=ax,color='#fcfcfa' if lines else '#e0e5e8',edgecolor='#9faeb9',linewidth=.4)
    if lines:hv.plot(ax=ax,color='#9babb7',linewidth=.68,zorder=3)
    ax.set(xlabel='',ylabel='',xlim=box[:2],ylim=box[2:],xticks=[],yticks=[],aspect='equal')
    for side in ax.spines.values():side.set_visible(True)
def bar(ax,x,y,d):
    ax.plot([x,x+d],[y,y],color=ink,lw=1.7,zorder=12)
    ax.annotate(str(d)+' km',(x+d/2,y),xytext=(0,3),textcoords='offset points',ha='center',fontsize=8.5,zorder=13,
                bbox={'facecolor':'white','edgecolor':'none','alpha':.84,'pad':.4})
def north(ax):
    ax.text(.08,.96,'N',transform=ax.transAxes,ha='center',va='top',weight='bold')
    ax.annotate('',(.08,.925),(.08,.86),xycoords='axes fraction',arrowprops={'arrowstyle':'-|>','color':ink,'lw':1.2})
def point(mask):
    y,x=np.where(mask)
    return x.mean()+.5,1229.5-y.mean()
cols=['#cfab74','#74c3b1','#359ac4','#1356a8','#311457']
ix=np.where(np.isfinite(score),np.digitize(score,[2.5,3,3.5,4]),np.nan)
def show(ax,z,cmap):
    ax.imshow(z,extent=extent,cmap=ListedColormap(cmap),vmin=0,vmax=len(cmap)-1,interpolation='nearest',zorder=2)
# Figure 5. Both discs have exactly the same radius and share a legend.
fig=plt.figure(figsize=(8.15,6.2))
ax=fig.add_axes([.005,.01,.417,.97])
frame(ax)
show(ax,ix,cols)
north(ax)
bar(ax,45,154,100)
for tag,x,y,dx in [('A',386.5,857.5,110),('B',399.5,576.5,100)]:
    ax.add_patch(Circle((x,y),29,facecolor='none',edgecolor=red,zorder=5,lw=1.5))
    ax.plot([x+29,x+dx-21],[y,y],color=red,lw=1.1,zorder=6)
    ax.text(x+dx,y,tag,ha='center',va='center',weight='bold',color='white',bbox=dict(boxstyle='circle,pad=.2',fc=red,ec='none'),zorder=6)
for yy,title,xy,values in [(.59,'A    Aberdeenshire  ·  S07',(386.5,857.5),(128,31)),(.155,'B    Northumberland  ·  C04',(399.5,576.5),(209,204))]:
    a=fig.add_axes([.443,yy,.277,.359])
    x,y=xy
    frame(a,(x-11.5,x+11.5,y-11.5,y+11.5))
    show(a,ix,cols)
    a.add_patch(Circle(xy,10,fc='none',ec=ink,lw=1.25,zorder=4))
    a.set_title(title,loc='left',fontsize=10.2)
    a.scatter(x,y,marker='+',color='white',s=75,zorder=5)
    for i,(n,label) in enumerate(zip(values,['eligible cells','largest block (km²)'])):
        fig.text(.745,yy+.272-i*.145,str(n),size=17,color=ink if not i else (teal if n>=100 else red),weight='bold')
        fig.text(.745,yy+.237-i*.145,label,color=grey,fontsize=8.7)
    fig.text(.745,yy+.012,'Fits 500 MW' if values[1]>=100 else 'Below 100 km²',color=teal if values[1]>=100 else red,weight='bold',fontsize=9.7)
for j,(k,label) in enumerate(zip(['#e0e5e8']+cols,['Excluded','< 2.5','2.5 – <3','3 – <3.5','3.5 – <4','≥ 4'])):
    x=.44+(j%3)*.179
    y=.071-(j//3)*.052
    fig.add_artist(Rectangle((x,y),.026,.031,transform=fig.transFigure,fc=k))
    fig.text(x+.034,y+.003,label,fontsize=9.0)
save(fig,'fig5_land')
# Figure 6. Centres are located by the actual connected footprint centroid.
fig=plt.figure(figsize=(8.4,6.7))
ax=fig.add_axes([.0,.025,.432,.97])
frame(ax,lines=True)
north(ax)
bar(ax,35,170,100)
offset={2:(-100,28),13:(-102,0),17:(103,0),19:(-106,5),10:(113,41),20:(109,-12),14:(-101,-22),16:(-96,-20)}
zoom=[((180,460,542,715),[1,3,4,5,6,7,8],'A   Southern Scotland and Northumberland',
       {1:(388,695),3:(279,684),4:(434,558),5:(335,615),6:(218,637),7:(430,664),8:(442,608)},.548),
      ((439,637,248,382),[9,11,12,15,18],'B   Lincolnshire, Cambridgeshire and Norfolk',
       {9:(567,360),11:(467,345),12:(481,269),15:(512,369),18:(614,301)},.102)]
for i,mask in enumerate(masks):
    x,y=point(mask)
    col=blue if c.npv_m[i]>0 else red
    ax.scatter(x,y,s=24,c=col,zorder=5,ec='white',lw=.5)
    if i+1 in offset:
        dx,dy=offset[i+1]
        ax.annotate(c.site[i],(x,y),xytext=(x+dx,y+dy),ha='center',va='center',weight='bold',color=col,
                    arrowprops=dict(arrowstyle='-',color=col,lw=.85),zorder=6,bbox=dict(pad=.35,fc='white',ec='none',alpha=.85))
for box,nums,title,labs,bottom in zoom:
    x,u,y,v=box
    ax.add_patch(Rectangle((x,y),u-x,v-y,fc='none',ec=ink,lw=1.2,zorder=5))
    ax.text(x-38,(v+y)/2,title[0],ha='center',va='center',weight='bold',color='white',bbox=dict(boxstyle='square,pad=.2',fc=ink,ec='none'),zorder=6)
    a=fig.add_axes([.457,bottom,.533,.395])
    frame(a,box,True)
    a.set_title(title,fontsize=9.5,loc='left')
    z=np.full(mask.shape,np.nan)
    for num in nums:
        msk=masks[num-1]
        col=blue if c.npv_m[num-1]>0 else red
        z[msk]=0 if col==blue else 1
        a.annotate(c.site[num-1],point(msk),xytext=labs[num],ha='center',va='center',weight='bold',color=col,
          bbox=dict(pad=.6,fc='white',ec='none',alpha=.9),arrowprops=dict(arrowstyle='-',color=col,lw=1.1,shrinkB=4),zorder=5)
    a.imshow(z,extent=extent,cmap=ListedColormap([blue,red]),vmin=0,vmax=1,interpolation='nearest',zorder=4)
    bar(a,x+11,y+8,25)
for x,col,lab in [(.46,blue,'Positive NPV'),(.64,red,'Negative NPV'),(.83,'#8297a8','≥275 kV')]:
    fig.add_artist(Rectangle((x,.024),.017,.02 if col!= '#8297a8' else .006,transform=fig.transFigure,fc=col))
    fig.text(x+.024,.025,lab,fontsize=8.6)
save(fig,'fig6_connected')

# Figure 7. Exact and nearby matches are independently assigned at each radius.
fig,axes=plt.subplots(1,2,figsize=(8,3.48),gridspec_kw={'wspace':.24})
for j,ax in enumerate(axes):
    s=m.iloc[10*j:10*j+10]
    y=np.arange(10)
    ax.hlines(y,0,1,color=grid,lw=.7)
    ax.hlines(y,s.exact,s.within20,color='#97bdd7',lw=2)
    ax.scatter(s.within20,y,s=56,fc='white',ec=blue,lw=1.4,label='Within 20 km',zorder=3)
    ax.scatter(s.within5,y,s=19,color=teal,label='Within 5 km',zorder=4)
    ax.scatter(s.exact,y,s=21,marker='D',color=ink,label='Exact',zorder=5)
    ax.set(yticks=y,yticklabels=s.site,ylim=(9.65,-.7),xlim=(-.02,1.04),xticks=np.arange(0,1.01,.25))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    for a,h in zip(ax.get_yticklabels(),s.within20):
        if h<.9:a.set_color(red);a.set_weight('bold')
axes[0].legend(ncols=3,loc='lower left',bbox_to_anchor=(.12,.99),columnspacing=2)
save(fig,'fig7_frequency')
# Figure 8. Changing the population threshold may prevent a full portfolio.
fig,ax=plt.subplots(figsize=(7.5,2.02))
rows=t.iloc[[0,9,10,8]]
labels=['Reference','10% gradient','No mapped peat','≤10 residents / km²']
for y,(_,r) in enumerate(rows.iterrows()):
    ax.barh(y,r.eligible/1e3,height=.62,color='#bdd8e9')
    ax.text(r.eligible/1e3+.46,y,f'{r.eligible:,}',va='center',ha='left')
    ax.text(47,y,f'{r.viable:,}',ha='center',va='center')
    ax.text(58,y,str(int(r.sites)),ha='center',va='center',color=red if r.sites<20 else ink,weight='bold')
    ax.text(68,y,str(int(r.kept_5)),ha='center',va='center')
for x,l in [(17,'Eligible land (km²)'),(47,'Centres'),(58,'Sites'),(68,'≤5 km')]:
    ax.text(x,-.87,l,weight='bold',ha='center')
ax.set(xticks=[],yticks=np.arange(4),yticklabels=labels,xlim=(0,72),ylim=(3.5,-.72))
ax.spines['bottom'].set_visible(False)
save(fig,'fig8_screen')
# Figure 9. Simulation percentiles of site LCOE and direct NPV changes.
fig,(a,b)=plt.subplots(1,2,figsize=(8.4,4.95),gridspec_kw={'wspace':.62,'width_ratios':[1.23,1]})
s=c.sort_values('lcoe')
y=np.arange(20)
a.hlines(y,s.L05,s.L95,color='#9cbbd2',lw=1.5)
a.scatter(s.lcoe,y,s=25,c=np.where(s.npv_m<0,red,blue),zorder=4)
a.axvline(72.24,color=red,ls='--',lw=1)
a.set(yticks=y,yticklabels=s.site,ylim=(19.6,-.65),xlim=(40,111),xticks=[40,60,80,100])
a.set_title('Project LCOE  ·  £/MWh',loc='left')
a.grid(axis='x',color=grid,lw=.5)
names=['Low discount','Brief price','No line','20 + 5','Community','Low price','High discount','Yield -10%','Delivered','High construction']
labs=['Rate 5%','US$103/MWh','No extra line','20 + 5 years','Local fund','£67.60/MWh','Rate 8.9%','Yield −10%','Unpaid losses','£1,700/kW']
b.set_title('Change in NPV  ·  £bn',loc='left')
for j,k in enumerate(names):
    val=f.at[k,'npv_bn']-f.at['Flat price','npv_bn']
    col=teal if val>0 else red
    b.barh(j,val,color=col,height=.55)
    b.text(val+np.sign(val)*.23,j,f'{val:+.2f}'.replace('-','−'),ha='left' if val>0 else 'right',va='center',color=col,fontsize=8.7)
b.set(yticks=np.arange(len(names)),yticklabels=labs,ylim=(len(names)-.4,-.6),xlim=(-7.6,7.9),xticks=[-4,0,4])
b.axvline(0,color=grey,lw=.8)
b.grid(axis='x',color=grid,lw=.5)
save(fig,'fig9_cash')
# Figure 10. Compare delivered electricity, holding non-Scottish loss at 0.5%.
fig,(a,b)=plt.subplots(1,2,figsize=(8.2,3.5),gridspec_kw={'wspace':.29,'width_ratios':[1,1.34]})
net=np.load(p/'npv_draws.npy')
bins=np.arange(-8.,16.1,.4)
hist,edges=np.histogram(net,bins)
a.bar(edges[:-1],hist/100,width=.397,color=np.where(edges[:-1]<-.01,red,blue),align='edge')
a.set(xlim=(-6.2,13),xlabel='Portfolio NPV (£bn)',xticks=[-5,0,5,10])
a.yaxis.set_major_formatter(PercentFormatter(100,decimals=0))
a.axvline(0,color=ink,lw=.8)
a.set_title('A   Share of 10,000 draws',loc='left')
xx=np.linspace(0,.32,301)
for j,(lab,col) in enumerate([('Regional caps',ink),('No caps',teal),('England and Wales',red)]):
    s=t.iloc[j]
    yy=s.energy_twh*.995-s.output_scot*(xx-.005)
    b.plot(xx,yy,color=col,lw=2,ls=['-','--','-.'][j],label=lab)
    b.scatter(.28,s.delivered_twh,color=col,s=26,zorder=4)
    b.annotate(f'{s.delivered_twh:.2f}',(.28,s.delivered_twh),xytext=(4,1),textcoords='offset points',va='center',color=col,fontsize=8.3,weight='bold',bbox=dict(fc='white',ec='none',pad=.4))
b.axvline(.28,color=grey,lw=.8,ls=':',zorder=1)
b.set(xlim=(0,.346),ylim=(23.4,30.1),xlabel='Scottish output curtailed',xticks=[0,.1,.2,.28])
b.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
b.set_title('B   Electricity delivered (TWh/year)',loc='left')
b.legend(loc='lower left',fontsize=8.4)
for ax in (a,b):ax.grid(axis='y',lw=.5,color=grid)
save(fig,'fig10_delivery')
# Figure B2. Outline each of the final edge-connected footprints at the same scale.
fig,axes=plt.subplots(4,5,figsize=(8.2,6.7),gridspec_kw={'hspace':.2,'wspace':.045})
for ax,(_,r),mask in zip(axes.flat,c.iterrows(),masks):
    y,x=r.row,r.col
    sl=np.s_[y-11:y+12,x-11:x+12]
    sub=np.where(land[sl],1,0)
    sub[np.isfinite(score[sl])]=2
    sub[mask[sl]]=3
    ax.imshow(sub,cmap=ListedColormap(['#f8fbfc','#e7edf1','#b6d9ec',blue]),vmin=0,vmax=3,interpolation='nearest')
    ax.add_patch(Circle((11,11),10,fc='none',ec=grey,lw=.6))
    ax.scatter(11,11,marker='+',c=red,s=27,zorder=4)
    ax.set_title(f'{r.site}    {r.mean_index:.2f} / {r.min_index:.2f}',fontsize=8.5,pad=2)
    ax.set_axis_off()
save(fig,'figB2_final')
if raw:
    import rasterio
    a=dict(np.load(raw/'outputs'/'layers.npz'))
    with rasterio.open(raw/'datasets'/'downloaded'/'worldcover_frac_1km.tif') as rr:
        lc={int(d.split('_')[1]):rr.read(i+1) for i,d in enumerate(rr.descriptions)}
    reject=[a['cf']<.25,a['slope']>10,a['prot_share']>.10,a['peat_share']>.50,a['green_share']>.50,
            (a['pop']>25)|(lc[50]>.02),lc[80]+lc[90]>.3,a['d_air']<=5,a['existing']]
    labs=['Yield','Mean slope','Designations','Peat in GB','English Green Belt','Settlement','Water and wetland','Aerodromes','Wind projects']
    reg=pd.read_csv(raw/'outputs'/'tables'/'02_constraint_summary.csv')
    width=3
    fig,axes=plt.subplots(3,width,figsize=(7.35,9.65),gridspec_kw={'wspace':.02,'hspace':.23})
    for j,(ax,rule,lab) in enumerate(zip(axes.flat,reject,labs)):
        mask=rule&land
        assert mask.sum()==reg.km2[j],lab
        frame(ax)
        show(ax,np.where(mask,1.,np.nan),['white',blue])
        ax.set_title(lab,fontsize=10,pad=3)
        ax.text(.5,-.06,f'{mask.sum():,} km²',transform=ax.transAxes,ha='center',color=grey,fontsize=9)
    assert np.array_equal(land&~np.logical_or.reduce(reject),a['avail'])
    save(fig,'figF1_individual')



# Figure 1 and scale sensitivity of existing capacity.
import geopandas as gpd
from config import DL
from libpysal.weights import lat2W,w_subset
from esda.moran import Moran
rep=pd.read_csv(DL/'repd_q3_2026.csv',encoding='cp1252',low_memory=False)
rep.columns=rep.columns.str.strip()
for key,field in [('mw','Installed Capacity (MWelec)'),('x','X-coordinate'),('y','Y-coordinate')]:
    rep[key]=pd.to_numeric(rep[field].astype(str).str.replace(',',''),errors='coerce')
sta=['Operational','Under construction','Planned']
rep['status']=rep['Development Status (short)'].map({'Operational':sta[0],'Under Construction':sta[1],
                  'Application Submitted':sta[2],'Awaiting Construction':sta[2],'Appeal Lodged':sta[2]})
rep=rep.dropna(subset=['mw','x','y','status'])
on=rep[rep['Technology Type']=='Wind Onshore']
off=rep[rep['Technology Type']=='Wind Offshore']
fig=plt.figure(figsize=(8.2,6.65))
counts=[]
for i,(lab,color) in enumerate(zip(sta,[blue,red,teal])):
    sub=on[on.status==lab]
    vis=sub[sub.mw>=20].sort_values('mw',ascending=False)
    counts.append([lab,len(sub),len(vis),sub.mw.sum(),vis.mw.sum()])
    a=fig.add_axes([.008+i*.335,.253,.307,.661])
    frame(a)
    a.scatter(vis.x/1e3,vis.y/1e3,s=vis.mw*.34,fc=color,alpha=.76,lw=.45,ec='white')
    a.text(.5,1.102,lab,weight='bold',color=color,fontsize=11,ha='center',transform=a.transAxes)
    a.text(.5,1.032,f'{sub.mw.sum()/1000:.2f} GW  ·  {len(vis)} of {len(sub)} mapped',ha='center',transform=a.transAxes,fontsize=8.7)
    if i==0:
        north(a)
        bar(a,32,179,100)
    if i==1:
        for y,mw in zip([1030,918,806],[20,100,400]):
            a.scatter(466,y,s=mw*.34,fc=grey,alpha=.8)
            a.text(514,y,f'{mw} MW',color=grey,va='center',fontsize=8.0)
pd.DataFrame(counts,columns=['status','records','shown','all_mw','shown_mw']).to_csv(p/'status.csv',index=False)
for i,(label,n) in enumerate(zip(['Scotland','England','Wales','Northern Ireland'],['Scotland','England','Wales','Northern Ireland'])):
    ax=fig.add_axes([.004+i*.253,.038,.221,.145])
    d=on[on.Country.str.strip()==n]
    vals=[d.loc[d.status==l,'mw'].sum()/1000 for l in sta]
    ax.set_title(label,loc='left',fontsize=9.5,pad=3)
    for j,(value,color) in enumerate(zip(vals,[blue,red,teal])):
        ax.barh(j,value,color=color,height=.63)
        lab=f'{value:.2f}' if value>=.1 else f'{value:.3f}'
        ax.text(value+.41,j,lab,color=ink,fontsize=8.7,va='center')
    ax.set(ylim=(2.55,-.58),xlim=(0,22),yticks=[],xticks=[])
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(True)
fig.text(.005,.213,'Capacity by nation and status  ·  GW, all records',color=grey,weight='bold',fontsize=9)
save(fig,'fig1_stages')
# Each grid uses a common origin and queen adjacency. Only the on-land centres enter.
op=on[on.status==sta[0]]
countries=load_countries()
result=[]
for width in [15,25,50]:
    G=width*1000
    gx,gy=np.arange(0,660000+G,G),np.arange(0,1230000+G,G)
    H=np.histogram2d(op.y,op.x,bins=[gy,gx],weights=op.mw)[0]
    cx,cy=np.meshgrid(gx[:-1]+G/2,gy[:-1]+G/2)
    cells=gpd.GeoDataFrame(geometry=gpd.points_from_xy(cx.ravel(),cy.ravel()),crs=BNG)
    keep=np.flatnonzero(cells.sjoin(countries,predicate='within',how='left').groupby(level=0).country.first().notna().to_numpy())
    w=w_subset(lat2W(*H.shape,rook=False),keep.tolist())
    w.transform='r'
    np.random.seed(1)
    mi=Moran(H.ravel()[keep],w,permutations=999)
    result.append([width,len(keep),H.ravel()[keep].sum(),mi.I,mi.p_sim,len(w.islands)])
pd.DataFrame(result,columns=['km','cells','mw','moran_I','p_sim','islands']).to_csv(p/'spatial_scale.csv',index=False)
rows=[]
for name,df in [('Onshore',on),('Offshore',off)]:
    d=df[df.status!=sta[2]]
    rows.append([name,len(d),d.mw.sum(),d.mw.nlargest(5).sum()/d.mw.sum()])
pd.DataFrame(rows,columns=['group','n','mw','top5_share']).to_csv(p/'size.csv',index=False)



