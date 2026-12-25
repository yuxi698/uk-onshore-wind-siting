"""Replay the fixed D.6 prices on 2023–25 hourly wind and half-hourly market data.

Use the parent repository's Python dependencies. See README.md for assumptions.
"""

from pathlib import Path
from zipfile import ZipFile
import argparse
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from pyproj import Proj


HERE = Path(__file__).resolve().parent
BASE = 72.24
A20 = (1 - 1.076**-20) / 0.076
A25 = (1 - 1.076**-25) / 0.076
D = 141.0
R = D/2


def wake(node, geom):
    """Stage 19 base Jensen wake, 36 direction sectors, all nearby projects."""
    coords = geom[['x','y']].to_numpy()
    receivers = coords[geom.site.eq(node)]
    assert len(receivers) == 119
    neighbours = coords[cdist(coords, receivers).min(axis=1) < 21*D]
    dx, dy = (receivers[:,None,:] - neighbours[None,:,:]).transpose(2,0,1)
    output = []
    for az in np.deg2rad(np.arange(0, 360, 10)):
        x = -np.sin(az)*dx - np.cos(az)*dy
        y = np.abs(np.cos(az)*dx - np.sin(az)*dy)
        i, j = np.where((x>0) & (x<=20*D) & (y<D+0.075*x))
        radius = R + 0.075*x[i,j]
        offset = y[i,j]
        overlap = np.ones(len(offset))
        k = offset>radius-R
        a, b = radius[k], offset[k]
        phi = np.arccos(np.clip((b*b + R*R - a*a)/(2*b*R), -1, 1))
        theta = np.arccos(np.clip((b*b + a*a - R*R)/(2*b*a), -1, 1))
        overlap[k] = (R*R*phi + a*a*theta - b*R*np.sin(phi))/(np.pi*R*R)
        deficit = (1-np.sqrt(.2))*(R/radius)**2*overlap
        output.append(1-np.sqrt(np.bincount(i, deficit**2, minlength=len(receivers))))
    return np.stack(output)


def generation(year, root, sites, curve, deficits):
    """Convert UTC ERA5 hours to 119-turbine average power fractions before scaling."""
    source = root/'hourly.npz' if year == 2025 else HERE/f'era5_{year}.npz'
    with np.load(source) as air:
        assert np.array_equal(air['site'], sites.site)
        times = pd.date_range(f'{year}-01-01',f'{year+1}-01-01',inclusive='left',freq='h')
        assert np.array_equal(air['utc'], times.to_numpy())
        wind, wd = air['ws'].astype(float), air['direction']
    assert np.isfinite(wind).all() and np.isfinite(wd).all()
    proj = Proj('EPSG:27700')
    raw = np.zeros_like(wind)
    for i, r in enumerate(sites.itertuples()):
        conv = proj.get_factors(r.lon,r.lat).meridian_convergence
        sector = np.floor(((wd[:,i]-conv)%360+5)/10).astype(int)%36
        v = (wind[:,i]*(129/100)**(1/7))[:,None]*deficits[i][sector]
        power = np.interp(v, curve.wind_speed, curve.power_kw, left=0, right=0)
        raw[:,i] = power.mean(axis=1)/curve.power_kw.max()
    scale = np.array([brentq(lambda z: np.minimum(1,raw[:,i]*z).mean()-r.cf,0,10)
                      for i,r in enumerate(sites.itertuples())])
    return raw, scale


def tariff(sites):
    """Prices fitted in D.6 to the 2025 model, frozen before replay."""
    low = sites.site.isin(['N01','N04','N05','N06'])
    high = sites.site.isin(['N02','N15','N16','N17','N18'])
    prices = np.select([low,high],[67.04252265932287,76.1751966358576],72.49356224341585)
    assert pd.Series(prices).groupby(sites.station).nunique().eq(1).all()
    return prices


def evaluate(year, mode, mw, market, reg, pressure):
    sc = reg.nation.eq('Scotland').to_numpy()
    prices = tariff(reg)
    cost = reg.capex_m.to_numpy()+19.95*A25+15.95/1.076**25
    twh = mw.mean(axis=0)*8760/1e6
    df = market[market.utc.dt.year.eq(year) & market.Volume.gt(0)]
    if pressure:
        df = df.dropna(subset=['Flow_MW','Limit_MW'])
    ts = pd.Timestamp(f'{year}-01-01T00:00:00Z')
    idx = ((df.utc-ts)/pd.Timedelta(minutes=30)).to_numpy()
    assert df.utc.is_unique and np.all(idx==idx.astype(int))
    g = mw[idx.astype(int)//2]
    mass = g.sum(axis=0)
    raw_price = df.Price.to_numpy()
    price = raw_price*BASE/raw_price.mean()
    capture = price@g.sum(axis=1)/g.sum()/BASE
    north = g[:,sc].sum(axis=1)
    headroom = (df.Limit_MW - df.Flow_MW).to_numpy()
    if year == 2025 and not pressure:
        assert abs(capture-0.88047752)<1e-6
        assert abs(raw_price@g/mass-reg.price_2025).max()<1e-5
    assert min(price)*(A25-A20)+min(prices)*A20>0

    def cash(h):
        if pressure:
            spill = np.maximum(.5*north-np.maximum(0,headroom+h),0)
            loss = np.divide(spill,north,where=north>0,out=np.zeros_like(north))
        else:
            loss = np.full(len(df),h)
        q = g.copy()
        q[:,sc] *= 1-loss[:,None]
        q[:,~sc] *= .995
        delivered = twh*q.sum(axis=0)/mass
        tail = twh*(price@q)/mass
        mean = np.average(prices,weights=delivered)
        def value(level):
            return A20*level*delivered+(A25-A20)*tail-cost
        uniform = value(BASE)
        frozen = value(prices)
        adjusted = value(prices-mean+BASE)
        assert abs(adjusted.sum()-uniform.sum()) < 1e-6
        return delivered,mean,uniform,frozen,adjusted

    if pressure:
        cases = [(f'export_{i}MW', i) for i in [0,1000,2000,3000,4000]]
        # At 15 GW, verify no residual loss even at the lowest recorded headroom.
        assert ((headroom+15000)>=.5*north).all()
        if cash(0)[3].min() >= 0:
            critical = 0.
        elif cash(15000)[3].min() < 0:
            critical = np.nan
        else:
            critical = brentq(lambda h: cash(h)[3].min(),0,15000)
    else:
        cases = [('uniform_loss',.005),('scottish_loss',.05)]
        critical = np.nan
    rows, detail = [], []
    for case, h in cases:
        d,mean,u,v,a = cash(h)
        rows.append(dict(year=year, mode=mode, case=case, half_hours=len(df),
                         generation_twh=twh.sum(), capture_ratio=capture,
                         scot_loss=1-d[sc].sum()/twh[sc].sum(), mean_gbp_mwh=mean,
                         uniform_npv_m=u.sum(), frozen_npv_m=v.sum(),
                         positive_uniform=(u>0).sum(),positive_frozen=(v>0).sum(),
                         positive_adjusted=(a>0).sum(), worst_site=reg.site.iloc[v.argmin()],
                         minimum_frozen_m=v.min(), required_extra_mw=critical))
        detail.extend(dict(year=year,mode=mode,case=case,site=node,
                           generation_twh=twh[i],delivered_twh=d[i],contract_price=prices[i],
                           uniform_npv_m=u[i],frozen_npv_m=v[i],adjusted_npv_m=a[i])
                      for i,node in enumerate(reg.site))
    return rows,detail


def attribution(reg, rows, dest):
    """Revalue fixed yearly profiles at common quantities, keeping each capture price."""
    df = pd.DataFrame(rows)
    df = df[(df.case=='scottish_loss') & (df['mode']=='frozen_scale')]
    cost = reg.capex_m.to_numpy()+19.95*A25+15.95/1.076**25
    ref = reg.gen_gwh.to_numpy()/1000
    plan = tariff(reg)
    records = []
    for y in [2023,2024,2025]:
        frame = df[df.year==y].set_index('site').loc[reg.site]
        t = frame.generation_twh.to_numpy()
        d = frame.delivered_twh.to_numpy()
        if y==2025:
            assert np.allclose(t,ref,atol=1e-8,rtol=0)
        revenue = frame.frozen_npv_m.to_numpy()+cost
        for name, amount in [('observed_weather',t),('portfolio_total',t*ref.sum()/t.sum()),('each_site',ref)]:
            ratio = amount/t
            v = revenue*ratio-cost
            uniform_pv = (cost+frame.uniform_npv_m.to_numpy())*ratio-cost
            mean = np.average(plan,weights=d*ratio)
            a = v+(BASE-mean)*A20*d*ratio
            assert abs(a.sum()-uniform_pv.sum()) < 1e-6
            if name!='observed_weather':
                assert abs(amount.sum()-ref.sum()) < 1e-8
            records.append(dict(year=y, energy_basis=name, energy_twh=amount.sum(),
                uniform_positive=(uniform_pv>0).sum(), frozen_positive=(v>0).sum(),
                adjusted_positive=(a>0).sum(), weak_site=reg.site.iloc[v.argmin()],
                loss_sites=' '.join(reg.site[v<0]), min_npv_m=v.min(), frozen_npv_m=v.sum(),
                adjusted_npv_m=a.sum(), min_adjusted_npv_m=a.min()))
    out=pd.DataFrame(records)
    assert out.frozen_positive.tolist()==[16,19,20,20,18,20,20,20,20]
    out.to_csv(dest/'attribution.csv',index=False,float_format='%.8f')

def fleet(year, mw, market):
    """Compare simulated projects with GB onshore aggregate on the same intervals."""
    obs = pd.read_csv(HERE/f'wind_{year}.csv.gz',parse_dates=['utc']).set_index('utc')
    m = market[market.utc.dt.year==year].set_index('utc')
    assert m.index.is_unique and m.index.isin(obs.index).all()
    m = m.reindex(obs.index)  # One 2024 half-hour has no market record.
    assert m.index.equals(pd.date_range(f'{year}-01-01', periods=len(mw)*2,freq='30min',tz='UTC'))
    f = obs.join(m[['Price','Volume']])
    f['model'] = mw.sum(axis=1).repeat(2)
    f = f.loc[f.Volume.gt(0)].dropna(subset=['onshore_mw','Price'])
    rows = []
    for omit in [False,True]:
        x = f if not omit else f[~(f.onshore_mw.eq(0)&f.offshore_mw.eq(0))]
        def capture(series):
            return np.average(x.Price, weights=series)/x.Price.mean()
        rows.append(dict(year=year,exclude_joint_zero=omit,half_hours=len(x),
            model_capture=capture(x.model),fleet_capture=capture(x.onshore_mw),
            r=x.model.corr(x.onshore_mw)))
    return rows


def main(root, dest):
    reg = pd.read_csv(root/'sites.csv')
    with ZipFile(root/'reference.zip') as z:
        layout = pd.read_csv(z.open('evidence/layout.csv'))
        sites = pd.read_csv(z.open('recommended/portfolio.csv'))
    assert np.array_equal(reg.site,sites.site) and len(sites)==20
    with ZipFile(root/'inputs.zip') as z:
        curve = pd.read_csv(z.open('datasets/downloaded/turbine_power_curves.csv'))
        curve = curve[curve.turbine.eq('E-141/4200')]
    market = pd.concat([pd.read_csv(HERE/'market2023.csv.gz',parse_dates=['utc']),
                        pd.read_csv(root/'settlement.csv',parse_dates=['utc'])],ignore_index=True)
    deficits = [wake(n,layout) for n in sites.site]
    rows, detail = [], []
    common = []
    for year in [2025,2024,2023]:
        raw, fit = generation(year,root,sites,curve,deficits)
        if year == 2025:
            fixed = fit.copy()
        for mode, scale in [('frozen_scale',fixed),('timing_only',fit)]:
            mw = 500*np.minimum(1,raw*scale)
            if mode=='frozen_scale' and year<2025:
                common.extend(fleet(year,mw,market))
            for pressure in [False,True]:
                a,b = evaluate(year,mode,mw,market,reg,pressure)
                rows.extend(a)
                detail.extend(b)
    df = pd.DataFrame(rows).sort_values(['mode','case','year'])
    key = df[df.case.eq('scottish_loss')]
    assert key.positive_frozen.tolist()==[16,20,20,20,20,20]
    assert abs(key[key.year.eq(2025)].frozen_npv_m.iloc[0]-774.11249)<.0001
    assert df[df.case.eq('export_3000MW')].positive_frozen.tolist()==[18,20,11,20,15,11]
    dest.mkdir(exist_ok=True,parents=True)
    attribution(reg,detail,dest)
    pd.DataFrame(common).sort_values(['year','exclude_joint_zero']).to_csv(
        dest/'fleet.csv',index=False,float_format='%.8f')
    df.to_csv(dest/'annual.csv',index=False,float_format='%.8f')
    pd.DataFrame(detail).sort_values(['mode','case','year','site']).to_csv(
        dest/'site_year.csv',index=False,float_format='%.8f')
    print(key[['year','mode','generation_twh','capture_ratio','positive_uniform',
               'positive_frozen','positive_adjusted']].to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=HERE.parent.parent,help='Original repository root')
    parser.add_argument('--out',type=Path,default=HERE/'results')
    args = parser.parse_args()
    main(args.root,args.out)
