"""Independent B.6/E.4 diagnostic for the archived UK onshore wind siting study.

Use Python 3 with NumPy, pandas and SciPy. The root argument points to a
checkout including checks/rank_limits/check_rank_limits.py. No network access.
"""
import argparse
from pathlib import Path
from zipfile import ZipFile
import importlib.util
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

ANNUITY = (1 - 1.076 ** -25) / .076
# Each percentage point of CF changes annual output by 43,800 MWh per project.
PENALTY_PER_POINT = 500 * 8760 * .01 * 72.24 * ANNUITY / 1e6
TOL = 1e-7   # millions of GBP
NE = "North East (England)"
YORK = "Yorkshire and The Humber"
ECC, BLY = "Eccles", "Blyth 66kV"
OSB, CRE = "Osbaldwick", "Creyke Beck"


def require(result, msg):
    if not result:
        raise ValueError(msg)


def compatible(x, y):
    return cdist(x[['row','col']], y[['row','col']], 'sqeuclidean') > 400


def pairs(x):
    return np.where(np.triu(compatible(x, x), 1))


def groups(eng):
    """All compatible triples and quartets after reducing equivalent choices."""
    def station(zone, name):
        return eng.loc[(eng.zone == zone) & (eng.station == name)]

    e, b = station(NE, ECC), station(NE, BLY)
    i, j = pairs(e)
    ok = compatible(e, b)
    row, k = np.where(ok[i] & ok[j])
    tri = np.column_stack((e.id.values[i[row]], e.id.values[j[row]], b.id.values[k]))
    o, c = station(YORK, OSB), station(YORK, CRE)
    a, b = pairs(c)
    ok = compatible(o, c)
    quart = []
    for i, j in zip(*pairs(o)):
        both = ok[i] & ok[j]
        ix = both[a] & both[b]
        quart.extend((o.id.iloc[i], o.id.iloc[j], c.id.iloc[u], c.id.iloc[v])
                     for u, v in zip(a[ix], b[ix]))
    require(len(tri) == 68983 and len(quart) == 11, "Candidate constraints changed")
    return tri, np.asarray(quart)


def check(root, out):
    if not __debug__:
        raise RuntimeError("Leave Python assertions enabled for the repository checks.")
    path = root / 'checks/rank_limits/check_rank_limits.py'
    spec = importlib.util.spec_from_file_location('study_rank_check', path)
    rank = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rank)
    raw, cells = rank.data(root)
    with ZipFile(root / 'reference.zip') as z:
        ref = pd.read_csv(z.open('recommended/portfolio.csv'))
        sample = pd.read_csv(z.open('recommended/english.csv'))
        saved = pd.read_csv(z.open('recommended/stress_sites.csv')).set_index('site')
    # Use unrounded components. Never use the rounded 1.58 shown in the main text.
    shock = (sample.predicted - sample.observed).mean()
    loss = PENALTY_PER_POINT * shock
    require(len(sample) == 21 and abs(shock - 1.5827774) < 1e-6, 'Transfer sample differs')
    p = raw[raw.ahp >= 3].copy()
    p['eng'] = ~p.zone.str.startswith('Scotland')
    lookup = p.set_index('id', drop=False)
    base = lookup.loc[ref.id].copy()
    base['site'] = ref.site.to_numpy()
    require(len(p) == 8895 and base.eng.sum()==11, 'Wrong pool')
    require((base.eng.to_numpy() == (ref.nation == 'England').to_numpy()).all(), 'Country mismatch')
    # Maxima by zone add to 20. Each is therefore binding in every full plan.
    g, bounds = rank.bounds(p)
    require(bounds.sum() == 20, 'Zone bounds not tight')
    england = p[p.eng]
    eb = g[g.zone.isin(england.zone.unique())].set_index(['zone','station']).station_bound
    require(eb.sum()==11 and eb.groupby(level=0).sum().max()<=6, 'English GSP bounds not tight')
    require(eb[NE,ECC]==2 and eb[NE,BLY]==1 and eb[YORK,CRE]==eb[YORK,OSB]==2,
            'Station pattern changed')
    best = england.sort_values(['node_npv','proposed','id'], ascending=[False,False,True]).drop_duplicates(
        ['zone','station','row','col'])
    triples, quads = groups(best)
    values = np.full(int(p.id.max())+1, np.nan)
    values[p.id.to_numpy()] = p.node_npv
    singles = []
    for (zone, station), n in eb.items():
        if (zone==NE and station in [ECC,BLY]) or zone==YORK:
            continue
        require(n==1, 'Unexpected single-station capacity')
        sub = best[(best.zone==zone) & (best.station==station)]
        singles.append(int(sub.iloc[0].id))
    require(len(singles)==4, 'Expected four singleton choices')
    # Relax cross-group conflicts for the upper bound. For each single,
    # taking the largest NPV can only increase the weakest-k sums.
    # All groups chosen for reporting are checked jointly against B.6 below.
    base_eng = base.loc[base.eng].node_npv.to_numpy()
    target = np.cumsum(np.sort(base_eng))
    max_prefix = np.full(11, -np.inf)
    max_positive = -1
    best_sum = -np.inf
    min_short = np.inf
    count_at_max = 0
    for quartet in quads:
        tail = np.tile(np.r_[quartet, singles], (len(triples),1))
        ids = np.column_stack((triples, tail))
        x = values[ids]
        require(np.isfinite(x).all(), 'Missing value')
        max_prefix = np.maximum(max_prefix, np.sort(x, axis=1).cumsum(1).max(0))
        npos = (x > loss).sum(1)
        top = int(npos.max())
        if top < max_positive:
            continue
        if top > max_positive:
            max_positive = top
            count_at_max = 0
            min_short = np.inf
            best_sum = -np.inf
        ix = np.flatnonzero(npos==max_positive)
        count_at_max += len(ix)
        min_short = min(min_short, np.maximum(loss-x[ix], 0).sum(1).min())
        total = x[ix].sum(1)
        if total.max() > best_sum:
            best_sum = total.max()
            winner = ids[ix[total.argmax()]]
    require(np.allclose(max_prefix, target, rtol=0, atol=TOL), 'Prefix inequality fails')
    require(max_positive==3, 'Unexpected English survivor count')
    alt = lookup.loc[np.r_[base.loc[~base.eng].id.to_numpy(), winner]].copy()
    alt['site'] = alt.id.map(dict(zip(base.id, base.site))).fillna('alternative')
    for tab in [base, alt]:
        rank.verify(raw, tab.id.to_numpy(), cells, 20)
        require((tab.ahp>=3).all() and pdist(tab[['row','col']]).min()>20, 'Invalid plan')
    require(np.isclose(np.maximum(loss-alt[alt.eng].node_npv,0).sum(), min_short,
                       rtol=0,atol=TOL), 'Count solution did not attain deficit bound')
    # Any Scottish component admissible for 20 sites must avoid Eccles because
    # both its slots are needed in England. It could accompany the original
    # English sites, so the B.6 optimum also maximises the Scottish component.
    sc = p[~p.eng & ~p.station.isin(england.station)]
    require(compatible(sc,base[base.eng]).all(), 'Check Scottish independence')
    require(set(p.loc[~p.eng,'station']) & set(england.station) == {ECC}, 'Other shared station')
    records, plans = [], []
    def summary(label, df, value, bias):
        v = np.asarray(value)
        x = v - bias*PENALTY_PER_POINT*df.eng.to_numpy()
        records.append(dict(case=label, haircut_pp=bias, base_NPV_m=v.sum(), positive=int((x>0).sum()),
                            stressed_NPV_m=x.sum(), annual_gap_m=np.maximum(-x,0).sum()/ANNUITY))
        return x
    for name, frame in [('original',base), ('most_positive',alt)]:
        x = summary(name,frame,frame.node_npv,shock)
        if name=='original':
            require(np.allclose(x,saved.loc[frame.site].stress_m,atol=1e-5,rtol=0),'E.4 mismatch')
        plans.append(frame[['id','site','zone','station','row','col','ahp','node_npv']].assign(
            case=name, stress_m=x, annual_gap_m=np.maximum(-x,0)/ANNUITY))
    require([r['positive'] for r in records]==[11,12], 'Count mismatch')
    for name, frame in [('original',base),('most_positive',alt)]:
        for b in (1.58, 1.60):
            summary(name+'_fixed_plan', frame, frame.node_npv, b)
    points = pd.read_csv(root/'sites.csv').set_index('site').loc[base.site]
    require(np.allclose(points.node_npv,base.node_npv,rtol=0,atol=1e-5), 'Site records differ')
    point_x = summary('original_turbine_locations_only',base,points.npv_point_cf,shock)
    assert (point_x>0).sum()==12
    n8 = np.flatnonzero(base.site.to_numpy()=='N08').item()
    assert point_x[n8]>0 and plans[0].stress_m.iloc[n8]<0
    # A counterexample to extending the result to different local shocks.
    counter = []
    for plan in plans:
        shock_eccles = plan.station.eq(ECC) & ~plan.zone.str.startswith("Scotland")
        v = plan.node_npv - loss * shock_eccles
        counter.append(dict(case=plan.case.iloc[0], Eccles_haircut_pp=shock,
                            other_haircut_pp=0, positive=int((v>0).sum()),
                            annual_gap_m=np.maximum(-v,0).sum()/ANNUITY))
    require([x["positive"] for x in counter]==[19,20], "Local counterexample failed")
    require(set(base.id)-set(alt.id)==set(base[base.site.isin(['N07','N08','N09'])].id),
            "Expected three changes after preserving tied IDs")
    # Also check an achievable upper bound if fewer than 20 sites are allowed.
    # Of the English projects, only three station groups can still break even.
    viable = best[best.node_npv>loss]
    require(set(viable.station)=={ECC,OSB,CRE}, 'Extra viable station')
    osb, cre = (viable[viable.station==s] for s in (OSB,CRE))
    require(not compatible(osb,osb).any(), 'Two surviving Osbaldwick sites')
    i,j = pairs(cre)
    contact = compatible(cre,osb)
    require(not (contact[i]&contact[j]).any(), 'Viable Yorkshire triple')
    # At most nine in Scotland, two in England at Eccles, two in Yorkshire.
    # These archived variant IDs are one witness, not a new recommendation.
    witness = lookup.loc[np.r_[base.loc[~base.eng].id.to_numpy(), [23398,24225,17341,28014]]]
    rank.verify(raw, witness.id.to_numpy(), cells, 13)
    require((witness.node_npv-loss*witness.eng>0).all(),'Witness infeasible')
    require(out.resolve()!=root.resolve(),'Choose a separate output directory')
    out.mkdir(exist_ok=True,parents=True)
    def write(df, name):
        df.to_csv(out/name, index=False, float_format='%.10f')
    write(pd.DataFrame(records), 'comparison.csv')
    write(pd.DataFrame(counter), 'local_counterexample.csv')
    write(pd.concat(plans), 'portfolios.csv')
    write(pd.DataFrame(dict(k=range(1,12), original_lowest_k_m=target,
                            relaxed_max_lowest_k_m=max_prefix)), 'weakest_k.csv')
    write(witness[['id','zone','station','node_npv']].assign(stress_m=witness.node_npv-loss*witness.eng),
          'smaller_portfolio.csv')
    # Summarise the two proposed survey stages under the same English shock.
    original = plans[0]
    hold = original.site.isin(['N16','N17','N18'])
    groups_out = []
    for phase,sub in [('survey_first',original[~hold]),('defer',original[hold])]:
        below = sub.loc[sub.stress_m<0, 'site'].tolist()
        groups_out.append(dict(stage=phase,projects=len(sub),GW=len(sub)/2,
            negative_sites=' '.join(sorted(below)),negative_count=len(below),
            annual_gap_m=sub.annual_gap_m.sum(),
            share_pct=100*sub.annual_gap_m.sum()/original.annual_gap_m.sum()))
    require([r['negative_count'] for r in groups_out]==[6,3], 'Survey group mismatch')
    require([round(r['annual_gap_m'],2) for r in groups_out]==[7.66,11.95], 'Survey gaps mismatch')
    require(round(groups_out[-1]['share_pct'])==61,'Deferred share mismatch')
    require(round(records[1]['annual_gap_m']-records[0]['annual_gap_m'],2)==2.82, 'Annual difference mismatch')
    require(set(alt.id)-set(base.id)=={22923,24052,24488}, 'Changed alternative IDs')
    require(round(target[8],3)==281.336, 'Mismatch in S(9)')
    write(pd.DataFrame(groups_out),'stages.csv')
    print(f'{len(p):,} variants. {len(triples):,} triples x {len(quads)} quartets.')
    print(f'All 11 bounds attained. {count_at_max} relaxed combination(s) attain {max_positive} English survivors.')
    print(f'English shock {shock:.10f} pp, loss per English site £{loss:.6f}m.')
    print(pd.DataFrame(records).to_string(index=False))
    print('Verified achievable maximum with variable project count: 13 (6.5 GW).')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, help='Path to the project repository')
    parser.add_argument('--out',type=Path,default=Path('check_results'))
    options = parser.parse_args()
    check(options.root.resolve(),options.out)
