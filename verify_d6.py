"""Reproduce Appendix D.6 using only the Python standard library and sites.csv.

Real values in 2024 pounds, with the line-cost exception in Appendix C.
Run from any directory with Python 3.10+. Pass --write to export tables.
"""
import argparse
import csv
from itertools import combinations
from math import isclose
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = 72.24
RATE = 0.076

def annuity(t):
    return (1 - (1 + RATE) ** (-t)) / RATE

A20, A25 = annuity(20), annuity(25)
NON_LINE_COST = 848 + 19.95 * A25 + 15.95 / 1.076**25
with (HERE / 'sites.csv').open(encoding='utf-8-sig', newline='') as source:
    sites = list(csv.DictReader(source))
N = len(sites)
ids = [s['site'] for s in sites]
nodes = [s['station'] for s in sites]
countries = [s['nation'] for s in sites]
assert ids == [f'N{i:02}' for i in range(1, 21)] and len(set(nodes)) == 16

def field(name):
    return [float(s[name]) for s in sites]

# TWh multiplied by GBP/MWh gives million GBP.
E = [g / 1000 for g in field('gen_gwh')]
C = [cap + NON_LINE_COST - 848 for cap in field('capex_m')]
V = field('indexed_tail_npv_m')
F = field('node_npv')
R = [v + c for v, c in zip(V, C)]
H = [e * A20 for e in E]
SCOT = [country == 'Scotland' for country in countries]
SCENARIOS = {
    'uniform': [0.005] * N,
    'asymmetric': [0.05 if sc else 0.005 for sc in SCOT],
}
# Checks against two independently supplied price series. Small discrepancies
# arise from the precision of the published register, expressed in millions.
for i, market in enumerate(field('indexed_npv_m')):
    assert abs(F[i] - (BASE * E[i] * A25 - C[i])) < 0.0001
    assert abs(F[i] + (market - F[i]) * (1 - A20/A25) - V[i]) < 0.0001

def margin(prices, revenue=R):
    """Largest uniform fractional unpaid loss at which all NPVs are non-negative."""
    return min(1 - c / (r + h * (p - BASE)) for p, r, h, c in zip(prices, revenue, H, C))

def evaluate(prices, losses, revenue=R, scales=None):
    # Price capture is held constant when output changes. Costs do not change.
    if scales is None:
        scales = [1] * N
    return [(r + h * (p-BASE)) * (1-q) * scale - c
            for p, q, r, h, scale, c in zip(prices, losses, revenue, H, scales, C)]

def count(v):
    return sum(x > 0 for x in v)

def threshold_scotland(v):
    scot_revenue = sum(x + c for x,c,s in zip(v,C,SCOT) if s)
    english_revenue = sum(x + c for x,c,s in zip(v,C,SCOT) if not s)
    return (sum(v) - 0.005 * english_revenue) / scot_revenue

# Group H receives +d, group L receives -k*d. Fix the weakest site in H
# to remove labels. Since its original margin is the smallest, d < 0
# cannot improve it. For any target t on the revenue/cost ratio, H sites
# require d >= (t-b_i)/s_i. L sites require d <= (b_j-t)/(k*s_j).
# Pairing these bounds gives the exact limiting value of t for each pair.
B = [r / c for r,c in zip(R,C)]
S = [h / c for h,c in zip(H,C)]
WEAKEST = B.index(min(B))

def solve_split(high):
    high = set(high)
    low = [j for j in range(N) if j not in high]
    assert WEAKEST in high and low
    k = sum(H[i] for i in sorted(high)) / sum(H[j] for j in low)
    t = min((k*S[j]*B[i] + S[i]*B[j]) / (S[i]+k*S[j]) for i in high for j in low)
    d = max((t-B[i])/S[i] for i in high)
    prices = [BASE + (d if i in high else -k*d) for i in range(N)]
    assert min(prices) > 0
    assert abs(sum(h*(p-BASE) for h,p in zip(H,prices))) < 1e-7
    assert abs((1-1/t) - margin(prices)) < 1e-10
    return (1-1/t), prices

def enumerate_splits():
    pinned = nodes[WEAKEST]
    others = sorted(set(nodes) - {pinned})
    for mask in range((1 << len(others)) - 1):
        premium = {pinned} | {n for j,n in enumerate(others) if mask & (1 << j)}
        yield solve_split([i for i,n in enumerate(nodes) if n in premium])

def price_for_target(q, i):
    return BASE + (C[i]/(1-q)-R[i]) / H[i]

def minimum_mean(q):
    """Independent check. At a target loss, sort the 16 node price floors.

    For a given lower price, assigning every eligible node to that price
    minimises expenditure. Only the 15 gaps between ordered floors matter.
    """
    floors = []
    for name in sorted(set(nodes)):
        members = [i for i,n in enumerate(nodes) if name == n]
        floors.append((max(price_for_target(q,i) for i in members), sum(H[i] for i in members)))
    floors.sort()
    return min(sum(w * (floors[k][0] if j <= k else floors[-1][0])
                   for j,(_,w) in enumerate(floors)) / sum(H)
               for k in range(len(floors)-1))

def recenter(prices, weights):
    """Shift both levels together. Keep the original spread and membership."""
    shift = sum((p-BASE)*e*w for p,e,w in zip(prices,E,weights)) / sum(e*w for e,w in zip(E,weights))
    return [p-shift for p in prices], shift

def write_rows(name, rows):
    dest = HERE / 'results'
    dest.mkdir(exist_ok=True)
    with (dest / name).open('w',encoding='utf-8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def band_test(write):
    """Minimum delivered price to cover all projects under the Scottish stress.

    Assign each node to the lowest price satisfying its floor. Sorted nodes
    then form contiguous groups. The cheapest price for each group equals its
    last floor, so enumerating adjacent cuts is exact.
    """
    loss = SCENARIOS['asymmetric']
    w = [h*(1-q) for h,q in zip(H,loss)]
    floors = [price_for_target(q,i) for i,q in enumerate(loss)]
    ordered = []
    for node in sorted(set(nodes)):
        idx = [j for j,n in enumerate(nodes) if node == n]
        ordered.append((max(floors[j] for j in idx),node,idx))
    ordered.sort()
    def group_prices(cuts):
        prices = [0.0] * N
        for start, end in zip((0,) + cuts, cuts + (len(ordered),)):
            for _,_,members in ordered[start:end]:
                for j in members:
                    prices[j] = ordered[end-1][0]
        return sum(x*b for x,b in zip(prices,w))/sum(w),prices
    def optimise(k):
        return min(group_prices(t) for t in combinations(range(1,len(ordered)), k-1))
    two, two_prices = optimise(2)
    three, three_prices = optimise(3)
    assert two > BASE > three
    # Independent check of the two-band bound over all unlabelled assignments.
    target = float('inf')
    for m in range(2**(len(ordered)-1)-1):
        low = [ordered[k] for k in range(len(ordered)-1) if not (m >> k) & 1]
        mass = sum(w[j] for _,_,ix in low for j in ix)
        avg = (mass*low[-1][0]+(sum(w)-mass)*ordered[-1][0])/sum(w)
        target = min(target,avg)
    assert abs(target-two) < 1e-9
    for prices in (two_prices,three_prices):
        assert abs(min(evaluate(prices,loss))) < 1e-8
    print(f'Scottish stress, least mean for all projects, two and three bands: {two:.8f}, {three:.8f}')
    biased = [1 if sc else 1-.0158278/cf for sc,cf in zip(SCOT,field('cf'))]
    rows = []
    for case,losses,scales,total in [('asymmetric',loss,[1]*N,20),
                                    ('uniform',SCENARIOS['uniform'],[1]*N,20),
                                    ('english_bias',SCENARIOS['uniform'],biased,11)]:
        weights = [(1-q)*r for q,r in zip(losses,scales)]
        prices,shift = recenter(three_prices,weights)
        v = evaluate(prices,losses,scales=scales)
        assert abs(sum(v) - sum(evaluate([BASE]*N,losses,scales=scales))) < 1e-6
        assert count(v) == total
        if case == 'asymmetric':
            assert abs(min(v)-9.479495)<1e-5
        print(f'Three levels, {case}: {count(v)} positive, minimum NPV {min(v):.5f}, total {sum(v):.5f}')
        for i in range(N):
            rows.append(dict(scenario=case,site=ids[i],station=nodes[i],
                             scot_site_floor=floors[i],scot_two_price_floor=two_prices[i],
                             scot_three_price_floor=three_prices[i],price=prices[i],npv_m=v[i]))
    if write:
        write_rows('three_prices.csv',rows)

def main(write):
    common = [BASE] * N
    print('Portfolio NPV in GBP million, levels and transfers in real terms')
    for name,v in [('25 years fixed', F), ('20+5 indexed',V)]:
        revenue = [c+x for c,x in zip(C,v)]
        z = evaluate(common,SCENARIOS['uniform'],revenue)
        print(f'{name}: NPV {sum(v):.5f} -> {sum(z):.5f}, positive {count(v)} -> {count(z)}, Scottish break-even {threshold_scotland(v):.5%}')
    # Conditional implication of Table B3. This checks its arithmetic, and
    # does not rerun the spatial solver or independently certify Table B3.
    assert NON_LINE_COST / 199 > 4.465  # upper bound on minimum NPV from Table B3
    assert count(evaluate(common,SCENARIOS['uniform'],[v+c for v,c in zip(F,C)])) == 19
    print('Required initial surplus at 0.5% loss (before line), GBP m:',round(NON_LINE_COST/199,6))
    outcomes = sorted(enumerate_splits(),key=lambda z:z[0],reverse=True)
    assert len(outcomes) == 32767
    q, optimum = outcomes[0]
    assert minimum_mean(q-1e-7) < BASE < minimum_mean(q+1e-7)
    assert isclose(minimum_mean(q),BASE,abs_tol=1e-8)
    print(f'Checked {len(outcomes)} splits. Runner-up loss threshold {outcomes[1][0]:.5%}.')
    cases = {
        'Uniform':common,
        'By country':solve_split([i for i,s in enumerate(SCOT) if not s])[1],
        'Two Yorkshire nodes':solve_split([i for i,n in enumerate(nodes) if n in ('Creyke Beck','Osbaldwick')])[1],
        'All splits searched':optimum,
    }
    by_rule, by_site = [], []
    for name,prices in cases.items():
        z=evaluate(prices,SCENARIOS['uniform'])
        asym_price, correction = recenter(prices,[1-q for q in SCENARIOS['asymmetric']])
        alt=evaluate(asym_price,SCENARIOS['asymmetric'])
        assert abs(sum(alt)-sum(evaluate(common,SCENARIOS['asymmetric'])))<1e-6
        frozen=evaluate(prices,SCENARIOS['asymmetric'])
        assert abs(sum(z) - sum(V) + .005*sum(R)) < 1e-6
        assert all(p==pp for node,p in zip(nodes,prices) for nn,pp in zip(nodes,prices) if nn==node)
        # Rescale generation using the turbine-position sensitivity in Table B4.
        # Hold the local market capture pattern fixed. Do not refit prices.
        scales = [(v+c)/(f+c) for v,c,f in zip(field('npv_point_cf'),C,F)]
        point_price,_ = recenter(prices,scales)
        points = evaluate(point_price,SCENARIOS['uniform'],scales=scales)
        yield_sensitivity = [1 if sc else 1-.0158278/cf for sc,cf in zip(SCOT,field('cf'))]
        bias_price,_ = recenter(prices,yield_sensitivity)
        bias = evaluate(bias_price,SCENARIOS['uniform'],scales=yield_sensitivity)
        for res,mul in [(points,scales),(bias,yield_sensitivity)]:
            assert abs(sum(res)-sum(evaluate(common,SCENARIOS['uniform'],scales=mul)))<1e-6
        shifted = sum(max(p-BASE,0)*h*.995 for p,h in zip(prices,H))
        row = dict(rule=name,low_price=min(prices),high_price=max(prices),
                   loss_limit_pct=100*margin(prices),pv_shifted_m=shifted,
                   npv_uniform_m=sum(z),positive_uniform=count(z),min_npv_m=min(z),
                   positive_scottish_5pct=count(alt),npv_scottish_5pct_m=sum(alt),
                   recenter_shift_per_mwh=-correction,positive_frozen=count(frozen),npv_frozen_m=sum(frozen),
                   positive_turbine_yield=count(points),positive_english_bias=count(bias))
        print(name, {k:round(v,6) for k,v in row.items() if k!='rule'})
        by_rule.append(row)
        for i in range(N):
            by_site.append(dict(rule=name,site=ids[i],station=nodes[i],price=prices[i],
                                loss_limit_pct=100*(1-C[i]/(R[i]+H[i]*(prices[i]-BASE))),
                                npv_uniform_m=z[i],npv_scottish_5pct_m=alt[i],
                                npv_turbine_yield_m=points[i],npv_english_bias_m=bias[i],
                                price_scottish_5pct=asym_price[i],price_turbine_yield=point_price[i],
                                price_english_bias=bias_price[i],npv_frozen_scottish_5pct_m=frozen[i]))
    assert [r['positive_uniform'] for r in by_rule]==[17,18,20,20]
    assert [r['positive_scottish_5pct'] for r in by_rule]==[16,17,19,17]
    assert [r['positive_english_bias'] for r in by_rule]==[9,9,10,12]
    assert [s for s,p in zip(ids,optimum) if p<BASE]==['N01','N04','N05','N06']
    if write:
        write_rows('rules.csv',by_rule)
        write_rows('projects.csv',by_site)
    band_test(write)
    print('All arithmetic and optimisation checks passed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true',help='Write the three tables in results/ beside this file.')
    main(parser.parse_args().write)
