"""Compare whole-catalogue ranking methods and test a time-varying yield.

A positive financial margin is assessed after the initial engineering screens.
The principal TOPSIS comparison changes only the order, retaining exactly the
original number of eligible variants. Catalogue IDs identify individual land sets.
"""

import importlib
from config import OUT, TAB
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from scipy.optimize import brentq

a = importlib.import_module("15_portfolios")
p = OUT / "comparison"
p.mkdir(exist_ok=True)
a.q = p
cells = np.load(a.p / "cells.npy")
base = pd.read_csv(OUT / "recommended" / "portfolio.csv")
keys = pd.read_csv(TAB / "03_ahp_weights.csv").key
L = np.load(OUT / "layers.npz")
X = np.stack([L["s_" + k].ravel()[cells].mean(axis=1, dtype=float) for k in keys], axis=1)
assert np.isfinite(X).all() and X.min() >= 1 - 1e-5 and X.max() <= 5.00001
M = pd.read_csv(TAB / "03_ahp_matrix.csv", index_col=0).to_numpy()
iu = np.triu_indices(7, 1)
M.T[iu] = 1 / M[iu]
w = (M / M.sum(axis=0)).mean(axis=1)
assert np.max(np.abs(X @ w - a.base.mean_score.to_numpy())) < 0.0001
V = X * w / np.linalg.norm(X, axis=0)
dneg = np.linalg.norm(V - V.min(axis=0), axis=1)
dpos = np.linalg.norm(V.max(axis=0) - V, axis=1)
topsis = dneg / (dneg + dpos)
orig = a.m.copy()
pool = orig[(orig.n6_250 >= 119) & (orig.safe > 0)].copy()
pool["topsis"] = topsis[pool.id]
pool["ahp"] = pool.mean_score
pool["rank_T"] = pool.topsis.rank(method="min", ascending=False)
pool["rank_A"] = pool.ahp.rank(method="min", ascending=False)
k = int((pool.ahp >= 3).sum())
assert k == 8895
pool["retained_T"] = False
rank = pool.sort_values(["topsis", "id"], ascending=[False, True])
pool.loc[rank.head(k).index, "retained_T"] = True
pool["retained_A"] = pool.ahp >= 3
pool["proposed"] = pool.id.isin(base.id)
pool[["id", "ahp", "topsis", "rank_A", "rank_T", "retained_A", "retained_T", "proposed"]].to_csv(
    p / "rankings.csv", index=False
)
pd.DataFrame(
    [
        dict(
            fixed=len(X),
            preference_pool=len(pool),
            kept=k,
            common=(pool.retained_A & pool.retained_T).sum(),
            rho=spearmanr(pool.ahp, pool.topsis).statistic,
            threshold=rank.iloc[k - 1].topsis,
            reference_pass=(pool.retained_T & pool.proposed).sum(),
        )
    ]
).to_csv(p / "rank_audit.csv", index=False)
print(pd.read_csv(p / "rank_audit.csv").to_string(index=False))
a.m = orig[orig.id.isin(pool.loc[pool.retained_T, "id"])].copy()
a.m["topsis"] = topsis[a.m.id]
opt = a.solve("matched", score=0, zone=6, extra="safe>0")
print("IDs lost", set(base.id) - set(opt.id), "gained", set(opt.id) - set(base.id))
# 0.5 has geometric meaning in the normalised space but need not admit the
# same number of options as the AHP midpoint.
a.m = orig[topsis[orig.id] >= 0.5].copy()
a.m["topsis"] = topsis[a.m.id]
a.solve("midpoint", score=0, zone=6, extra="safe>0")
a.m = orig.copy()
periods = np.arange(1, 26)


def ann(d):
    return np.sum((1 - d) ** (periods - 1) / 1.076**periods)


def value(d):
    return base.safe.sum() + 0.07224 * base.gen_gwh.sum() * (ann(d) - ann(0))


limit = brentq(value, 0, 0.08)
scenarios = []
for loss in [0, 0.005, 0.01, 0.016, limit]:
    delta = ann(loss) - ann(0)
    r = base.safe + 0.07224 * base.gen_gwh * delta
    scenarios.append(
        dict(
            decline=loss,
            npv_m=r.sum(),
            n_positive=(r > 1e-6).sum(),
            loss_m=base.safe.sum() - r.sum(),
            lcoe=72.24 - r.sum() * 1000 / (base.gen_gwh.sum() * ann(loss)),
        )
    )
pd.DataFrame(scenarios).to_csv(p / "ageing.csv", index=False)
print(pd.DataFrame(scenarios))
for loss, case in [(0.005, "mild"), (0.01, "one_pct"), (0.016, "historical")]:
    a.m["age_value"] = a.m.safe + 0.07224 * 4380 * a.m.cf * (ann(loss) - ann(0))
    a.solve(case, zone=6, extra="age_value>0", target="age_value")

# At a tighter screen the same quota matters. Count bounds are valid even
# when the 20-slot profit model is infeasible. Never value arbitrary count sets.
ks = int((pool.ahp >= 3.25).sum())
a.m = orig[orig.id.isin(rank.head(ks).id)].copy()
a.m["topsis"] = topsis[a.m.id]
a.solve("strict_topsis", score=0, zone=6, extra="safe>0")
a.m = orig.copy()
a.solve("strict_ahp", score=3.25, zone=6, extra="safe>0")
print("strict common", len(set(rank.head(ks).id) & set(pool.loc[pool.ahp >= 3.25, "id"])))

