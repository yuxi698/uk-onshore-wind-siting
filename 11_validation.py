"""Spatial blocking test for the seasonal model. No national calibration target is used for fitting here."""

from config import ROOT, OUT
import pandas as pd
import numpy as np
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from wind_model import capacity_factor, to_height, NEW_HUB

p = OUT / "final"
p.mkdir(exist_ok=True)
d = pd.read_csv(ROOT / "farm_samples.csv")
raw = to_height(d[["v0", "v1", "v2", "v3"]].to_numpy(), 10, NEW_HUB)
obs = d.observed.to_numpy()
xy = d[["east", "north"]].to_numpy() / 1000


def predict(beta):
    return 100 * capacity_factor(raw * beta).mean(axis=1)


metrics = []


def test(width, buffer, omit=False):
    use = (d.neso != "TRALORG").to_numpy() if omit else np.ones(len(d), bool)
    group = np.floor(xy / width).astype(int)
    key = group[:, 0] * 100 + group[:, 1]
    rows = []
    for k in sorted(set(key[use])):
        held = (key == k) & use
        sep = cdist(xy, xy[held]).min(axis=1)
        train = (key != k) & use & (sep > buffer)
        assert not (held & train).any() and sep[train].min() > buffer
        scale = brentq(lambda b: predict(b)[train].mean() - obs[train].mean(), 0.3, 3.0)
        for j in np.where(held)[0]:
            rows.append(
                dict(
                    neso=d.neso[j],
                    block=k,
                    x=xy[j, 0],
                    y=xy[j, 1],
                    train_n=train.sum(),
                    separation=sep[train].min(),
                    beta=scale,
                    observed=obs[j],
                    predicted=predict(scale)[j],
                    null=obs[train].mean(),
                    error=predict(scale)[j] - obs[j],
                )
            )
    t = pd.DataFrame(rows)
    assert len(t) == use.sum() and t.neso.is_unique
    metrics.append(
        dict(
            width=width,
            buffer=buffer,
            omit_tralorg=omit,
            n=len(t),
            blocks=t.block.nunique(),
            train_min=t.train_n.min(),
            train_max=t.train_n.max(),
            nearest=t.separation.min(),
            mae=t.error.abs().mean(),
            rmse=np.sqrt((t.error**2).mean()),
            bias=t.error.mean(),
            r=t.observed.corr(t.predicted),
            null_mae=(t.observed - t.null).abs().mean(),
            null_rmse=np.sqrt(((t.observed - t.null) ** 2).mean()),
            med=t.error.abs().median(),
        )
    )
    return t


t = test(100, 50)
t.to_csv(p / "holdout.csv", index=False)
for a, b in [(50, 50), (150, 50), (100, 0), (100, 100)]:
    test(a, b)
test(100, 50, True)
v = pd.DataFrame(metrics)
v.to_csv(p / "validation.csv", index=False)
print(v.round(3).to_string(index=False))
print(
    t.loc[t.error.abs().nlargest(5).index, ["neso", "observed", "predicted", "error"]]
    .round(2)
    .to_string(index=False)
)
