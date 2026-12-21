"""A GB planning register check on the external validity of a 500 MW search.

Use a fixed observation horizon. Missing decisions stay visible. Status today
can conflate initial refusals and later decisions. Dates allow a limited audit.
"""

import pandas as pd
import numpy as np
from config import OUT, ROOT

q = OUT / "comparison"
q.mkdir(exist_ok=True)
r = pd.read_csv(
    ROOT / "planning_gb.csv",
    parse_dates=["submitted", "granted", "refused", "appeal_granted", "appeal_refused"],
)
assert r.id.is_unique and len(r) == 2390
r["year"] = r.submitted.dt.year
for col in ["granted", "refused", "appeal_granted", "appeal_refused"]:
    r.loc[(r[col] < r.submitted) | (r[col] > r.submitted + pd.DateOffset(years=3)), col] = pd.NaT
# An appeal grant cannot stand in for the original recorded decision.
r["first_grant"] = (
    r.granted.notna()
    & ((r.granted < r.refused) | r.refused.isna())
    & ~(r.appeal_granted <= r.granted)
)
r["first_refusal"] = r.refused.notna() & ((r.refused < r.granted) | r.granted.isna())
r["any_grant"] = r.granted.notna() | r.appeal_granted.notna()
r["recorded"] = r.first_grant | r.first_refusal
r["appealed_success"] = r.first_refusal & (r.appeal_granted > r.refused)
r["band"] = pd.cut(r.mw, [1, 20, np.inf], labels=["1 to below 20", "20 or more"], right=False)
r["era"] = pd.cut(r.year, [2005, 2015, 2023], labels=["2005-14", "2015-22"], right=False)
sub = r.dropna(subset=["era", "band"]).copy()
sub[
    [
        "id",
        "era",
        "country",
        "band",
        "mw",
        "first_grant",
        "first_refusal",
        "recorded",
        "any_grant",
        "appealed_success",
    ]
].to_csv(q / "decisions.csv", index=False)


def summary(keys):
    s = sub.groupby(keys, observed=True).agg(
        submissions=("id", "size"),
        grants=("first_grant", "sum"),
        refusals=("first_refusal", "sum"),
        decisions=("recorded", "sum"),
        appeal_wins=("appealed_success", "sum"),
        any_grant=("any_grant", "sum"),
        largest=("mw", "max"),
    )
    s["unresolved"] = s.submissions - s.decisions
    s["share"] = s.grants / s.decisions
    s["all_submissions_share"] = s.any_grant / s.submissions
    return s


for tag, keys in [
    ("country", ["era", "country", "band"]),
    ("size", ["era", "band"]),
    ("pooled", ["band"]),
]:
    tab = summary(keys)
    tab.to_csv(q / ("planning_" + tag + ".csv"))
    print(tab.round(3).to_string())
print("Recorded 500MW+", (sub.mw >= 500).sum())
