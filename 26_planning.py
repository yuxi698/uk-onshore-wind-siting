"""Estimate initial planning outcomes in a fixed three-year window (Table F5)."""

import numpy as np
import pandas as pd

from config import OUT, ROOT

OUTCOMES = ["granted", "refused", "appeal_granted", "appeal_refused"]
COLUMNS = [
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


def classify_applications(register):
    """Preserve uncertain decisions and exclude dates beyond three years from submission."""
    records = register.copy()
    deadline = records.submitted + pd.DateOffset(years=3)
    for field in OUTCOMES:
        records[field] = records[field].where(records[field].between(records.submitted, deadline))

    grant, refusal = records.granted, records.refused
    # Tied dates remain unresolved. An appeal grant alone cannot establish initial consent.
    records["first_grant"] = (
        grant.notna() & ((grant < refusal) | refusal.isna()) & ~(records.appeal_granted <= grant)
    )
    records["first_refusal"] = refusal.notna() & ((refusal < grant) | grant.isna())
    records["any_grant"] = grant.notna() | records.appeal_granted.notna()
    records["recorded"] = records.first_grant | records.first_refusal
    records["appealed_success"] = records.first_refusal & (records.appeal_granted > refusal)
    records["band"] = pd.cut(
        records.mw, [1, 20, np.inf], labels=["1 to below 20", "20 or more"], right=False
    )
    records["era"] = pd.cut(
        records.submitted.dt.year, [2005, 2015, 2023], labels=["2005-14", "2015-22"], right=False
    )
    return records.dropna(subset=["era", "band"])[COLUMNS].copy()


def summary(applications, keys):
    """Use known decisions for the first grant rate and all submissions for any grant."""
    counts = applications.groupby(keys, observed=True).agg(
        submissions=("id", "size"),
        grants=("first_grant", "sum"),
        refusals=("first_refusal", "sum"),
        decisions=("recorded", "sum"),
        appeal_wins=("appealed_success", "sum"),
        any_grant=("any_grant", "sum"),
        largest=("mw", "max"),
    )
    counts["unresolved"] = counts.submissions - counts.decisions
    counts["share"] = counts.grants / counts.decisions
    counts["all_submissions_share"] = counts.any_grant / counts.submissions
    return counts


def main():
    output = OUT / "comparison"
    output.mkdir(exist_ok=True)
    register = pd.read_csv(ROOT / "planning_gb.csv", parse_dates=["submitted", *OUTCOMES])
    assert register.id.is_unique and len(register) == 2390
    applications = classify_applications(register)
    applications.to_csv(output / "decisions.csv", index=False)
    for name, keys in [
        ("country", ["era", "country", "band"]),
        ("size", ["era", "band"]),
        ("pooled", ["band"]),
    ]:
        counts = summary(applications, keys)
        counts.to_csv(output / f"planning_{name}.csv")
        print(counts.round(3).to_string())
    print("Recorded 500 MW or larger", (applications.mw >= 500).sum())


if __name__ == "__main__":
    main()
