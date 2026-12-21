"""Independent regression checks for the published 2026 snapshot.

The exchange, allocation and refined layout are distinct outputs (Appendices B.2–B.11).
NPVs are in millions of real pounds. Grid rows run north to south.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.spatial.distance import pdist

RADIUS_KM = 10
PROJECTS = 20
AREA_CELLS = 100
TURBINES = 119
OPERATING_M = 19.95
DECOMMISSIONING_M = 15.95
RATE = 0.076
LIFE = 25


def check_footprints(folder, portfolio, eligible):
    """Test land, four-neighbour connectivity and discounted cash flow for each project."""
    with np.load(folder / "final_cells.npz") as data:
        assert np.array_equal(portfolio.site, data["site"])
        footprints = data["cells"]
    assert footprints.shape == (PROJECTS, AREA_CELLS)
    assert np.unique(footprints).size == footprints.size, "Overlapping footprints"
    for project, indices in zip(portfolio.itertuples(), footprints, strict=True):
        rows, cols = np.unravel_index(indices, eligible.shape)
        dy, dx = rows - project.row, cols - project.col
        assert eligible[rows, cols].all(), project.site
        assert (dy**2 + dx**2 <= RADIUS_KM**2).all(), project.site
        mask = np.zeros((2 * RADIUS_KM + 1,) * 2, dtype=bool)
        mask[dy + RADIUS_KM, dx + RADIUS_KM] = True
        assert label(mask)[1] == 1, f"Disconnected footprint at {project.site}"
        income = project.rev_m - OPERATING_M
        npv = sum(income / (1 + RATE) ** year for year in range(1, LIFE + 1))
        npv -= project.capex_m + DECOMMISSIONING_M / (1 + RATE) ** LIFE
        assert abs(npv - project.node_npv) < 1e-4, f"Cash flow mismatch at {project.site}"
    return dict(zip(portfolio.site, footprints, strict=True))


def check_layout(layout, footprints, grid_shape):
    """Check turbine counts, global spacing and cell membership in British National Grid metres."""
    height, width = grid_shape
    assert set(layout.site) == set(footprints)
    assert len(layout) == PROJECTS * TURBINES
    assert pdist(layout[["x", "y"]]).min() >= 600
    for site, group in layout.groupby("site"):
        assert len(group) == TURBINES, site
        rows, cols = height - 1 - group.y // 1000, group.x // 1000
        assert rows.between(0, height - 1).all() and cols.between(0, width - 1).all()
        assert np.isin(rows * width + cols, footprints[site]).all(), site


def check_exchange(final, eligible):
    """Reconcile the four nearest-line losses with the five GSP losses in Table 3."""
    start = pd.read_csv(final / "original.csv")
    replaced = {"C11", "C12", "C15", "C18"}
    assert set(start.site[start.npv < 0]) == replaced
    assert set(start.site[start.node_npv < 0]) == replaced | {"C20"}
    retained = start.set_index("site").loc["C20"]
    assert round(retained.npv, 2) == 7.67 and round(retained.node_npv, 2) == -17.07
    exchange = pd.read_csv(final / "portfolio.csv")
    assert set(start.site) - set(exchange.site) == replaced
    assert round(exchange.node_npv.sum() - start.node_npv.sum()) == 478
    assert exchange.site.is_unique and len(exchange) == PROJECTS
    assert exchange.zone.value_counts().max() <= 4
    assert pdist(exchange[["row", "col"]]).min() >= 20
    check_footprints(final, exchange, eligible)
    assert (exchange[exchange.site.str.startswith("R")].node_npv > 0).sum() == 4
    assert (
        abs(exchange.gen_gwh.sum() - 30089.724) < 0.2
        and abs(exchange.node_npv.sum() - 1404.6195) < 0.25
    )
    holdout = pd.read_csv(final / "holdout.csv")
    assert len(holdout) == 45 and holdout.neso.is_unique and holdout.separation.min() > 50
    assert len(pd.read_csv(final / "paired_draws.csv")) == 10000
    assert len(list((final / "figures").glob("*.png"))) >= 7
    assert len(pd.read_csv(final / "welsh_alternatives.csv")) == 494
    assert set(exchange.site[exchange.node_npv < 0]) == {"C20"}
    assert (
        abs(
            pd.read_csv(final / "simulation.csv", index_col=0).loc["difference", "positive"]
            - 0.8371
        )
        < 0.001
    )


def check_allocation(folder, eligible):
    """Check the optimal twenty, including the initial turbine lattice and solver certificates."""
    projects = pd.read_csv(folder / "portfolio.csv")
    footprints = check_footprints(folder, projects, eligible)
    assert projects.site.tolist() == [f"N{i:02d}" for i in range(1, PROJECTS + 1)]
    assert projects.id.is_unique and projects.zone.value_counts().max() == 6
    assert projects.station.value_counts().max() == 2
    assert projects.n6_250.min() >= TURBINES and projects.safe.min() > 0
    assert projects.mean_score.min() >= 3
    assert (
        (projects[["same_nation", "same_zone", "complete_A", "complete_C"]] == AREA_CELLS)
        .all()
        .all()
    )
    assert pdist(projects[["row", "col"]]).min() > 20
    initial = pd.read_csv(folder / "layout.csv")
    assert initial.rotor_clear.all() and initial.uprn_m_capped.min() >= 250
    check_layout(initial, footprints, eligible.shape)
    assert (
        abs(projects.node_npv.sum() - 1662.978) < 0.1
        and abs(projects.gen_gwh.sum() - 30807.606) < 0.2
    )
    stats = pd.read_csv(folder / "certificates.csv").set_index("case")
    assert len(stats) == 18 and (stats.bound - stats.attained).abs().max() < 0.001
    assert list(stats.loc[["four_positive", "five_positive", "recommended"], "count"]) == [
        18,
        19,
        20,
    ]
    assert abs(stats.at["recommended", "attained"] - projects.node_npv.sum()) < 0.001
    assert (
        len(pd.read_csv(folder / "paired_draws.csv")) == 10000
        and len(pd.read_csv(folder / "english.csv")) == 21
    )
    assert (pd.read_csv(folder / "stress_sites.csv").stress_m > 0).sum() == 11
    assert len(list((folder / "figures").glob("*.png"))) >= 6
    return projects, footprints


def check_evidence(base, folder, footprints, shape):
    """Check the refined layout, withheld observations, market prices and delivery risk."""
    updated = pd.read_csv(folder / "layout.csv")
    check_layout(updated, footprints, shape)
    assert updated.spa_clear_m.min() > 1000
    candidates = pd.read_csv(base / "eligible_points.csv")
    assert len(updated.merge(candidates, validate="one_to_one")) == len(updated)
    # Recalculate all distances independently of the layout helper.
    from scipy.spatial.distance import cdist

    active = pd.read_csv(base / "onshore.csv")
    active = active.loc[
        active.detail.isin(["Operational", "Under Construction", "Awaiting Construction"])
    ].dropna(subset=["easting_m", "northing_m"])
    assert len(active) == 1221 and active.mw.isna().sum() == 36
    radii = 1070.5 + np.sqrt(active.mw.fillna(4.2).to_numpy() / (5 * np.pi)) * 1000
    coordinates = active[["easting_m", "northing_m"]]
    gaps = cdist(updated[["x", "y"]], coordinates) - radii
    assert gaps.min() >= 0, "A rotor crosses an existing-project buffer"
    before = pd.read_csv(folder / "before_buffer.csv")
    old_gaps = cdist(before[["x", "y"]], coordinates) - radii
    rated = old_gaps[:, active.mw.notna()] + 70.5
    assert (rated.min(axis=1) < 0).sum() == 69
    moved = pd.read_csv(folder / "relocations.csv")
    assert moved.reason.value_counts().to_dict() == {
        "rated": 69,
        "rotor": 17,
        "missing capacity": 4,
    }
    assert moved.site.nunique() == 17
    unchanged = before.merge(updated, on=["site", "x", "y"], validate="one_to_one")
    assert len(unchanged) == 2290
    assert len(moved.merge(before, on=["site", "x", "y"], validate="one_to_one")) == 90
    assert (
        len(
            moved.merge(
                updated,
                left_on=["site", "new_x", "new_y"],
                right_on=["site", "x", "y"],
                validate="one_to_one",
            )
        )
        == 90
    )
    assert pdist(updated[["x", "y"]]).min() >= pdist(before[["x", "y"]]).min()
    checks = pd.read_csv(folder / "buffer_sensitivity.csv").set_index("case")
    assert checks.loc["rotor clearance", "moved"] == 90 and checks.positive.min() == 20
    assert (
        abs(
            checks.loc["rotor clearance", "point_npv_m"]
            - pd.read_csv(folder / "wake.csv").npv_point_cf.sum()
        )
        < 0.001
    )
    exposure = pd.read_csv(folder / "context.csv")
    assert exposure.hh500.sum() == 0 and exposure.km.min() > 1
    panel = pd.read_csv(folder / "validation_panel.csv")
    assert len(panel) == 79 and (panel.min_sep.dropna() > 50).all()
    assert len(pd.read_csv(folder / "price_sites.csv")) == 20
    support = (
        pd.read_csv(folder / "support.csv")
        .query("revenue == 'merchant'")
        .set_index(["years_paid", "rule"])
    )
    assert abs(support.at[(25, "pooled"), "annual_m"] - 115.502) < 0.001
    assert abs(support.at[(25, "separate"), "annual_m"] - 138.897) < 0.001
    assert abs(support.at[(20, "pooled"), "annual_m"] - 126.147) < 0.001
    assert abs(pd.read_csv(folder / "price_sites.csv").merchant.sum() + 1276.281) < 0.1
    assert abs(pd.read_csv(folder / "boundary.csv").iloc[0].loss - 0.29496) < 0.001
    assert (pd.read_csv(folder / "wake.csv").npv_point_cf > 0).sum() == 20
    assert len(list((folder / "figures").glob("*.png"))) >= 4


def check_register(out):
    """Match the register, supplementary locations and spatial concentration tests."""
    context = out / "context"
    wind = pd.read_csv(context / "stages.csv").query("type == 'Onshore'")
    assert (
        wind.records.sum() == 1509 and wind.located.sum() == 1504 and wind.reported.sum() == 1419
    )
    assert abs((wind.known_MW - wind.mapped_MW).sum() - 382.3) < 0.001
    tests = pd.read_csv(context / "sensitivity.csv")
    dates = ["stage", "km", "shift_e", "shift_n"]
    assert len(tests) == 48 and len(list(context.glob("*.png"))) == 3
    register = pd.read_csv(context / "onshore.csv")
    assert register.ref_id.is_unique and len(register) == 1509
    assert (
        len(
            register.dropna(subset=["easting_m", "northing_m"]).drop_duplicates(
                ["detail", "easting_m", "northing_m"]
            )
        )
        >= 1447
    )
    assert pd.read_csv(out / "robustness" / "substitutions.csv").common_km2.tolist() == [89, 91]
    shares = tests.pivot(index=dates, columns="type", values="occupied_pct_to_half")
    assert (shares["Onshore"] < shares["Offshore"]).all()
    for metric in ["half_cells", "count_half_cells"]:
        h = tests.pivot(index=dates, columns="type", values=metric)
        assert (h["Onshore"] > h["Offshore"]).all()
    assert list(
        tests.query("stage=='operating' and km==25 and shift_e==0 and shift_n==0")
        .sort_values("type")
        .half_cells
    ) == [8, 25]
    locations = pd.read_csv(context / "external_locations.csv")
    assert len(locations) == 5 and locations.easting_m.notna().sum() == 4
    assert locations.km_to_selected_cell.min() > 13


def check_preferences(out, projects):
    """Check the fixed catalogue against perturbations and alternative stakeholder weights."""
    folder = out / "robustness"
    pref = pd.read_csv(folder / "preferences.csv")
    assert pref.site.tolist() == projects.site.tolist() and pref.pass_count.min() == 300
    assert set(pref.loc[pref.social < 3, "site"]) == {"N14", "N19"}
    alt = pd.read_csv(folder / "social.csv")
    assert set(alt.id) - set(projects.id) == {16276, 18818}
    assert abs(projects.safe.sum() - alt.safe.sum() - 10.0347) < 0.001
    tests = pd.read_csv(folder / "certificates.csv").set_index("case")
    assert len(tests) == 6 and (tests.bound - tests.attained).abs().max() < 0.001
    assert abs(tests.at["union", "bound"] - projects.safe.sum()) < 0.001
    assert set(pd.read_csv(folder / "union.csv").id) == set(projects.id)


def check_comparisons(out, projects):
    """Check TOPSIS quotas, ageing, peak demand, planning outcomes and grid sensitivity."""
    folder = out / "comparison"
    cert = pd.read_csv(folder / "certificates.csv").set_index("case")
    assert len(cert) == 7 and max(abs(cert.bound - cert.attained)) < 0.001
    assert list(cert.loc[["strict_ahp", "strict_topsis", "mild", "historical"], "count"]) == [
        17,
        19,
        12,
        5,
    ]
    for case in ("matched", "midpoint"):
        assert set(pd.read_csv(folder / (case + ".csv")).id) == set(projects.id)
    scores = pd.read_csv(folder / "rankings.csv")
    assert len(scores) == 8951 and (scores.retained_A & scores.retained_T).sum() == 8882
    ages = pd.read_csv(folder / "ageing.csv")
    assert abs(ages.iloc[-1].decline - 0.0085007) < 1e-6 and abs(ages.iloc[-1].npv_m) < 0.001
    demand = (
        pd.read_csv(folder / "peak.csv")
        .query("scale=='half_hour' and share==0.05 and load=='adjusted'")
        .iloc[0]
    )
    assert (
        demand.n == 876
        and abs(demand.wind - 0.4431) < 0.0001
        and abs(demand.solar - 0.0748) < 0.0001
    )
    joint = pd.read_csv(folder / "joint.csv")
    assert (joint.n == 17409).all() and abs(joint.merchant_m.iloc[1] + 4215.108) < 0.01
    tech = pd.read_csv(folder / "technology.csv")
    np.testing.assert_allclose(tech.peak_05_gw, [4.43121, 2.56394], atol=1e-5)
    assert abs(-tech.equal_energy_shortfall_m.diff().iloc[1] - 98.19483) < 0.001
    decision = pd.read_csv(folder / "decisions.csv")
    assert len(decision) == 1608 and decision.recorded.sum() == 1125 and decision.mw.max() == 443
    repair = pd.read_csv(folder / "repair.csv")
    assert len(repair) == 14 and repair.placed.min() == 119 and repair.min_m.min() >= 600
    mesh = pd.read_csv(folder / "mesh_summary.csv")
    assert list(mesh.all_pass) == [1, 2, 1, 0, 0]
    test = np.load(folder / "n20_repair.npz")
    assert pdist(test["initial"]).min() < 600 and pdist(test["revised"]).min() >= 600
    assert len(list(folder.glob("*.png"))) == 3


def check_report_tables(base, projects):
    """Cross-check the public register, Table 3, the paired comparison and Appendix A.8."""
    published = pd.read_csv(base / "sites.csv").set_index("site")
    rebuilt = projects.set_index("site")
    assert published.index.equals(rebuilt.index)
    for field in ("station", "nation"):
        assert published[field].equals(rebuilt[field]), field
    for field in (
        "lat",
        "lon",
        "cf",
        "gen_gwh",
        "route_km",
        "capex_m",
        "rev_m",
        "node_npv",
        "lcoe",
    ):
        # The public register is rounded to five decimal places.
        np.testing.assert_allclose(
            published[field], rebuilt[field], rtol=0, atol=0.0000051, err_msg=field
        )
    evidence = base / "outputs/evidence"
    for name, columns in {
        "wake": {"point_cf": "point_cf", "npv_point_cf": "npv_point_cf", "wake_base": "wake_base"},
        "context": {"hh1000": "hh1000", "nearest_spa_km": "km", "median_haul_km": "haul"},
        "price_sites": {
            "price_2025": "capture",
            "indexed_npv_m": "merchant",
            "indexed_tail_npv_m": "tail",
        },
    }.items():
        table = pd.read_csv(evidence / (name + ".csv")).set_index("site").loc[published.index]
        for public, field in columns.items():
            np.testing.assert_allclose(published[public], table[field], rtol=0, atol=0.0000051)
    assert round(projects.capex_m.sum() / 1000, 2) == 18.47
    assert round(projects.rev_m.sum() / 1000, 2) == 2.23
    assert round(np.average(projects.lcoe, weights=projects.gen_gwh), 2) == 67.35
    out = base / "outputs"
    cases = pd.read_csv(out / "recommended/portfolios.csv")
    fixed = cases[cases["case"] == "GSP"].set_index("portfolio")
    assert fixed.loc[["C", "P", "N"], "positive"].tolist() == [15, 19, 20]
    simulations = pd.read_csv(out / "recommended/simulation.csv")
    central = simulations.query("series == 'difference' and scale == 30")
    assert len(central) == 1 and central.positive.item() == 0.69
    ages = pd.read_csv(out / "comparison/ageing.csv")
    assert ages.n_positive.tolist() == [20, 11, 5, 4, 7]


def check(base):
    """Verify a completed run without overwriting any results."""
    if not __debug__:
        raise RuntimeError("Run verification without -O.")
    out = base / "outputs"
    with np.load(out / "layers.npz") as layers:
        eligible = layers["avail"]
    check_exchange(out / "final", eligible)
    projects, footprints = check_allocation(out / "recommended", eligible)
    check_evidence(base, out / "evidence", footprints, eligible.shape)
    contracts = pd.read_csv(out / "evidence/contract.csv")
    assert len(contracts) == 40
    for _, sample in contracts.groupby("sampling"):
        assert (sample.fixed_m > 0).sum() == 20
        assert sample.loc[sample.tail_m <= 0, "site"].tolist() == ["N16"]
    n16 = contracts.loc[contracts.site == "N16"].set_index("sampling")
    assert abs(n16.at["rotor_locations", "required_tail_gbp_mwh"] - 71.15168) < 0.001
    assert abs(n16.at["area", "required_tail_gbp_mwh"] - 68.95406) < 0.001
    check_register(out)
    check_report_tables(base, projects)
    check_preferences(out, projects)
    check_comparisons(out, projects)
    print("Verified the register, portfolios, layouts, finance and sensitivity cases.")
    print(
        f"Generation {projects.gen_gwh.sum() / 1000:.4f} TWh. "
        f"NPV {projects.node_npv.sum():.2f} million GBP. "
        f"Positive projects {(projects.node_npv > 0).sum()}."
    )
    print("See outputs/recommended/portfolio.csv and outputs/evidence/layout.csv.")
