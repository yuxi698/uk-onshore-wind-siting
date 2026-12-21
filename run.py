"""Reproduce the connected 10 GW study from frozen inputs. See README.md."""

from pathlib import Path
import argparse, hashlib, zipfile, os, sys, time, subprocess

base = Path(__file__).resolve().parent
out = base / "outputs"
final = out / "final"
ap = argparse.ArgumentParser()
ap.add_argument("--check", action="store_true", help="Verify an existing run only")
ap.add_argument(
    "--from-step", type=int, default=1, help="Resume a previous run, e.g. --from-step 10"
)
opt = ap.parse_args()


def run():
    z = base / "inputs.zip"
    if (
        hashlib.sha256(z.read_bytes()).hexdigest()
        != "2e80da9c39220dea3250c1cbd3be01970e0d1ac506ded55c8c71aa23d509cd73"
    ):
        raise RuntimeError("The public input archive has changed.")
    for a, b in [(z, base), (base / "screening.zip", out)]:
        with zipfile.ZipFile(a) as data:
            for f in data.namelist():
                if not (b / f).is_file():
                    data.extract(f, b)
    env = dict(
        os.environ,
        PYTHONUTF8="1",
        PYTHONDONTWRITEBYTECODE="1",
        MPLBACKEND="Agg",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MPLCONFIGDIR=str(out / "cache" / "mpl"),
        NUMBA_CACHE_DIR=str(out / "cache" / "numba"),
    )
    (out / "logs").mkdir(parents=True, exist_ok=True)
    for n in [
        1,
        3,
        4,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
    ]:
        if n < opt.from_step:
            continue
        file = next(base.glob(f"{n:02d}_*.py"))
        print("Running", file.name, flush=True)
        start = time.time()
        r = subprocess.run(
            [sys.executable, "-u", file.name],
            cwd=base,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        log = r.stdout.decode("utf8", errors="replace")
        for old, new in [
            (str(base), "."),
            (str(Path.home()), "<user>"),
            (str(Path(sys.prefix)), "<environment>"),
        ]:
            log = log.replace(old, new)
        (out / "logs" / (file.stem + ".txt")).write_text(log.replace("\r\n", "\n"), encoding="utf8")
        if r.returncode:
            raise RuntimeError(log[-2200:])
        print(f"Completed in {time.time() - start:.1f} seconds.", flush=True)


def check():
    import numpy as np
    import pandas as pd
    from scipy.ndimage import label
    from scipy.spatial.distance import pdist

    t = pd.read_csv(final / "portfolio.csv")
    cells = np.load(final / "final_cells.npz")
    assert t.site.is_unique and len(t) == 20 and t.zone.value_counts().max() <= 4
    assert pdist(t[["row", "col"]]).min() >= 20
    assert np.array_equal(t.site, cells["site"]) and cells["cells"].shape == (20, 100)
    assert np.unique(cells["cells"]).size == 2000
    valid = np.load(out / "layers.npz")["avail"]
    for row, ix in zip(t.itertuples(), cells["cells"]):
        r, x = np.unravel_index(ix, valid.shape)
        assert valid[r, x].all() and ((r - row.row) ** 2 + (x - row.col) ** 2 <= 100).all()
        m = np.zeros((21, 21), bool)
        m[r - row.row + 10, x - row.col + 10] = True
        assert label(m)[1] == 1
        npv = -row.capex_m + sum(
            (row.rev_m - 19.95 - (15.95 if i == 25 else 0)) / 1.076**i for i in range(1, 26)
        )
        assert abs(npv - row.node_npv) < 1e-4
    assert (t[t.site.str.startswith("R")].node_npv > 0).sum() == 4
    assert abs(t.gen_gwh.sum() - 30089.724) < 0.2 and abs(t.node_npv.sum() - 1404.6195) < 0.25
    v = pd.read_csv(final / "holdout.csv")
    assert len(v) == 45 and v.neso.is_unique and v.separation.min() > 50
    assert len(pd.read_csv(final / "paired_draws.csv")) == 10000
    assert len(list((final / "figures").glob("*.png"))) >= 7
    assert len(pd.read_csv(final / "welsh_alternatives.csv")) == 494
    assert set(t.site[t.node_npv < 0]) == {"C20"}
    assert (
        abs(
            pd.read_csv(final / "simulation.csv", index_col=0).loc["difference", "positive"]
            - 0.8371
        )
        < 0.001
    )
    q = out / "recommended"
    t = pd.read_csv(q / "portfolio.csv")
    cells = np.load(q / "final_cells.npz")
    assert (
        len(t) == 20
        and t.id.is_unique
        and t.zone.value_counts().max() == 6
        and t.station.value_counts().max() == 2
    )
    assert t.n6_250.min() >= 119 and t.safe.min() > 0 and t.mean_score.min() >= 3
    assert (t[["same_nation", "same_zone", "complete_A", "complete_C"]] == 100).all().all()
    assert pdist(t[["row", "col"]]).min() > 20 and np.unique(cells["cells"]).size == 2000
    assert np.array_equal(t.site, cells["site"])
    layout = pd.read_csv(q / "layout.csv")
    assert len(layout) == 2380 and layout.rotor_clear.all() and layout.uprn_m_capped.min() >= 250
    assert pdist(layout[["x", "y"]]).min() >= 600
    for row, ix in zip(t.itertuples(), cells["cells"]):
        r, x = np.unravel_index(ix, valid.shape)
        assert valid[r, x].all() and ((r - row.row) ** 2 + (x - row.col) ** 2 <= 100).all()
        m = np.zeros((21, 21), bool)
        m[r - row.row + 10, x - row.col + 10] = True
        assert label(m)[1] == 1
        z = layout[layout.site == row.site]
        assert len(z) == 119 and np.isin((1229 - z.y // 1000) * 660 + z.x // 1000, ix).all()
        cash = -row.capex_m + sum(
            (row.rev_m - 19.95 - (15.95 if i == 25 else 0)) / 1.076**i for i in range(1, 26)
        )
        assert abs(cash - row.node_npv) < 1e-4
    assert abs(t.node_npv.sum() - 1662.978) < 0.1 and abs(t.gen_gwh.sum() - 30807.606) < 0.2
    stats = pd.read_csv(q / "certificates.csv").set_index("case")
    assert len(stats) == 18 and (stats.bound - stats.attained).abs().max() < 0.001
    assert list(stats.loc[["four_positive", "five_positive", "recommended"], "count"]) == [
        18,
        19,
        20,
    ]
    assert abs(stats.at["recommended", "attained"] - t.node_npv.sum()) < 0.001
    assert (
        len(pd.read_csv(q / "paired_draws.csv")) == 10000
        and len(pd.read_csv(q / "english.csv")) == 21
    )
    assert (pd.read_csv(q / "stress_sites.csv").stress_m > 0).sum() == 11
    assert len(list((q / "figures").glob("*.png"))) >= 6
    e = out / "evidence"
    updated = pd.read_csv(e / "layout.csv")
    assert updated.groupby("site").size().eq(119).all() and len(updated) == 2380
    assert pdist(updated[["x", "y"]]).min() >= 600 and updated.spa_clear_m.min() > 1000
    assert (
        len(
            updated.merge(
                pd.read_csv(base / "eligible_points.csv"), how="inner", validate="one_to_one"
            )
        )
        == 2380
    )
    for site, idx in zip(cells["site"], cells["cells"]):
        m = updated[updated.site == site]
        assert np.isin((1229 - m.y // 1000) * 660 + m.x // 1000, idx).all()
    ctx = pd.read_csv(e / "context.csv")
    assert ctx.hh500.sum() == 0 and ctx.km.min() > 1
    panel = pd.read_csv(e / "validation_panel.csv")
    assert len(panel) == 79 and (panel.min_sep.dropna() > 50).all()
    assert len(pd.read_csv(e / "price_sites.csv")) == 20
    support = (
        pd.read_csv(e / "support.csv")
        .query("revenue == 'merchant'")
        .set_index(["years_paid", "rule"])
    )
    assert abs(support.at[(25, "pooled"), "annual_m"] - 115.339) < 0.001
    assert abs(support.at[(25, "separate"), "annual_m"] - 138.813) < 0.001
    assert abs(support.at[(20, "pooled"), "annual_m"] - 125.969) < 0.001
    assert abs(pd.read_csv(e / "price_sites.csv").merchant.sum() + 1274.48) < 0.1
    assert abs(pd.read_csv(e / "boundary.csv").iloc[0].loss - 0.2949) < 0.001
    assert (pd.read_csv(e / "wake.csv").npv_point_cf > 0).sum() == 20
    assert len(list((e / "figures").glob("*.png"))) >= 4
    ctx = out / "context"
    wind = pd.read_csv(ctx / "stages.csv").query("type == 'Onshore'")
    assert wind.records.sum() == 1509 and wind.located.sum() == 1504 and wind.reported.sum() == 1419
    assert abs((wind.known_MW - wind.mapped_MW).sum() - 382.3) < 0.001
    tests = pd.read_csv(ctx / "sensitivity.csv")
    dates = ["stage", "km", "shift_e", "shift_n"]
    assert len(tests) == 48 and len(list(ctx.glob("*.png"))) == 3
    register = pd.read_csv(ctx / "onshore.csv")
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
    r = out / "robustness"
    pref = pd.read_csv(r / "preferences.csv")
    assert pref.site.tolist() == t.site.tolist() and pref.pass_count.min() == 300
    assert set(pref.loc[pref.social < 3, "site"]) == {"N14", "N19"}
    alt = pd.read_csv(r / "social.csv")
    assert set(alt.id) - set(t.id) == {16276, 18818}
    assert abs(t.safe.sum() - alt.safe.sum() - 10.0347) < 0.001
    tests = pd.read_csv(r / "certificates.csv").set_index("case")
    assert len(tests) == 6 and (tests.bound - tests.attained).abs().max() < 0.001
    assert abs(tests.at["union", "bound"] - t.safe.sum()) < 0.001
    assert set(pd.read_csv(r / "union.csv").id) == set(t.id)
    loc = pd.read_csv(ctx / "external_locations.csv")
    assert len(loc) == 5 and loc.easting_m.notna().sum() == 4
    assert loc.km_to_selected_cell.min() > 13
    b = out / "comparison"
    cert = pd.read_csv(b / "certificates.csv").set_index("case")
    assert len(cert) == 7 and max(abs(cert.bound - cert.attained)) < 0.001
    assert list(cert.loc[["strict_ahp", "strict_topsis", "mild", "historical"], "count"]) == [
        17,
        19,
        12,
        5,
    ]
    for case in ("matched", "midpoint"):
        assert set(pd.read_csv(b / (case + ".csv")).id) == set(t.id)
    scores = pd.read_csv(b / "rankings.csv")
    assert len(scores) == 8951 and (scores.retained_A & scores.retained_T).sum() == 8882
    ages = pd.read_csv(b / "ageing.csv")
    assert abs(ages.iloc[-1].decline - 0.0085007) < 1e-6 and abs(ages.iloc[-1].npv_m) < 0.001
    demand = (
        pd.read_csv(b / "peak.csv")
        .query("scale=='half_hour' and share==0.05 and load=='adjusted'")
        .iloc[0]
    )
    assert (
        demand.n == 876
        and abs(demand.wind - 0.4431) < 0.0001
        and abs(demand.solar - 0.0748) < 0.0001
    )
    joint = pd.read_csv(b / "joint.csv")
    assert (joint.n == 17409).all() and abs(joint.merchant_m.iloc[1] + 4213.112) < 0.01
    decision = pd.read_csv(b / "decisions.csv")
    assert len(decision) == 1608 and decision.recorded.sum() == 1125 and decision.mw.max() == 443
    repair = pd.read_csv(b / "repair.csv")
    assert len(repair) == 12 and repair.placed.min() == 119 and repair.min_m.min() >= 600
    mesh = pd.read_csv(b / "mesh_summary.csv")
    assert list(mesh.all_pass) == [1, 3, 2, 0, 0]
    test = np.load(b / "n20_repair.npz")
    assert pdist(test["initial"]).min() < 600 and pdist(test["revised"]).min() >= 600
    assert len(list(b.glob("*.png"))) == 3
    print(
        "Verified UK planning evidence, TOPSIS, ageing, peak output, network stress and mesh tests."
    )
    print("Verified the register, 24 matched spatial tests and the preference bounds.")
    print(
        "Verified the refined layout, household and bird screens, panel, prices and boundary tests."
    )
    print("Verified allocation, cash flows, turbine spacing, transfer checks and solver bounds.")
    print(
        f"Generation {t.gen_gwh.sum() / 1000:.4f} TWh. NPV {t.node_npv.sum():.2f} million GBP. Positive projects {(t.node_npv > 0).sum()}."
    )
    print(
        "Use outputs/evidence/layout.csv for the refined layout and outputs/recommended/portfolio.csv for benchmark values."
    )


if __name__ == "__main__":
    if not opt.check:
        run()
    check()

