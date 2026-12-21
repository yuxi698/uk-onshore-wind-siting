"""Small examples that need no GIS layers or completed run."""

import importlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

import run

delivery = importlib.import_module("25_delivery")
planning = importlib.import_module("26_planning")


class PipelineTests(unittest.TestCase):
    def test_default_stages(self):
        self.assertEqual(len(run.STAGES), 25)
        self.assertEqual(run.stage_path(15).name, "15_portfolios.py")
        self.assertNotIn(2, run.STAGES)

    def test_duplicate_stage_is_an_error(self):
        with TemporaryDirectory() as temp, patch.object(run, "ROOT", Path(temp)):
            for name in ("15_portfolios.py", "15_backup.py"):
                (Path(temp) / name).touch()
            with self.assertRaisesRegex(RuntimeError, "found 2"):
                run.stage_path(15)

    def test_modified_archive_is_not_extracted(self):
        with TemporaryDirectory() as temp, patch.object(run, "ROOT", Path(temp)):
            (Path(temp) / "inputs.zip").write_bytes(b"unexpected content")
            with self.assertRaisesRegex(ValueError, "inputs.zip"):
                run.prepare_inputs()


class PlanningTests(unittest.TestCase):
    def setUp(self):
        data = pd.DataFrame(
            {
                "id": range(6),
                "country": "England",
                "mw": [1, 20, 25, 25, 5, 0.99],
                "submitted": "2015-01-01",
                "granted": ["2018-01-01", None, "2018-01-02", "2016-05-01", None, None],
                "refused": [None, "2016-01-02", None, "2016-05-01", None, None],
                "appeal_granted": [None, "2016-02-01", None, None, "2016-03-03", None],
                "appeal_refused": None,
            }
        )
        for field in ["submitted", *planning.OUTCOMES]:
            data[field] = pd.to_datetime(data[field])
        self.records = planning.classify_applications(data)

    def test_capacity_and_three_year_limits_are_inclusive(self):
        self.assertEqual(list(self.records.id), [0, 1, 2, 3, 4])
        self.assertEqual(self.records.loc[1, "band"], "20 or more")
        self.assertTrue(self.records.loc[0, "first_grant"])
        self.assertFalse(self.records.loc[2, "any_grant"])

    def test_appeal_and_tied_dates(self):
        self.assertTrue(self.records.loc[1, "first_refusal"])
        self.assertTrue(self.records.loc[1, "appealed_success"])
        self.assertFalse(self.records.loc[3, "recorded"])
        self.assertFalse(self.records.loc[4, "recorded"])
        self.assertTrue(self.records.loc[4, "any_grant"])

    def test_different_denominators(self):
        summary = planning.summary(self.records, ["country"]).loc["England"]
        self.assertEqual(summary.share, 1 / 2)
        self.assertEqual(summary.all_submissions_share, 4 / 5)


class ElectricityTests(unittest.TestCase):
    def test_embedded_supply_changes_the_peak_period(self):
        periods = pd.DataFrame(
            {
                "utc": pd.date_range("2025-01-01", periods=2, freq="30min", tz="UTC"),
                "ND": [30, 25],
                "EMBEDDED_WIND_GENERATION": [1, 2],
                "EMBEDDED_SOLAR_GENERATION": [0, 8],
                "EMBEDDED_SOLAR_CAPACITY": [10, 10],
            }
        )
        profiles = delivery.demand_profiles(periods, np.array([[3000], [4000]]))
        peaks = delivery.peak_comparison(profiles).query("scale == 'half_hour' and share == 0.05")
        self.assertEqual(peaks.wind.tolist(), [0.3, 0.4])
        self.assertEqual(peaks.solar.tolist(), [0.0, 0.8])

    def test_export_losses_use_only_matched_periods(self):
        sites = pd.DataFrame({"nation": ["Scotland"], "station": ["Example"], "node_npv": [10]})
        periods = pd.DataFrame({"Limit_MW": [100, 100, 100, np.nan], "Flow_MW": [100, 0, 110, 0]})
        power = np.full((4, 1), 100.0)
        prices = np.array([40.0, 80.0, 999.0, 999.0])
        traded = np.array([True, True, False, True])
        results = delivery.joint_stress(sites, periods, power, prices, traded, 1.0)
        control, constrained = results.iloc[0], results.iloc[1]
        self.assertEqual(control.n, 2)
        self.assertEqual(control.loss_pct, 0)
        self.assertEqual(constrained.loss_pct, 25)
        self.assertGreater(constrained.interaction_m, 0)
        self.assertAlmostEqual(control.merchant_m, 10.0)


if __name__ == "__main__":
    unittest.main()
