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


class PipelineTests(unittest.TestCase):
    def test_default_stages(self):
        self.assertEqual(len(run.STAGES), 25)
        self.assertEqual(run.stage_path(run.STAGES[-1]).name, "29_contract.py")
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


class ClearanceTests(unittest.TestCase):
    def test_distant_large_circle_can_control(self):
        from wind_clearance import clearance

        circles = pd.DataFrame(
            {"easting_m": [0, 4000], "northing_m": [0, 0], "radius_m": [1000, 2600]}
        )
        gap, idx = clearance(pd.DataFrame({"x": [1500], "y": [0]}), circles)
        self.assertEqual(idx.item(), 1)
        self.assertEqual(gap.item(), -100)

    def test_unknown_capacity_and_rotor_are_distinct(self):
        from wind_clearance import wind_circles

        farms = pd.DataFrame(
            {
                "detail": ["Operational", "Awaiting Construction", "Refused"],
                "mw": [1, np.nan, 5],
                "easting_m": [1, 2, 3],
                "northing_m": [1, 2, 3],
            }
        )
        self.assertEqual(len(wind_circles(farms)), 1)
        rotors = wind_circles(farms, 4.2, 70.5)
        self.assertEqual(len(rotors), 2)
        self.assertAlmostEqual(rotors.radius_m.iloc[1], 1070.5 + 1000 * np.sqrt(4.2 / (5 * np.pi)))

    def test_repair_preserves_valid_positions_and_pitch(self):
        from wind_clearance import relocate

        farms = pd.DataFrame(
            {"easting_m": [0], "northing_m": [0], "radius_m": [500], "ref_id": [99]}
        )
        options = pd.DataFrame({"site": ["A"] * 4, "x": [0, 1000, 500, -1000], "y": [0] * 4})
        result, moves, _ = relocate(options.iloc[:2], options, farms)
        self.assertEqual(result.x.tolist(), [-1000, 1000])
        self.assertEqual(len(moves), 1)
        with self.assertRaises(ValueError):
            relocate(options.iloc[:2], options.iloc[:3], farms)


if __name__ == "__main__":
    unittest.main()
