from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import subprocess
import sys
import unittest

import numpy as np
import pandas as pd

from diagnose import analyze, compare_mix


def config(**overrides):
    cfg = dict(timestamp="ts", actual="y", prediction="pred", mode="mode",
               regime_value="setpoint", cuts=[30, 50, 70], strata=None,
               features=["temperature"], compare=["alt"], timezone="Asia/Tokyo",
               reference=["2020-01-01", "2020-01-02"], recent=["2020-01-02", "2020-01-03"],
               target_mae=.8, min_n=3, pair_minutes=120)
    return SimpleNamespace(**(cfg | overrides))


def data():
    return pd.DataFrame({
        "ts": ["2020-01-01 00:00", "2020-01-01 02:00", "2020-01-01 04:00",
               "2020-01-02 00:00", "2020-01-02 02:00", "2020-01-02 06:00",
               "2020-01-03 00:00"],
        "mode": ["L", "M", "M", "M", "M", "H", "H"],
        "setpoint": [25, 50, 50, 50, 50, 75, 75],
        "y": [10, 10, "invalid", 10, 10, 10, 10],
        "pred": [11, 12, 12, 13, 13, 14, 99],
        "alt": [11, 12, 12, 12, np.nan, 12, 99],
        "temperature": [20, 22, 22, 23, 23, 24, 24],
    })


class DiagnoseTests(unittest.TestCase):
    def test_mix_only(self):
        z = pd.DataFrame([("L", "reference", 1), ("L", "reference", 1),
                          ("H", "reference", 3), ("L", "recent", 1),
                          ("H", "recent", 3), ("H", "recent", 3)],
                         columns=["stratum", "period", "abs_error"])
        t = compare_mix(z)
        self.assertAlmostEqual(t.mix_effect.sum(), 2/3)
        self.assertAlmostEqual(t.within_effect.sum(), 0)

    def test_within_only(self):
        z = pd.DataFrame([("L", "reference", 1), ("H", "reference", 3),
                          ("L", "recent", 2), ("H", "recent", 4)],
                         columns=["stratum", "period", "abs_error"])
        t = compare_mix(z)
        self.assertAlmostEqual(t.mix_effect.sum(), 0)
        self.assertAlmostEqual(t.within_effect.sum(), 1)

    def test_coverage_overlap_aligned_alternate_and_true_pairs(self):
        t = analyze(data(), config())
        s = t["01_summary"].set_index("period")
        self.assertAlmostEqual(s.loc["reference", "coverage"], 2/3)
        self.assertEqual(s.loc["recent", "n_input"], 3)  # end excluded
        self.assertAlmostEqual(s.loc["reference", "mae"], 1.5)
        self.assertAlmostEqual(s.loc["recent", "mae"], 10/3)
        mix = t["04_mae_decomposition"].set_index("stratum")
        self.assertEqual(mix.loc["<30", "support"], "reference_only")
        self.assertEqual(mix.loc[">=70", "support"], "recent_only")
        self.assertTrue(mix.loc["[50,70)", "low_shared_support"])
        self.assertAlmostEqual(mix.total_effect.sum(), 10/3-1.5)
        self.assertEqual(t["08_change_tracking"].set_index("period").loc["recent", "n_pairs"], 1)
        comparison = t["06_model_comparison"].query("period == 'recent' and stratum == '<all>'").iloc[0]
        self.assertEqual(comparison.n_common, 2)
        self.assertAlmostEqual(comparison.mae_main, 3.5)
        self.assertAlmostEqual(comparison.mae_alternative, 2)

    def test_overlap_rejected_and_duplicate_rejected(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            analyze(data(), config(recent=["2020-01-01", "2020-01-03"]))
        d = data()
        d.loc[1, "ts"] = d.loc[0, "ts"]
        with self.assertRaisesRegex(ValueError, "Multiple rows"):
            analyze(d, config())

    def test_cli_with_plot(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            data().to_csv(root/"synthetic.csv", index=False)
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name("diagnose.py")), str(root/"synthetic.csv"),
                 "--timestamp", "ts", "--actual", "y", "--prediction", "pred", "--mode", "mode",
                 "--regime-value", "setpoint", "--cuts", "30", "50", "70",
                 "--target-mae", "0.8", "--reference", "2020-01-01", "2020-01-02",
                 "--recent", "2020-01-02", "2020-01-03", "--out", str(root/"report"), "--plots"],
                check=True, capture_output=True, text=True
            )
            self.assertIn("MAE difference", result.stdout)
            self.assertTrue((root/"report"/"daily_mae.png").stat().st_size > 0)
