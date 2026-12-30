"""執行 python -m unittest -v 可檢查名單、時間順序與誤差。"""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from model import DATA, B, history, design, fit
from selection import analyze, before_scores, appearances, find_transfers, exclude_drivers, DEFAULT


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = analyze()
        cls.main = cls.results[DEFAULT]
        cls.roster = cls.main["roster"]
        cls.train = cls.main["training"]
        cls.test = cls.main["predictions"]
        cls.entries = appearances()

    def test_primary_scope(self):
        self.assertEqual(DEFAULT, "opening")
        out = self.roster[self.roster.removed]
        self.assertEqual(set(out.code), set("ALO GAS HUL RIC DEV BEA HAM SAI OCO LAW".split()))
        self.assertEqual(set(out.loc[out.in_2025, "code"]), set("ALO GAS HUL BEA HAM SAI OCO LAW".split()))
        self.assertEqual(out.train_rows_before.sum(), 14)

    def test_keep_all_seasons_or_none(self):
        excluded = set(self.roster.loc[self.roster.removed, "driverId"])
        self.assertTrue(excluded.isdisjoint(self.train.driverId))
        self.assertTrue(excluded.isdisjoint(self.test.driverId))
        self.assertEqual(self.train.groupby("year").size().to_dict(), {2023: 13, 2024: 13})
        self.assertEqual(self.train.driverId.nunique(), 13)
        self.assertEqual(set(self.test.code), set("NOR VER PIA RUS LEC ANT ALB HAD STR TSU BOR DOO".split()))

    def test_rebrands_and_substitutions(self):
        records = self.roster.set_index("code")
        for code in ["TSU", "BOT", "ZHO"]:
            self.assertFalse(records.loc[code, "removed"])
        self.assertEqual(records.loc["BEA", "basis"], "2022–24 跨隊")
        self.assertEqual(records.loc["LAW", "basis"], "2025 開季換隊")

    def test_no_midseason_information(self):
        entries = self.entries
        later = entries.loc[(entries.year == 2025) & (entries.code == "TSU")].copy()
        later["round"] = 3
        later["family"] = -1
        self.assertEqual(find_transfers(pd.concat([entries,later]), DEFAULT),
                         find_transfers(entries, DEFAULT))

    def test_rookies_and_imputation(self):
        rookies = self.test[self.test.no_history == 1]
        self.assertEqual(set(rookies.code), {"ANT", "BOR", "HAD"})
        stats = exclude_drivers(history(), find_transfers(self.entries, DEFAULT))[3]
        for col in ["grid", "avg_pit_duration", "fastestLapSpeed"]:
            np.testing.assert_allclose(rookies[col], stats.loc[stats.year == 2024, col].median())
        self.assertEqual(self.test.loc[self.test.code == "NOR", "team_points"].item(), 666)

    def test_can_forecast_without_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "blind.zip"
            with ZipFile(DATA) as src, ZipFile(path, "w") as dst:
                for name in src.namelist():
                    if name != "actual_2025.csv":
                        dst.writestr(name, src.read(name))
            forecast = before_scores(path)[0][DEFAULT][3]
            self.assertFalse({"actual", "official_rank"}.intersection(forecast.columns))
            np.testing.assert_allclose(forecast.set_index("code").B.sort_index(),
                                       self.test.set_index("code").B.sort_index())

    def test_scopes(self):
        for mode, train_n, test_n, mae in [("full", 40, 20, 58.67), ("history", 32, 16, 62.71),
                                          ("opening", 26, 12, 43.25)]:
            result = self.results[mode]
            self.assertEqual(len(result["training"]), train_n)
            self.assertEqual(len(result["predictions"]), test_n)
            self.assertAlmostEqual(result["predictions"].resid_B.abs().mean(), mae, places=2)

    def test_same_drivers_comparison(self):
        original = self.results["full"]["predictions"].set_index("driverId")
        predicted = self.test.set_index("driverId")
        np.testing.assert_allclose(predicted.unfiltered, original.loc[predicted.index, "B"])
        self.assertAlmostEqual(predicted.resid_unfiltered.abs().mean(), 60.82154435, places=6)
        self.assertAlmostEqual(predicted.gain.mean(), 17.56986486, places=6)
        self.assertEqual(int((predicted.gain > 0).sum()), 8)

    def test_least_squares_and_minimum_score(self):
        beta, _, diag = fit(self.train, B)
        self.assertEqual(diag["k"], 6)
        raw = design(self.test, B) @ beta
        np.testing.assert_allclose(raw, self.test.B_raw)
        np.testing.assert_allclose(np.maximum(0, raw), self.test.B)
        self.assertLess(self.test.loc[self.test.code == "DOO", "B_raw"].item(), 0)

    def test_prediction_statistics(self):
        p = self.test
        stats = self.main["comparison"].set_index("model").loc["B"]
        err = p.actual - p.B
        self.assertAlmostEqual(stats.MAE, np.abs(err).mean())
        self.assertAlmostEqual(stats.RMSE, np.sqrt((err**2).mean()))
        self.assertAlmostEqual(stats.R2, 1 - (err**2).sum() / ((p.actual-p.actual.mean())**2).sum())
        self.assertAlmostEqual(stats.RMSE, 50.21273227, places=6)
        self.assertAlmostEqual(stats.R2, 0.90653350, places=6)
        self.assertEqual(p.loc[err.abs().idxmax(), "code"], "LEC")


if __name__ == "__main__":
    unittest.main()
