import unittest

import numpy as np
import pandas as pd

from src.model import (
    add_conformal, conformal_quantile, kupiec_pvalue, position_weights,
    strategy_returns,
)


class TestConformalTailRisk(unittest.TestCase):
    def test_conformal_quantile_finite_sample_rank(self):
        scores = np.arange(1.0, 101.0)  # 1..100
        # ceil(101 * 0.90) = 91st smallest.
        self.assertEqual(conformal_quantile(scores, alpha=0.10), 91.0)
        # ceil(101 * 0.99) = 100th smallest (capped at n).
        self.assertEqual(conformal_quantile(scores, alpha=0.01), 100.0)

    def test_calibration_uses_only_past_scores(self):
        # A huge standardized loss on the final day must not widen its own
        # interval: calibration for date i uses signal rows before i only.
        n = 400
        df = pd.DataFrame({
            "sigma_hat": np.full(n, 0.01),
            "next_return": np.full(n, 0.001),
        }, index=pd.bdate_range("2020-01-01", periods=n))
        df.iloc[-1, df.columns.get_loc("next_return")] = -0.50
        out = add_conformal(df, calibration_window=504)
        # q90 from constant scores |0.001|/0.01 = 0.1, unaffected by last row.
        self.assertAlmostEqual(out["q90_abs"].iloc[-1], 0.1, places=10)
        self.assertFalse(bool(out["next_return"].iloc[-1] >= out["lower90"].iloc[-1]))

    def test_weights_clipped_and_width_rule_shrinks_when_tails_fat(self):
        df = pd.DataFrame({
            "sigma_hat": [0.001, 0.01, 0.01],
            "width90": [0.002, 0.0329, 0.0658],
        })
        w = position_weights(df)
        self.assertTrue((w["w_point"] <= 1.5).all())
        self.assertTrue((w["w_conformal"] >= 0).all())
        # Same sigma, double width -> half the conformal weight.
        self.assertAlmostEqual(w["w_conformal"].iloc[2],
                               w["w_conformal"].iloc[1] / 2, places=10)

    def test_strategy_charges_turnover_cost(self):
        df = pd.DataFrame({"next_return": [0.01, 0.01]})
        weights = pd.DataFrame({"w_point": [1.0, 0.0]})
        out = strategy_returns(df, weights, cost_bps=5.0)
        self.assertAlmostEqual(out["point"].iloc[0], 0.01 - 0.0005, places=12)
        self.assertAlmostEqual(out["point"].iloc[1], -0.0005, places=12)

    def test_kupiec_pvalue_high_when_rate_matches(self):
        self.assertGreater(kupiec_pvalue(50, 1000, 0.05), 0.9)
        self.assertLess(kupiec_pvalue(150, 1000, 0.05), 0.001)


if __name__ == "__main__":
    unittest.main()
