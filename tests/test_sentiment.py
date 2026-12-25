"""Unit tests for the A-share and H-share Fear & Greed sentiment engine."""

from __future__ import annotations

import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from sentiment_engine import analyze_markets, classify_sentiment
from stock_screener import get_qualified_strategies


def _make_trend_df(days: int, start_price: float, daily_drift: float, vol_scale: float = 1.0) -> pd.DataFrame:
    dates = [(date(2026, 1, 1) + timedelta(days=i)).isoformat() for i in range(days)]
    rng = np.random.default_rng(42)
    closes = [start_price]
    for _ in range(1, days):
        shock = rng.normal(0.0, 0.004 * vol_scale)
        closes.append(closes[-1] * (1.0 + daily_drift + shock))
    closes_arr = np.array(closes)
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes_arr * 0.998,
            "close": closes_arr,
            "high": closes_arr * 1.005,
            "low": closes_arr * 0.995,
            "volume": np.full(days, 1e8),
        }
    )


class TestSentimentEngine(unittest.TestCase):
    def test_classify_sentiment_boundaries(self) -> None:
        self.assertEqual(classify_sentiment(10)["level"], "extreme_fear")
        self.assertEqual(classify_sentiment(35)["level"], "fear")
        self.assertEqual(classify_sentiment(50)["level"], "neutral")
        self.assertEqual(classify_sentiment(65)["level"], "greed")
        self.assertEqual(classify_sentiment(85)["level"], "extreme_greed")

    def test_bull_vs_bear_scoring(self) -> None:
        # Bullish A-share + Bearish H-share
        data = {
            "sh000300": _make_trend_df(160, 3500.0, 0.0025),
            "sh000001": _make_trend_df(160, 3200.0, 0.0020),
            "sz399001": _make_trend_df(160, 10000.0, 0.0028),
            "sh000905": _make_trend_df(160, 5800.0, 0.0030),
            "sz399006": _make_trend_df(160, 2000.0, 0.0038),
            "sh000852": _make_trend_df(160, 5500.0, 0.0035),
            "sh000016": _make_trend_df(160, 2500.0, 0.0010),
            "hkHSCEI": _make_trend_df(160, 8000.0, -0.0025, vol_scale=1.8),
            "hkHSI": _make_trend_df(160, 22000.0, -0.0015),
            "hkHSTECH": _make_trend_df(160, 4500.0, -0.0035),
            "hkHSCCI": _make_trend_df(160, 3800.0, -0.0020),
            "hkVHSI": _make_trend_df(160, 22.0, 0.0020),
            "hkHSAHP": _make_trend_df(160, 130.0, 0.0015),
        }
        res = analyze_markets(data, history_days=60)

        self.assertIn("a_share", res)
        self.assertIn("h_share", res)
        self.assertGreater(res["a_share"]["score"], res["h_share"]["score"])
        self.assertTrue(0 <= res["a_share"]["score"] <= 100)
        self.assertTrue(0 <= res["h_share"]["score"] <= 100)
        self.assertEqual(len(res["a_share"]["indicators"]), 6)
        self.assertEqual(len(res["a_share"]["model_breakdown"]["broad_pressure_items"]), 5)
        self.assertEqual(len(res["h_share"]["indicators"]), 6)
        self.assertEqual(len(res["h_share"]["model_breakdown"]["broad_pressure_items"]), 4)
        self.assertEqual(len(res["a_share"]["history"]), 60)
        self.assertEqual(len(res["h_share"]["history"]), 60)

    def test_screener_min_win_rate_gate(self) -> None:
        data = {
            "sz399317": _make_trend_df(450, 4000.0, 0.0018),
            "sh000300": _make_trend_df(450, 3500.0, 0.0015),
            "sh000905": _make_trend_df(450, 5800.0, 0.0016),
            "sz399006": _make_trend_df(450, 2000.0, 0.0017),
            "hkHSCEI": _make_trend_df(450, 7500.0, 0.0014),
            "hkHSI": _make_trend_df(450, 21000.0, 0.0012),
        }
        qualified = get_qualified_strategies(data, min_win_rate=60.0)
        for m in ("A", "H"):
            for item in qualified[m]:
                self.assertGreater(item["win_rate"], 60.0)


if __name__ == "__main__":
    unittest.main()
