import unittest

from scripts.measure_library import summarize


def _q(score: float, warnings: int = 0) -> dict:
    return {
        "score": score,
        "warnings": ["x"] * warnings,
        "peak_dbfs": -2.0,
        "limited_ratio": 0.0,
        "mean_level_diff_db": 1.0,
        "edge_jump_db": 1.0,
        "level_dip_db": 0.0,
        "bass_excess_db": 0.5,
        "beat_offset_ms": None,
    }


class TestSummarize(unittest.TestCase):
    def test_summary_compares_rules_with_best(self) -> None:
        rows = [
            {"rule_strategy": "bass_swap", "best_strategy": "stem_swap",
             "strategies": {"bass_swap": _q(0.4, 1), "stem_swap": _q(0.6)}},
            {"rule_strategy": "bass_swap", "best_strategy": "bass_swap",
             "strategies": {"bass_swap": _q(0.8), "stem_swap": _q(0.2, 2)}},
        ]
        summary = summarize(rows)
        self.assertEqual(summary["pairs"], 2)
        self.assertAlmostEqual(summary["rules_score"], 0.6)
        self.assertAlmostEqual(summary["best_score"], 0.7)
        self.assertEqual(summary["rules_warnings"], 1)
        self.assertEqual(summary["best_warnings"], 0)
        self.assertAlmostEqual(summary["score_stem_swap"], 0.4)
        self.assertNotIn("rules_mean_beat_offset_ms", summary)

    def test_empty(self) -> None:
        self.assertEqual(summarize([]), {"pairs": 0})


if __name__ == "__main__":
    unittest.main()
