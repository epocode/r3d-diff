import unittest

from tools.audit_r3ddiff_comparison_units import make_units, summarize


class ComparisonUnitAuditTest(unittest.TestCase):
    def test_paper_and_complete_matched_rates_stay_separate(self):
        data = {
            "r3d_results": [
                {
                    "dataset": "A",
                    "pred_len": 192,
                    "evidence_class": "paper_level",
                    "paper_level_eligible": True,
                    "complete_test": True,
                    "evaluation_mode": "raw",
                    "crps": 0.1,
                    "source": "a.json",
                },
                {
                    "dataset": "B",
                    "pred_len": 192,
                    "evidence_class": "single_seed_standard_benchmark_test",
                    "paper_level_eligible": False,
                    "complete_test": True,
                    "evaluation_mode": "raw",
                    "crps": 0.1,
                    "source": "b.json",
                },
            ],
            "baselines": [
                {
                    "baseline": "X",
                    "baseline_scope": "external",
                    "dataset": "A",
                    "pred_len": 192,
                    "comparison_class": "formal_matched",
                    "evaluation_mode": "raw",
                    "crps": 0.2,
                    "source": "x-a.json",
                },
                {
                    "baseline": "X",
                    "baseline_scope": "external",
                    "dataset": "B",
                    "pred_len": 192,
                    "comparison_class": "formal_matched",
                    "evaluation_mode": "raw",
                    "crps": 0.2,
                    "source": "x-b.json",
                },
            ],
        }

        units = make_units(data)
        strict = summarize(units, lambda unit: unit["formal_eligible"], 0.6)
        complete = summarize(units, lambda unit: unit["complete_matched"], 0.6)

        self.assertEqual(strict["units"], 1)
        self.assertEqual(strict["wins"], 1)
        self.assertEqual(complete["units"], 2)
        self.assertEqual(complete["wins"], 2)

    def test_calibrated_vs_raw_is_not_formal(self):
        data = {
            "r3d_results": [
                {
                    "dataset": "A",
                    "pred_len": 192,
                    "evidence_class": "paper_level",
                    "paper_level_eligible": True,
                    "complete_test": True,
                    "evaluation_mode": "calibrated",
                    "crps": 0.1,
                    "source": "a.json",
                }
            ],
            "baselines": [
                {
                    "baseline": "X",
                    "dataset": "A",
                    "pred_len": 192,
                    "comparison_class": "formal_matched",
                    "evaluation_mode": "raw",
                    "crps": 0.2,
                    "source": "x.json",
                }
            ],
        }

        unit = make_units(data)[0]
        self.assertFalse(unit["raw_to_raw"])
        self.assertFalse(unit["formal_eligible"])
        self.assertFalse(unit["complete_matched"])

    def test_historical_excluded_result_remains_visible_but_not_formal(self):
        data = {
            "r3d_results": [
                {
                    "dataset": "A",
                    "pred_len": 192,
                    "evidence_class": "paper_level",
                    "paper_level_eligible": True,
                    "complete_test": True,
                    "evaluation_mode": "raw",
                    "crps": 0.2,
                    "source": "a.json",
                }
            ],
            "baselines": [
                {
                    "baseline": "Old",
                    "baseline_scope": "historical_external",
                    "dataset": "A",
                    "pred_len": 192,
                    "comparison_class": "historical_excluded",
                    "evaluation_mode": "raw",
                    "crps": 0.1,
                    "source": "old.json",
                }
            ],
        }

        unit = make_units(data)[0]
        self.assertTrue(unit["raw_to_raw"])
        self.assertFalse(unit["formal_eligible"])
        self.assertFalse(unit["complete_matched"])


if __name__ == "__main__":
    unittest.main()
