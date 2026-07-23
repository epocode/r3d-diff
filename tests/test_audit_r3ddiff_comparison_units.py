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
                    "crps": 0.1,
                    "source": "a.json",
                },
                {
                    "dataset": "B",
                    "pred_len": 192,
                    "evidence_class": "single_seed_standard_benchmark_test",
                    "paper_level_eligible": False,
                    "complete_test": True,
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
                    "crps": 0.2,
                    "source": "x-a.json",
                },
                {
                    "baseline": "X",
                    "baseline_scope": "external",
                    "dataset": "B",
                    "pred_len": 192,
                    "comparison_class": "formal_matched",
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


if __name__ == "__main__":
    unittest.main()
