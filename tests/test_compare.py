import unittest

from greenml.compare import ComparisonConfig, compare


class ComparisonEngineTests(unittest.TestCase):
    def test_equal_outputs_pass_and_energy_is_explicitly_unavailable(self):
        result = compare(
            ComparisonConfig(
                baseline="examples.workloads:baseline",
                candidate="examples.workloads:candidate",
                workload_size=8,
                repetitions=2,
            )
        )
        self.assertEqual(result["status"], "output_agreement_passed")
        self.assertTrue(result["quality"]["output_agreement"])
        self.assertEqual(result["energy"]["status"], "unavailable")
        self.assertEqual(len(result["measurements"]["baseline_durations_seconds"]), 2)

    def test_different_outputs_fail_quality(self):
        result = compare(
            ComparisonConfig(
                baseline="examples.workloads:baseline",
                candidate="examples.workloads:different",
                workload_size=4,
                repetitions=1,
            )
        )
        self.assertEqual(result["status"], "quality_requirement_failed")


if __name__ == "__main__":
    unittest.main()
