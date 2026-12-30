import unittest
from unittest.mock import patch

from greenml.compare import ComparisonConfig, compare


class ComparisonEngineTests(unittest.TestCase):
    def test_invalid_settings(self):
        for field, value in (("repetitions", 0), ("warmups", -1),
                             ("workload_size", True), ("output_tolerance", float("nan"))):
            with self.subTest(field=field), self.assertRaises(ValueError):
                ComparisonConfig("a:b", "a:c", **{field: value})

    @patch("greenml.compare._run_subprocess")
    def test_transient_mismatch_survives_later_agreement(self, worker):
        worker.side_effect = [
            {"outputs": [[value]], "durations_seconds": [0.5]}
            for value in (1, 2, 3, 3)
        ]
        result = compare(ComparisonConfig("a:b", "a:c", repetitions=2))
        self.assertEqual(result["quality"]["pairs"], [False, True])
        self.assertEqual(result["status"], "quality_requirement_failed")
        self.assertEqual([c.args[0] for c in worker.call_args_list],
                         ["a:b", "a:c", "a:c", "a:b"])

    def test_worker_failure(self):
        with self.assertRaisesRegex(RuntimeError, "examples.workloads:missing"):
            compare(ComparisonConfig("examples.workloads:missing", "examples.workloads:baseline"))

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
