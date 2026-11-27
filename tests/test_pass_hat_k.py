"""Tests for the pass@k and pass^k estimators.

Each estimator is checked three ways: hand-computed values, the edge cases
where the answer is exact (c == n, c < k), and a brute-force check that the
formula equals "draw k of the n trials without replacement and look".
The last class checks the claim that each estimator is unbiased, by taking the
exact binomial expectation over every possible c.
"""

import contextlib
import io
import itertools
import math
import os
import runpy
import unittest

from evals.metrics import (
    mean_pass_at_k,
    mean_pass_hat_k,
    pass_at_k_estimate,
    pass_hat_k_estimate,
)


def _brute_force(n: int, c: int, k: int) -> tuple[float, float]:
    """Enumerate every k-subset of n trials (c passes) and count."""
    trials = [True] * c + [False] * (n - c)
    subsets = list(itertools.combinations(trials, k))
    any_pass = sum(any(s) for s in subsets) / len(subsets)
    all_pass = sum(all(s) for s in subsets) / len(subsets)
    return any_pass, all_pass


class TestPassHatKEstimate(unittest.TestCase):
    def test_hand_computed(self):
        # 8 trials, 5 passes, k=4: C(5,4)/C(8,4) = 5/70.
        self.assertAlmostEqual(pass_hat_k_estimate(8, 5, 4), 5 / 70)

    def test_all_trials_passed_is_exactly_one(self):
        for k in range(1, 9):
            self.assertEqual(pass_hat_k_estimate(8, 8, k), 1.0)

    def test_fewer_passes_than_k_is_exactly_zero(self):
        """No draw of k trials can be all passes if fewer than k passed."""
        self.assertEqual(pass_hat_k_estimate(8, 3, 4), 0.0)
        self.assertEqual(pass_hat_k_estimate(8, 0, 1), 0.0)

    def test_k_equals_one_is_the_pass_rate(self):
        self.assertAlmostEqual(pass_hat_k_estimate(10, 7, 1), 0.7)

    def test_falls_as_k_grows(self):
        values = [pass_hat_k_estimate(20, 18, k) for k in range(1, 19)]
        self.assertTrue(all(a > b for a, b in zip(values, values[1:])))

    def test_matches_brute_force(self):
        for n in range(1, 8):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    _, all_pass = _brute_force(n, c, k)
                    self.assertAlmostEqual(pass_hat_k_estimate(n, c, k), all_pass)


class TestPassAtKEstimate(unittest.TestCase):
    def test_hand_computed(self):
        # 8 trials, 3 passes, k=4: 1 - C(5,4)/C(8,4) = 1 - 5/70.
        self.assertAlmostEqual(pass_at_k_estimate(8, 3, 4), 1 - 5 / 70)

    def test_zero_passes_is_exactly_zero(self):
        self.assertEqual(pass_at_k_estimate(8, 0, 4), 0.0)

    def test_too_few_failures_to_fill_k_is_exactly_one(self):
        """With 5 passes in 8, any 4 draws must include a pass."""
        self.assertEqual(pass_at_k_estimate(8, 5, 4), 1.0)

    def test_matches_brute_force(self):
        for n in range(1, 8):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    any_pass, _ = _brute_force(n, c, k)
                    self.assertAlmostEqual(pass_at_k_estimate(n, c, k), any_pass)

    def test_never_below_pass_hat_k(self):
        for n in range(1, 8):
            for c in range(n + 1):
                for k in range(1, n + 1):
                    self.assertGreaterEqual(
                        pass_at_k_estimate(n, c, k) + 1e-12, pass_hat_k_estimate(n, c, k)
                    )


class TestInvalidInputs(unittest.TestCase):
    def test_k_greater_than_n_is_rejected(self):
        """Five trials can't tell you about eight tries in a row."""
        for estimator in (pass_hat_k_estimate, pass_at_k_estimate):
            with self.assertRaises(ValueError):
                estimator(5, 5, 8)

    def test_bad_counts_are_rejected(self):
        for estimator in (pass_hat_k_estimate, pass_at_k_estimate):
            for n, c, k in [(5, 6, 1), (5, -1, 1), (5, 2, 0), (0, 0, 1)]:
                with self.assertRaises(ValueError, msg=(n, c, k)):
                    estimator(n, c, k)

    def test_dataset_mean_rejects_a_short_task(self):
        with self.assertRaises(ValueError):
            mean_pass_hat_k([[True] * 8, [True] * 3], k=4)

    def test_dataset_mean_rejects_empty(self):
        with self.assertRaises(ValueError):
            mean_pass_at_k([], k=1)


class TestUnbiased(unittest.TestCase):
    """E[estimate] over Binomial(n, p) outcomes equals the true quantity."""

    @staticmethod
    def _expect(n, p, f):
        return sum(math.comb(n, c) * p**c * (1 - p) ** (n - c) * f(c) for c in range(n + 1))

    def test_pass_hat_k_expectation_is_p_to_the_k(self):
        for n, k, p in [(10, 3, 0.9), (8, 8, 0.7), (12, 5, 0.5)]:
            got = self._expect(n, p, lambda c: pass_hat_k_estimate(n, c, k))
            self.assertAlmostEqual(got, p**k)

    def test_pass_at_k_expectation(self):
        for n, k, p in [(10, 3, 0.2), (8, 8, 0.7), (12, 5, 0.5)]:
            got = self._expect(n, p, lambda c: pass_at_k_estimate(n, c, k))
            self.assertAlmostEqual(got, 1 - (1 - p) ** k)

    def test_plugging_in_the_pass_rate_is_biased(self):
        """The shortcut the docstring warns about really does miss."""
        n, k, p = 10, 3, 0.2
        plug_in = self._expect(n, p, lambda c: 1 - (1 - c / n) ** k)
        self.assertGreater(abs(plug_in - (1 - (1 - p) ** k)), 0.01)


class TestDatasetMeans(unittest.TestCase):
    def test_averages_per_task_estimates(self):
        tasks = [[True] * 8, [True] * 5 + [False] * 3]
        self.assertAlmostEqual(mean_pass_hat_k(tasks, 4), (1 + 5 / 70) / 2)
        self.assertAlmostEqual(mean_pass_at_k(tasks, 4), 1.0)


class TestExample16ShowsWhatItClaims(unittest.TestCase):
    """The example's printed story must stay true if someone edits its data."""

    @classmethod
    def setUpClass(cls):
        path = os.path.join(os.path.dirname(__file__), "..", "examples", "16_pass_hat_k.py")
        with contextlib.redirect_stdout(io.StringIO()):
            cls.ns = runpy.run_path(path)

    def test_the_two_metrics_pick_different_winners(self):
        self.assertGreater(self.ns["flaky_at"], self.ns["steady_at"])
        self.assertLess(self.ns["flaky_hat"], self.ns["steady_hat"])

    def test_flight_task_looks_solved_under_pass_at_k_only(self):
        trials = self.ns["FLAKY"]["change a flight date"]
        n, c, k = len(trials), sum(trials), self.ns["K"]
        self.assertEqual(pass_at_k_estimate(n, c, k), 1.0)
        self.assertLess(pass_hat_k_estimate(n, c, k), 0.10)

    def test_simulation_tracks_p_to_the_k(self):
        sim, p = self.ns["simulated"], self.ns["P"]
        for k in (1, 2, 4, 8):
            self.assertAlmostEqual(mean_pass_hat_k(sim, k), p**k, delta=0.05)


if __name__ == "__main__":
    unittest.main()
