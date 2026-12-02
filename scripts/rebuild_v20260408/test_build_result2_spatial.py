"""Focused spherical, conditional-null, scaling and boundary tests."""

import itertools
import unittest

import numpy as np
from statsmodels.stats.multitest import multipletests

from build_result2_spatial import neighbors, global_i, local_i, conditional_draws, tail_count, categories


class SpatialTest(unittest.TestCase):
    def test_sphere_antimeridian_and_tie_break(self):
        coords = np.array([[179.9, 0], [-179.9, 0], [0, 0], [0, 1], [0, -1]])
        index, distance = neighbors(coords, np.array([10, 11, 12, 20, 19]), 2)
        self.assertEqual(index[0, 0], 1)
        self.assertEqual(index[2, 0], 4)
        self.assertAlmostEqual(distance[0, 0], 22.2389853, places=5)
        self.assertTrue(all(i not in row and len(set(row)) == 2 for i, row in enumerate(index)))

    def test_conditional_expectation_exact_combinations(self):
        values = np.array([0., 0., 1., 3., 6.])
        index = np.array([[1, 2], [0, 2], [3, 4], [2, 4], [2, 3]])
        local, expected, lag = local_i(values, index)
        d, q = values-values.mean(), np.sum((values-values.mean())**2)
        for i in range(5):
            others = [j for j in range(5) if j != i]
            null = np.array([4*d[i]*np.mean(d[list(pair)])/q for pair in itertools.combinations(others, 2)])
            self.assertAlmostEqual(null.mean(), expected[i], places=14)
            threshold = abs(local[i]-expected[i])
            count = sum(abs(x-expected[i]) >= threshold-1e-12*(1+abs(threshold)) for x in null)
            self.assertEqual(tail_count(abs(null-expected[i]), threshold), count)
        self.assertAlmostEqual(local.sum(), 4*global_i(values, index), places=14)

    def test_uniform_distinct_sampling_and_replay(self):
        first = conditional_draws(np.random.default_rng(18), 5, 3, 30000)
        second = conditional_draws(np.random.default_rng(18), 5, 3, 30000)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(np.all(np.diff(np.sort(first, axis=1), axis=1) > 0))
        for column in first.T:
            self.assertLess(np.max(abs(np.bincount(column, minlength=5)-6000)), 300)
        permutation = conditional_draws(np.random.default_rng(1), 4, 4, 5)
        np.testing.assert_array_equal(np.sort(permutation, axis=1), np.tile(np.arange(4), (5, 1)))

    def test_ties_and_category_axes(self):
        self.assertEqual(tail_count(np.array([0., 1., 2.]), 2), 1)
        self.assertEqual(tail_count(np.array([0., 1., 2.]), 3), 0)
        np.testing.assert_array_equal(categories(np.array([1, -1, 1, -1, 0]), np.array([1, -1, -1, 1, 1])),
            ["HH", "LL", "HL", "LH", "Axis"])
        with self.assertRaises(AssertionError):
            global_i(np.ones(3), np.array([[1], [2], [0]]))

    def test_multiplicity_known_values(self):
        p = np.array([.001, .01, .03, .8])
        np.testing.assert_allclose(multipletests(p, method="holm")[1], [.004, .03, .06, .8])
        bh = multipletests(p, method="fdr_bh")[1]
        np.testing.assert_allclose(bh, [.004, .02, .04, .8])
        np.testing.assert_allclose(multipletests(p, method="fdr_by")[1], np.minimum(bh*sum(1/i for i in range(1, 5)), 1))


if __name__ == "__main__":
    unittest.main()
