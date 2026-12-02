"""Focused tests of the N1 randomization rules, pairing and inference."""

import unittest

import numpy as np
from statsmodels.stats.multitest import multipletests

import build_result2_matched_null as analysis


class NullTests(unittest.TestCase):
    def test_paired_city_and_singleton(self):
        rng = np.random.default_rng(2)
        mapping = analysis.assignment(rng, [np.array([0, 1, 2]), np.array([3])], True, 20, 8)
        np.testing.assert_array_equal(mapping[:, ::2] // 2, mapping[:, 1::2] // 2)
        np.testing.assert_array_equal(mapping[:, 6:], np.tile([6, 7], (20, 1)))
        np.testing.assert_array_equal(np.sort(mapping, axis=1), np.tile(np.arange(8), (20, 1)))
        self.assertGreater(len(np.unique(mapping[:, :6], axis=0)), 1)

    def test_separate_strata_and_mark_pairing(self):
        mapping = analysis.assignment(np.random.default_rng(4), [np.array([0, 2]), np.array([1, 3])], False, 3, 4)
        self.assertTrue(np.isin(mapping[:, [0, 2]], [0, 2]).all())
        flag = np.tile([True, False, True, False], (3, 1))
        mfad = np.tile([1., 0., 7., 0.], (3, 1))
        a, b = [np.take_along_axis(value, mapping, axis=1) for value in (flag, mfad)]
        self.assertTrue((b[~a] == 0).all())
        np.testing.assert_array_equal(a.sum(axis=1), flag.sum(axis=1))
        np.testing.assert_array_equal(b.sum(axis=1), mfad.sum(axis=1))

    def test_threshold_includes_exactly_half(self):
        flag = np.array([[True, True], [False, True], [True, False], [False, False]])
        mfad = flag.astype(float)
        count, share = analysis.summarize(flag, mfad, threshold=2)
        self.assertEqual(count, 2)
        self.assertEqual(share, 1)
        with self.assertRaises(AssertionError):
            analysis.summarize(flag, np.zeros_like(mfad), threshold=2)

    def test_holm_ties_and_mixed_order(self):
        for values in ([.04, .0001, .0001, .6], [.9, 1, .9, .5], [0, .01, .2, .05]):
            np.testing.assert_allclose(analysis.holm(values), multipletests(values, method="holm")[1])

    def test_state_replay_is_exact(self):
        groups = [np.array([0, 1, 2]), np.array([3])]
        rng = np.random.default_rng(np.random.SeedSequence([20261018, 1]))
        analysis.assignment(rng, groups, True, 20, 8)
        state = rng.bit_generator.state
        expected = analysis.assignment(rng, groups, True, 20, 8)
        replay = np.random.default_rng()
        replay.bit_generator.state = state
        np.testing.assert_array_equal(expected, analysis.assignment(replay, groups, True, 20, 8))


if __name__ == "__main__":
    unittest.main()
