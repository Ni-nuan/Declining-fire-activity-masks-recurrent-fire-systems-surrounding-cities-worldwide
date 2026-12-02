"""Small synthetic tests before the D2 intersections and metrics."""

import unittest

import numpy as np
import pandas as pd
from shapely.geometry import box

from result3_spatial_grid_core import grid_fraction, longest_run, metrics, repeated_share, bh_adjust


class SpatialChecks(unittest.TestCase):
    def test_negative_coordinates_and_nested_grid(self):
        x, y, fraction = grid_fraction(box(-3000, -1000, 1000, 1000), 2500, 8000000)
        self.assertAlmostEqual(fraction.sum(), 1)
        self.assertTrue(set(x).issubset({-2, -1, 0}))
        self.assertEqual((-1)//2, -1)
        cells = pd.DataFrame(dict(gx=x//2, gy=y//2, weight=fraction)).groupby(["gx", "gy"]).weight.sum()
        self.assertAlmostEqual(cells.sum(), 1)

    def test_clipping_does_not_renormalize_area(self):
        original = box(0, 0, 4000, 2000)
        clipped = original.intersection(box(0, 0, 2000, 2000))
        _, _, weights = grid_fraction(clipped, 5000, original.area)
        self.assertAlmostEqual(weights.sum(), 0.5)

    def test_runs_and_centroid_gaps_are_separate(self):
        self.assertEqual(longest_run([2003, 2004, 2006, 2007, 2008]), 3)
        frame = pd.DataFrame(dict(year=[2003, 2004, 2006], gx=[0, 1, 2], gy=[0, 0, 0], mapped_extent=[1., 1., 1.]))
        result, shifts = metrics(frame, 5000)
        self.assertEqual(result["consecutive_pairs"], 1)
        self.assertEqual(result["gapped_pairs"], 1)

    def test_repeated_share_and_BH(self):
        matrix = np.array([[1., 0], [1., 0], [0., 1.]])
        self.assertAlmostEqual(float(repeated_share(matrix)), 2/3)
        np.testing.assert_allclose(bh_adjust([0.01, 0.04, 0.03]), [0.03, 0.04, 0.04])


if __name__ == "__main__":
    unittest.main()
