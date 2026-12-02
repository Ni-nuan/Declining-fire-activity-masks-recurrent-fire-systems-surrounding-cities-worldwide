"""Focused N2 boundaries, quadrature and outcome-leakage checks."""

import math
import unittest

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import beta as beta_function

from build_result2_stable_propensity import predict, PRIORS


class StablePropensityTest(unittest.TestCase):
    def test_all_early_counts_by_quadrature(self):
        for _, a, b in PRIORS:
            pmf, mean, recurrent = predict(np.arange(11), a, b)
            for e in range(11):
                alpha, beta = a+e, b+10-e
                independent = []
                for k in range(11):
                    integral, error = quad(lambda p: math.comb(10, k) *
                        p**(alpha+k-1) * (1-p)**(beta+10-k-1) / beta_function(alpha, beta),
                        0, 1, epsabs=2e-11, epsrel=2e-11)
                    self.assertLess(error, 2e-9)
                    independent.append(integral)
                np.testing.assert_allclose(pmf[e], independent, atol=2e-10, rtol=0)
            self.assertTrue(np.all(np.diff(mean) > 0))
            self.assertTrue(np.all(np.diff(recurrent) > 0))

    def test_uniform_posterior_and_boundaries(self):
        pmf, mean, recurrent = predict(np.array([0, 5, 10]), 1, 1)
        np.testing.assert_allclose(mean, [10/12, 5, 110/12])
        np.testing.assert_allclose(pmf[0], pmf[2, ::-1], atol=1e-13)
        self.assertGreater(recurrent[0], 0)
        self.assertLess(recurrent[2], 1)

    def test_later_values_cannot_change_predictions(self):
        data = pd.DataFrame({"R": np.arange(11), "later_annual_years": np.arange(11)})
        before = predict(data.R, 1, 1)
        data["later_annual_years"] = 10 - data.later_annual_years
        after = predict(data.R, 1, 1)
        for left, right in zip(before, after):
            np.testing.assert_array_equal(left, right)

    def test_invalid_early_counts_rejected(self):
        for values in [[-1], [11], [0.5], [np.nan], [np.inf]]:
            with self.assertRaises(AssertionError):
                predict(values, 1, 1)


if __name__ == "__main__":
    unittest.main()
