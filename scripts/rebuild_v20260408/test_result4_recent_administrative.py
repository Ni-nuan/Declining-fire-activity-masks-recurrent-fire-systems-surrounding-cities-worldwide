import unittest
import numpy as np
import pandas as pd
from build_result4_recent_administrative import evaluate_portfolios


class RecentCoverageTests(unittest.TestCase):
    def test_locked_list_does_not_select_new_largest_source(self):
        named = pd.DataFrame(dict(city_id=[1, 1], level=['ADM2']*2, admin_id=['old', 'new'], mapped_extent_km2=[1., 9.]))
        balance = pd.DataFrame(dict(city_id=[1], level=['ADM2'], known_km2=[10.], unresolved_km2=[2.]))
        members = pd.DataFrame(dict(city_id=[1], scheme=['q80'], method=['history'], admin_id=['old']))
        history = pd.DataFrame(dict(city_id=[1], scheme=['q80'], method=['history'], actual_n=[1], historical_budget=[1], equal_budget=[True], portfolio_defined=[True]))
        row = evaluate_portfolios(named, balance, members, history, '2024').iloc[0]
        self.assertAlmostEqual(row.conditional_coverage, .1)
        self.assertAlmostEqual(row.all_source_lower, 1/12)
        self.assertAlmostEqual(row.all_source_upper, 3/12)

    def test_unknown_only_zero_activity_and_undefined_history(self):
        named = pd.DataFrame(columns=['city_id', 'level', 'admin_id', 'mapped_extent_km2'])
        balance = pd.DataFrame(dict(city_id=[1, 2, 3], level=['ADM2']*3, known_km2=[0., 0., 0.], unresolved_km2=[5., 0., 5.]))
        members = pd.DataFrame(dict(city_id=[1, 2], scheme=['q80']*2, method=['history']*2, admin_id=['a', 'b']))
        history = pd.DataFrame(dict(city_id=[1, 2, 3], scheme=['q80']*3, method=['history']*3, actual_n=[1, 1, 0],
            historical_budget=[1, 1, 0], equal_budget=[True]*3, portfolio_defined=[True, True, False]))
        rows = evaluate_portfolios(named, balance, members, history, '2024').set_index('city_id')
        self.assertTrue(rows.conditional_coverage.isna().all())
        self.assertEqual(rows.loc[1, 'all_source_lower'], 0.)
        self.assertEqual(rows.loc[1, 'all_source_upper'], 1.)
        self.assertTrue(np.isnan(rows.loc[2, 'all_source_upper']))
        self.assertTrue(np.isnan(rows.loc[3, 'all_source_upper']))


if __name__ == '__main__':
    unittest.main()
