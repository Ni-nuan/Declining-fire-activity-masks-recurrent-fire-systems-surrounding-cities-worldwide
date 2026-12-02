import tempfile
from pathlib import Path
import unittest

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import box

from result4_precision_production_core import allocate_events, prepare, LEVELS
from verify_result4_precision_production import verify_year
from build_result4_precision_production import core_summary, independently_check_core


def frame(items):
    return gpd.GeoDataFrame(items, columns=['admin_id', 'iso3', 'geometry'], geometry='geometry', crs='ESRI:54009')


class ProductionPrecisionTests(unittest.TestCase):
    def check_case(self, layers, geom, size=7.):
        boundaries = {l: frame(layers.get(l, [])) for l in LEVELS}
        before = {l: shapely.to_wkb(f.geometry.to_numpy()).tolist() for l, f in boundaries.items()}
        events = pd.DataFrame([dict(year=2003, fire_ID=1, source_size=size, projected_wkb=geom.wkb, projected_area_m2=geom.area)])
        ledger, cat, trace = allocate_events(events, prepare(boundaries))
        for l, f in boundaries.items():
            self.assertEqual(before[l], shapely.to_wkb(f.geometry.to_numpy()).tolist())
        np.testing.assert_allclose(cat.allocated_km2, size * cat.area_m2 / geom.area)
        with tempfile.TemporaryDirectory() as name:
            out = Path(name)
            (out / 'years').mkdir()
            for prefix, table in [('event_balance', ledger), ('event_categories', cat), ('lower_dimensional_trace', trace)]:
                table.to_parquet(out / f'years/{prefix}_2003.parquet', index=False)
            independently_prepared = {}
            for level, f in boundaries.items():
                q = shapely.set_precision(f.geometry.to_numpy(), .001)
                independently_prepared[level] = (f, q, shapely.STRtree(q), shapely.bounds(q))
            links = pd.DataFrame([dict(city_id=10, fire_ID=1, size=size)])
            annual, named, qa = verify_year(2003, events, links, independently_prepared, out)
            self.assertEqual(qa['status'], 'PASS_ALL_EVENT_SPATIAL_AND_ACCOUNTING')
        return ledger, cat

    def test_whole_event_known_fast_path(self):
        l, c = self.check_case({level: [(level, 'AAA', box(-1, -1, 11, 2))] for level in LEVELS}, box(0, 0, 10, 1))
        self.assertTrue(l.known_km2.eq(7).all())
        self.assertFalse(l.partial_overlay.any())

    def test_uncovered_fast_path(self):
        l, c = self.check_case({}, box(0, 0, 10, 1))
        self.assertTrue(l.unknown_km2.eq(7).all())

    def test_full_multiple_and_cross_priority(self):
        g = box(-1, -1, 11, 2)
        l, c = self.check_case({'ADM0': [('a', 'AAA', g)], 'ADM1': [('b', 'BBB', g)],
                                'ADM2': [('c', 'AAA', g), ('d', 'AAA', g)]}, box(0, 0, 10, 1))
        self.assertTrue(l.conflict_km2.eq(7).all())
        self.assertTrue(l.ambiguous_km2.eq(0).all())

    def test_partial_masks_and_zero_contact(self):
        l, c = self.check_case({'ADM0': [('a', 'AAA', box(-1, -1, 11, 2))],
            'ADM1': [('b', 'BBB', box(0, 0, 4, 1))],
            'ADM2': [('c', 'AAA', box(6, 0, 10, 1)), ('edge', 'AAA', box(10, 0, 11, 1))]}, box(0, 0, 10, 1))
        self.assertTrue(l.partial_overlay.all())
        self.assertEqual(c.loc[c.key.eq('edge'), 'allocated_km2'].iloc[0], 0.)

    def test_original_denominator_not_working_area(self):
        geom = box(.0002, .0002, 1000.0004, 1000.0004)
        l, c = self.check_case({level: [(level, 'AAA', box(-1, -1, 1002, 1002))] for level in LEVELS}, geom)
        self.assertFalse(l.known_km2.eq(7).any())
        self.assertTrue(l.full_area_m2.eq(geom.area).all())

    def test_collapsed_working_event_rejected(self):
        geom = box(0, 0, .0001, .0001)
        events = pd.DataFrame([dict(year=2003, fire_ID=1, source_size=1., projected_wkb=geom.wkb, projected_area_m2=geom.area)])
        with self.assertRaises(AssertionError):
            allocate_events(events, prepare({l: frame([]) for l in LEVELS}))

    def test_input_perturbation_over_budget_rejected(self):
        geom = box(.0002, .0002, 10.0004, 1.0004)
        events = pd.DataFrame([dict(year=2003, fire_ID=1, source_size=1., projected_wkb=geom.wkb, projected_area_m2=geom.area)])
        with self.assertRaises(AssertionError):
            allocate_events(events, prepare({l: frame([]) for l in LEVELS}))

    def test_city_total_not_renormalized_and_undefined_stays_nan(self):
        annual = pd.DataFrame([dict(city_id=10, level='ADM2', year=2003, total_km2=100.,
            known_km2=79.9999, unresolved_km2=20., unknown_km2=20., ambiguous_km2=0., conflict_km2=0.),
            dict(city_id=11, level='ADM2', year=2003, total_km2=100., known_km2=80., unresolved_km2=20.,
                 unknown_km2=20., ambiguous_km2=0., conflict_km2=0.)])
        named = pd.DataFrame([dict(city_id=10, level='ADM2', admin_id='inside', mapped_extent_km2=10.)])
        core = pd.DataFrame([dict(city_id=10, level='ADM2', admin_id='inside', core_comparison_defined=True),
                             dict(city_id=11, level='ADM2', admin_id='', core_comparison_defined=False)]).set_index(['city_id', 'level'])
        result = core_summary(annual, named, core)
        independently_check_core(result, annual, named, core)
        self.assertEqual(result.total_km2.tolist(), [100., 100.])
        self.assertAlmostEqual(result.outside_all_source_lower.iloc[0], .699999)
        self.assertTrue(pd.isna(result.outside_conditional.iloc[1]))


if __name__ == '__main__':
    unittest.main()
