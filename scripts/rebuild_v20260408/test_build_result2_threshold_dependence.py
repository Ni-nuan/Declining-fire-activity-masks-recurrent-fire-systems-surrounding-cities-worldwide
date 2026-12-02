"""Focused pre-execution checks of boundaries and rejected invalid panels."""

import unittest

import pandas as pd

from build_result2_threshold_dependence import count_years, overlap, validate_panel


def fixture():
    rows = []
    for unit, hit_years in [(1, 8), (2, 10), (3, 12)]:
        for offset, year in enumerate(range(2003, 2023)):
            hit = offset < hit_years
            rows.append(dict(city_id=unit, zone="outer", year=year, city_name=str(unit),
                             country="X", region="R", extent_flag=hit,
                             persistence_flag=hit, activity_flag=False,
                             dimension_count=2*int(hit), multi_exceed=hit))
    return pd.DataFrame(rows)


class ThresholdTests(unittest.TestCase):
    def test_inclusive_year_boundaries_and_overlap(self):
        panel = fixture()
        validate_panel(panel, 3)
        counts = count_years(panel, 2)
        self.assertEqual(counts.tolist(), [8, 10, 12])
        self.assertEqual([int(counts.ge(y).sum()) for y in [8, 10, 12]], [3, 2, 1])
        self.assertEqual(overlap({1, 2, 3}, {2, 3})["jaccard"], 2/3)

    def test_attribute_boundary(self):
        panel = fixture()
        panel.loc[0, ["persistence_flag", "multi_exceed"]] = False
        panel.loc[0, "dimension_count"] = 1
        validate_panel(panel, 3)
        self.assertEqual(count_years(panel, 1).iloc[0], 8)
        self.assertEqual(count_years(panel, 2).iloc[0], 7)
        self.assertEqual(count_years(panel, 3).sum(), 0)

    def test_missing_year_rejected(self):
        with self.assertRaises(AssertionError):
            validate_panel(fixture().iloc[1:], 3)

    def test_duplicate_rejected(self):
        panel = fixture()
        with self.assertRaises(AssertionError):
            validate_panel(pd.concat([panel, panel.iloc[:1]]), 3)

    def test_flag_and_primary_mismatch_rejected(self):
        for column, value in [("dimension_count", 1), ("multi_exceed", False),
                              ("extent_flag", None)]:
            panel = fixture()
            if value is None:
                panel[column] = panel[column].astype("boolean")
            panel.loc[0, column] = value
            with self.assertRaises(AssertionError):
                validate_panel(panel, 3)


if __name__ == "__main__":
    unittest.main()
