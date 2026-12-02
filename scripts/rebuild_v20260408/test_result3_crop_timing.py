"""Synthetic checks run before any real timing-outcome calculation."""
from datetime import date
import unittest

import numpy as np
import pandas as pd

from build_result3_crop_timing import calendar_support, monthly_support, joint_difference


class CalendarTests(unittest.TestCase):
    def records(self, start, end):
        return pd.DataFrame({"Harvest_start":[start],"Harvest_end":[end],"normalized_weight":[1.]})

    def test_cross_year(self):
        x=calendar_support(self.records(350,15),0,date(2019,1,1),date(2019,12,31))
        self.assertEqual(x.sum(),31)
        self.assertEqual(x[0],1)
        self.assertEqual(x[100],0)

    def test_leap_month_day_alignment(self):
        x=calendar_support(self.records(60,60),0,date(2020,1,1),date(2020,12,31))
        self.assertEqual(x[60],1)  # March1, not February29
        self.assertEqual(x[59],0)

    def test_actual_leap_extension(self):
        x=calendar_support(self.records(59,59),1,date(2020,1,1),date(2020,12,31))
        self.assertEqual(x[58:61].tolist(),[1,1,0])

    def test_inclusive_endpoint(self):
        x=calendar_support(self.records(10,10),30,date(2019,1,1),date(2019,12,31))
        self.assertEqual(x.sum(),31)

    def test_year_round_union(self):
        x=calendar_support(self.records(150,120),60,date(2020,1,1),date(2020,12,31))
        self.assertTrue((x==1).all())

    def test_weighted_overlapping_records(self):
        r=pd.DataFrame({"Harvest_start":[1,1],"Harvest_end":[365,365],"normalized_weight":[.3,.7]})
        self.assertTrue((calendar_support(r,90)==1).all())

    def test_joint_bootstrap_mask(self):
        a=np.array([1,np.nan,4,9.]);b=np.array([0,2,np.nan,3.])
        x,mask=joint_difference(a,b)
        self.assertEqual(x.tolist(),[1,6])
        self.assertEqual(np.where(mask)[0].tolist(),[0,3])

    def test_legacy_midpoint_preserved(self):
        self.assertEqual(monthly_support(self.records(1,31),0).tolist(),[1]+[0]*11)


if __name__=="__main__": unittest.main()
