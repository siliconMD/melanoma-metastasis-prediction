import unittest
import numpy as np
import pandas as pd
from .diagnostics import calibration_interval,calibration_points

class DiagnosticsTests(unittest.TestCase):
    def test_calibration_known_solution(self):
        p=np.repeat([.2,.5,.8],100)
        y=np.concatenate([np.r_[np.ones(k),np.zeros(100-k)] for k in [20,50,80]])
        r=calibration_interval(y,p)
        self.assertAlmostEqual(r['intercept'],0,places=12)
        self.assertAlmostEqual(r['slope'],1,places=12)
        self.assertLess(r['intercept_low'],0);self.assertGreater(r['intercept_high'],0)
        self.assertLess(r['slope_low'],1);self.assertGreater(r['slope_high'],1)

    def test_calibration_invalid_inputs_fail(self):
        for y,p in [([0,1],[.5,.5]),([0,0],[.2,.3]),([0,1],[.2,1.1]),([0,1],[.2,np.nan]),([0,2],[.2,.8]),([0,1],[.2])]:
            with self.subTest(y=y,p=p),self.assertRaises(ValueError):calibration_interval(y,p)

    def test_calibration_points_are_complete_and_deterministic(self):
        y=np.tile([0,1],50);p=np.repeat(np.linspace(.01,.99,10),10)
        a=calibration_points(y,p);b=calibration_points(y,p)
        pd.testing.assert_frame_equal(a,b)
        self.assertEqual(len(a),10);self.assertEqual(int(a.n.sum()),100)

if __name__=='__main__':unittest.main()
