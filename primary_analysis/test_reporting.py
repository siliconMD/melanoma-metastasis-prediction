import unittest
import numpy as np
from .reporting import holm_adjust

class ReportingTests(unittest.TestCase):
    def test_holm_adjustment_preserves_original_order(self):
        np.testing.assert_allclose(holm_adjust([.04,.01,.03]),[.06,.03,.06])

    def test_holm_adjustment_is_monotone_when_sorted(self):
        values=holm_adjust([.20,.01,.05,.03])
        ordered=values[np.argsort([.20,.01,.05,.03],kind='mergesort')]
        self.assertTrue(np.all(np.diff(ordered)>=0))

    def test_holm_rejects_invalid_values(self):
        for values in [[],[.1,np.nan],[-.1,.2],[1.1,.2],[[.1,.2]]]:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    holm_adjust(values)

if __name__=='__main__':
    unittest.main()
