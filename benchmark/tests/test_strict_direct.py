import unittest


class StrictDirectTest(unittest.TestCase):
    def test_installed_c_api_layout_contract(self):
        import ctypes
        from dhfr_matched.cupo_direct import Pair,Direct,PhysicalPair
        self.assertEqual((ctypes.sizeof(Pair),ctypes.sizeof(Direct),ctypes.sizeof(PhysicalPair)),(56,160,40))

    def test_shape_dtype_and_nonfinite_are_rejected(self):
        import numpy as np
        from dhfr_matched.strict_bench import force_metrics
        ref=np.ones((4,3),dtype=np.float64)
        for value in (np.ones((3,4)),ref.astype(np.float32),ref*np.nan):
            with self.assertRaises(ValueError):force_metrics(value,ref)
        self.assertEqual(force_metrics(ref,ref)['nrmse'],0)
