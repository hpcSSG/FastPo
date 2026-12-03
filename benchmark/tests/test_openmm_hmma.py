import math
import unittest
from openmm_hmma.make_patch import threshold, once
from openmm_hmma.validate import compare_forces


class PrefilterContract(unittest.TestCase):
    def test_reject_subtolerance_force_difference(self):
        import numpy as np
        reference = np.ones((2, 3), dtype=np.float64)
        changed = reference.copy()
        changed[0, 0] = np.nextafter(1., 2.)
        with self.assertRaises(ValueError):
            compare_forces(changed, reference)
        self.assertEqual(compare_forces(reference, reference)['exact_components'], 6)

    def test_scale_and_guard(self):
        for cutoff in (1.e-6, .7, 1., 1.2, 8., 1.e6):
            scale, k = threshold(cutoff)
            self.assertTrue(128 <= scale*cutoff < 256)
            self.assertEqual(math.frexp(scale)[0], .5)
            self.assertGreater(k, (scale*cutoff+math.sqrt(3))**2+2)
            self.assertLess(k, 4194304)

    def test_unsupported_cutoff(self):
        for cutoff in (0, -1, float('nan'), float('inf'), 1.e7):
            with self.assertRaises(ValueError):
                threshold(cutoff)

    def test_anchor_fail_closed(self):
        for source in ('missing', 'xx'):
            with self.assertRaises(ValueError):
                once(source, 'x', 'new')
        self.assertEqual(once('axc', 'x', 'b'), 'abc')
