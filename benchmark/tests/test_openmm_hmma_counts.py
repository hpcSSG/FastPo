import unittest
from openmm_hmma.counts import mask_metrics, summarize


class MaskCounts(unittest.TestCase):
    def test_same_pairs_different_warp_work(self):
        scattered = mask_metrics([0xffff]*32)
        packed = mask_metrics([sum(1 << ((lane+j)&31) for j in range(16)) for lane in range(32)])
        self.assertEqual(scattered['candidate_slots_after'], 512)
        self.assertEqual(packed['candidate_slots_after'], 512)
        self.assertEqual(scattered['predicted_steps_after'], 32)
        self.assertEqual(packed['predicted_steps_after'], 16)

    def test_empty_and_padding(self):
        self.assertEqual(mask_metrics([0]*32)['predicted_steps_after'], 0)
        padded = mask_metrics([0xffffffff]*32, (1<<17)-1, (1<<19)-1)
        self.assertEqual(padded['valid_pairs_before'], 17*19)
        self.assertEqual(padded['valid_pairs_after'], 17*19)
        self.assertEqual(padded['candidate_slots_after'], 1024)

    def test_reject_inconsistent_counter_record(self):
        record = dict(ordinary_tiles=1, screened_tiles=1, candidate_slots_before=1024,
                      candidate_slots_after=512, valid_pairs_before=1024, valid_pairs_after=512,
                      exact_pairs_before=500, exact_pairs_after=500, warp_steps_before=32,
                      predicted_steps_after=32, actual_steps_after=32, empty_tiles=0,
                      fallback_tiles=0, false_negatives=0)
        out = summarize(record)
        self.assertEqual(out['pair_reduction_fraction'], .5)
        self.assertEqual(out['empty_step_fraction'], 0)
        self.assertEqual(out['active_lane_fraction_in_executed_steps'], .5)
        for key in ('false_negatives', 'actual_steps_after', 'exact_pairs_after'):
            broken = dict(record)
            broken[key] += 1
            with self.assertRaises(ValueError):
                summarize(broken)
