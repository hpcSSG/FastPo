import unittest
from openmm_hmma.compact import compact_tasks, validate_metrics


class CompactTasks(unittest.TestCase):
    def test_nonfinite_or_excessive_error_is_rejected(self):
        validate_metrics(dict(nrmse=1.e-7,max_scaled=1.e-4,max_abs=.001))
        for key in ('nrmse','max_scaled','max_abs'):
            for value in (float('nan'),float('inf')):
                metrics=dict(nrmse=1.e-7,max_scaled=1.e-4,max_abs=.001)
                metrics[key]=value
                with self.assertRaises(ValueError): validate_metrics(metrics)
        with self.assertRaises(ValueError): validate_metrics(dict(nrmse=1.e-5,max_scaled=0,max_abs=0))

    def test_scattered_survivors_fill_warps(self):
        tasks = compact_tasks([0xffff]*32)
        self.assertEqual(len(tasks), 512)
        self.assertEqual(len(set(tasks)), 512)
        self.assertEqual((len(tasks)+31)//32, 16)
        self.assertEqual(tasks, [a*32+b for a in range(32) for b in range(16)])

    def test_dense_empty_and_padding(self):
        self.assertEqual(compact_tasks([0]*32), [])
        self.assertEqual(compact_tasks([0xffffffff]*32), list(range(1024)))
        tasks = compact_tasks([0xffffffff]*32, (1<<17)-1, (1<<19)-1)
        self.assertEqual(len(tasks), 323)
        self.assertEqual((len(tasks)+31)//32, 11)
        self.assertTrue(all(t//32<17 and t%32<19 for t in tasks))

    def test_validate_mask_width(self):
        for masks in ([0], [-1]*32, [1<<32]*32):
            with self.assertRaises(ValueError): compact_tasks(masks)
