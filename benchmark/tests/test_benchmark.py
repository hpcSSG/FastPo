import unittest
from nptbench.scaling import shape_for_cells, next_probe, admissible_cells
from nptbench.validation import classify_failure, can_reuse

class ScaleTests(unittest.TestCase):
    def test_resume_requires_exact_settings(self):
        record={'status':'ok','input_sha256':'a','steps':250,'timestep_fs':2}
        self.assertTrue(can_reuse(record,{'input_sha256':'a','steps':250,'timestep_fs':2}))
        self.assertFalse(can_reuse(record,{'input_sha256':'b','steps':250}))
        self.assertFalse(can_reuse(record,{'steps':100}))
        self.assertFalse(can_reuse(dict(record,status='error'),{'steps':250}))
    def test_balanced_candidates(self):
        values=admissible_cells(1000)
        self.assertEqual(values,sorted(set(values)))
        self.assertIn(8,values)
        self.assertNotIn(997,values)
        for cells in values:
            a,b,c=shape_for_cells(cells)
            self.assertLessEqual(c/a,2)
    def test_shape(self):
        for n in range(1, 101):
            a,b,c=shape_for_cells(n)
            self.assertEqual(a*b*c,n)
        self.assertEqual(shape_for_cells(8),(2,2,2))

    def test_failures(self):
        self.assertEqual(classify_failure('CUDA_ERROR_OUT_OF_MEMORY'),'gpu_oom')
        self.assertEqual(classify_failure('Particle coordinate is NaN'),'numerical_error')
        self.assertEqual(classify_failure('killed', -9),'killed')
        self.assertEqual(classify_failure('std::bad_alloc'),'error')

    def test_bracket(self):
        self.assertEqual(next_probe(8,None),16)
        self.assertEqual(next_probe(8,16),12)
        self.assertIsNone(next_probe(15,16))

if __name__=='__main__': unittest.main()
