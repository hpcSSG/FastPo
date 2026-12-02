import unittest
from trace_summary import category

class TraceTests(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(category('void grouped_bonded::evaluate<float>()'),'bonded')
        self.assertEqual(category('void NvOpenMM::fusedLangevinMiddleStep<double>()'),'integrator')
        self.assertEqual(category('NvOpenMM::cuda_centroids_small()'),'barostat')
        self.assertEqual(category('void ca_piece_352_force::piece_list_force<>()'),'nonbonded')
        self.assertEqual(category('some_unknown_kernel'),'other')
        self.assertEqual(category('gridSpreadCharge'),'nonbonded')
        self.assertEqual(category('sortBuckets'),'nonbonded')
        self.assertEqual(category('scalePositions'),'barostat')
        self.assertEqual(category('generateRandomNumbers'),'integrator')

if __name__=='__main__':unittest.main()
