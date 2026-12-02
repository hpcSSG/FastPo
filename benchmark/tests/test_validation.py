import unittest
from nptbench.validation import validate_periodic_energy,classify_failure

class ValidationTest(unittest.TestCase):
    def test_extensive_energy_passes(self):
        validate_periodic_energy(-349000*128,128,-349000,.01)
        validate_periodic_energy(-349001*128,128,-349000,.01)

    def test_finite_but_wrong_energy_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError,'VALIDATION_FAILURE'):
            validate_periodic_energy(-336039525,128,-349000,.01)
        self.assertEqual(classify_failure('VALIDATION_FAILURE: energy mismatch'),'numerical_error')
        self.assertEqual(classify_failure('',-11),'backend_crash')

    def test_nonfinite_energy_is_numerical_failure(self):
        self.assertEqual(classify_failure('RuntimeError: Nonfinite potential energy'),'numerical_error')
        self.assertEqual(classify_failure('openmm.OpenMMException: Particle coordinate is NaN'),'numerical_error')

if __name__=='__main__':unittest.main()
