import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CupoCountEvidenceTest(unittest.TestCase):
    def test_real_launch_counts_and_force_preservation(self):
        for scale in (45, 90):
            measured = json.loads((ROOT / f'cupo_counts/results/count-{scale}.json').read_text())
            control = json.loads((ROOT / f'cupo_counts/results/control-{scale}.json').read_text())
            self.assertEqual(measured['fixture_sha256'], control['fixture_sha256'])
            self.assertEqual(measured['force_shape'], [23558*scale, 3])
            records = measured['records']
            self.assertEqual(len(records), 3)
            for row in records + control['records']:
                self.assertEqual(row['matched_launches'], 1)
                self.assertEqual(row['different_force_components'], 0)
                self.assertEqual(row['force_error_vs_original_cupo']['max_abs'], 0)
            self.assertTrue(all(row['counters'] == records[0]['counters'] for row in records))
            counts = records[0]['counters']
            self.assertGreater(counts['entry_ctas'], 0)
            self.assertEqual(counts['fast_fallbacks'], 0)
            self.assertEqual(counts['general_ctas'], 0)
            for prefix in ('fast', 'general'):
                self.assertEqual(counts[prefix+'_retained'], counts[prefix+'_zero_class']+counts[prefix+'_lj_class'])
                self.assertLessEqual(counts[prefix+'_distance_passes'], counts[prefix+'_retained'])
                self.assertLessEqual(counts[prefix+'_retained'], counts[prefix+'_geometry_owned'])
            old = next(x for x in json.loads((ROOT/'screening/results/summary.json').read_text())['scales'] if x['scale']==scale)
            self.assertEqual(old['fixture_metadata']['input_sha256'], measured['fixture_sha256'])

    def test_unknown_vendor_code_is_rejected(self):
        from cupo_counts.instrument import generate
        with self.assertRaisesRegex(ValueError, 'Unexpected PTX identity'):
            generate('unrecognized kernel')


if __name__ == '__main__':
    unittest.main()
