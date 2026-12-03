import unittest
import copy
import json
from pathlib import Path


class CupoReproContractTest(unittest.TestCase):
    def test_generators_reject_unrecognized_vendor_code(self):
        from cupo_repro.capture import generate as capture
        from cupo_repro.reference import generate as reference
        for generate in (capture, reference):
            with self.assertRaisesRegex(ValueError, 'identity|fingerprint'):
                generate('unknown vendor code')

    def test_second_target_iteration_and_summary_layout(self):
        from cupo_repro.contract import logical_targets, summary
        self.assertEqual(logical_targets(352, 384)[-1], 735)
        self.assertEqual(len(logical_targets(76, 150)), 226)
        raw = [0]*11
        final = [0]*11
        raw[10] = 0x80000001
        final[10] = 1
        self.assertEqual(summary(raw, final), [2, 1, 0x60000000, 0x40000000])
        with self.assertRaises(ValueError):
            logical_targets(353, 384)

    def test_evidence_and_comparison_reject_mismatches(self):
        from cupo_repro.summarize import compare
        root = Path(__file__).resolve().parents[1]
        for scale in (45, 90):
            base = root/'cupo_repro/results'
            measured = json.loads((base/f'final-{scale}.json').read_text())
            capture = json.loads((base/f'capture-{scale}.json').read_text())
            original = json.loads((root/f'cupo_counts/results/count-{scale}.json').read_text())
            result = compare(measured, capture, original)
            self.assertEqual(result['retained_pairs'], original['records'][0]['counters']['fast_retained'])
            self.assertEqual(result['atoms'], 23558*scale)
            changed = copy.deepcopy(measured)
            changed['validation'][13] = 1
            with self.assertRaises(ValueError):
                compare(changed, capture, original)
            changed = copy.deepcopy(measured)
            changed['own_ms'][0] = float('nan')
            with self.assertRaises(ValueError):
                compare(changed, capture, original)


if __name__ == '__main__':
    unittest.main()
