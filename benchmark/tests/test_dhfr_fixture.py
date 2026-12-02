import struct
import tempfile
from pathlib import Path
import unittest


class DhfrFixtureTest(unittest.TestCase):
    def test_graph_capture_must_cover_every_force_call(self):
        from dhfr_matched.summarize import validate_pair_capture
        item={'engine':'cupo-pme','calls':60,'kernels':[{'kernel':'piece_list_force<CaEwald>','calls':39}]}
        with self.assertRaises(ValueError):validate_pair_capture(item)
        item['kernels'][0]['calls']=60
        validate_pair_capture(item)

    def test_binary_contract_is_unpadded_and_has_reference_force_tail(self):
        try:
            from dhfr_matched.fixture import write_fixture
        except ImportError:self.fail('Matched DHFR fixture writer is missing')
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'test.bin'
            write_fixture(p,[[1,2,3,.1,.2,.3],[4,5,6,-.1,.2,.3]],
                          [[0,1,0,1,0]],[[1,2,3],[-1,-2,-3]],
                          [.9,2.9,10,11,12])
            data=p.read_bytes()
            self.assertEqual(len(data),32+2*24+20+2*24)
            self.assertEqual(struct.unpack_from('<III',data),(0x44484652,2,1))
            self.assertEqual(struct.unpack_from('<ii',data,32+2*24),(0,1))
            self.assertEqual(struct.unpack_from('<3d',data,len(data)-24),(-1,-2,-3))

    def test_invalid_reference_shape_is_rejected(self):
        try:
            from dhfr_matched.fixture import write_fixture
        except ImportError:self.fail('Matched DHFR fixture writer is missing')
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                write_fixture(Path(folder)/'bad.bin',[[1,2,3,.1,.2,.3]],[],[],[.9,2.9,10,11,12])
