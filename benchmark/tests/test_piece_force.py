import unittest
import sqlite3
import tempfile
import json
import shutil
from pathlib import Path
from contextlib import closing


class PieceQueueTest(unittest.TestCase):
    def test_packed_prefix_and_two_ended_record_mapping(self):
        from piece_force.model import pack_record, unpack_record, queue_slot, pair_owner
        word = pack_record(735, 10, 262143)
        self.assertEqual(unpack_record(word), (735, 10, 262143))
        self.assertEqual(queue_slot(0, False), 0)
        self.assertEqual(queue_slot(0, True), 2047)
        self.assertEqual(queue_slot(1023, True), 1024)
        records = [(0, 0b10101), (3, 0b1000)]
        self.assertEqual([pair_owner(records, i) for i in range(4)], [(0,0), (0,2), (0,4), (1,3)])
        with self.assertRaises(ValueError):
            pack_record(1024, 0, 0)

    def test_modular_pair_cancellation(self):
        from piece_force.model import native_pair_sum
        self.assertEqual(native_pair_sum([2147483647, 2147483647, 3]), 1)
        self.assertEqual(native_pair_sum([2147483647, -2147483647]), 0)

    def test_trace_requires_exact_variant_coverage_and_dimensions(self):
        from piece_force.trace import read_trace
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'trace.sqlite'
            with closing(sqlite3.connect(path)) as db, db:
                db.executescript('CREATE TABLE StringIds(id INTEGER,value TEXT); CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(demangledName INTEGER,start INTEGER,end INTEGER,gridX INTEGER,gridY INTEGER,gridZ INTEGER,blockX INTEGER,blockY INTEGER,blockZ INTEGER,registersPerThread INTEGER,staticSharedMemory INTEGER,dynamicSharedMemory INTEGER);')
                db.execute('INSERT INTO StringIds VALUES(1,?)',('void ca_piece_352_force::piece_list_force<CaEwald>()',))
                db.executemany('INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES(1,?,?,13600,1,1,512,1,1,64,288,48640)',[(0,1000),(2000,4000)])
            self.assertEqual(read_trace(path,2,13600)['samples_ms'],[.001,.002])
            with self.assertRaisesRegex(ValueError,'coverage'):read_trace(path,3,13600)
            with self.assertRaisesRegex(ValueError,'dimensions'):read_trace(path,2,27880)
            with closing(sqlite3.connect(path)) as db, db:db.execute('UPDATE StringIds SET value="ca_piece_n352_tc16_force::piece_list_force"')
            with self.assertRaisesRegex(ValueError,'variant'):read_trace(path,2,13600)

    def test_performance_records_require_valid_full_forces(self):
        from piece_force.summarize import validate_record
        with self.assertRaises(ValueError):validate_record({'valid':False},'own',45)

    def test_real_native_and_forced_fallback_evidence(self):
        from piece_force.summarize import summarize
        root=Path(__file__).resolve().parents[1]
        folder=root/'piece_force/results'
        result=summarize(folder/'profiles')
        for scale,case in zip((45,90),result['cases']):
            self.assertEqual(case['different_force_components'],0)
            self.assertEqual(case['full_force_nrmse'],0)
            vendor=json.loads((root/f'cupo_counts/results/count-{scale}.json').read_text())['records'][0]['counters']
            self.assertEqual(case['counters']['retained_pairs'],vendor['fast_retained'])
            self.assertEqual(case['counters']['strict_cutoff_passes'],vendor['fast_distance_passes'])
            fallback=json.loads((folder/f'fallback-{scale}.json').read_text())
            self.assertTrue(fallback['valid'])
            self.assertEqual(fallback['different_force_components'],0)
            self.assertEqual(fallback['counters']['queue_overflow_ctas'],fallback['counters']['entry_ctas'])
        with tempfile.TemporaryDirectory() as temp:
            changed=Path(temp)/'profiles';shutil.copytree(folder/'profiles',changed)
            path=changed/'own-45-r0.json';data=json.loads(path.read_text());data['ptx_sha256']='different-build';path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,'fingerprint'):summarize(changed)


if __name__ == '__main__':unittest.main()
