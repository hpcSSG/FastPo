import unittest
from piece_force.worker_model import stream_interval, worker_intervals, reserve_warps
from piece_force.model import pair_owner


class NativeStreamTest(unittest.TestCase):
    def test_aggregate_reservation_prevents_two_ended_overlap(self):
        from itertools import permutations
        requests=[(4000,400,4000,400),(5000,500,5000,500),(2000,200,2000,200),(0,0,0,0)]
        for order in permutations(requests):
            result=reserve_warps(order,2048)
            self.assertLessEqual(result['accepted_zero_records']+result['accepted_lj_records'],2048)
            self.assertEqual(result['full_records'],2200)
            self.assertEqual(result['full_pairs'],22000)
            self.assertTrue(result['overflow'])
        full=reserve_warps(requests[:2],2048)
        self.assertFalse(full['overflow'])
        self.assertEqual(full['accepted_zero_records']+full['accepted_lj_records'],1800)

    def test_all_slices_cross_records_and_odd_tail(self):
        records=[(0,0b10101),(3,0x80000001),(5,0b110110)]
        total=9
        expected=[pair_owner(records,i) for i in range(total)]
        for begin in range(total+1):
            for end in range(begin,total+1):
                for unroll in (1,2):
                    self.assertEqual(stream_interval(records,begin,end,unroll),expected[begin:end])

    def test_partition_has_no_missing_or_duplicated_ordinals(self):
        for total in (0,1,31,511,512,513,262143):
            intervals=worker_intervals(total)
            self.assertEqual(len(intervals),512)
            self.assertEqual(sum(end-begin for begin,end in intervals),total)
            self.assertEqual(intervals[0][0],0)
            self.assertEqual(intervals[-1][1],total)
            self.assertTrue(all(intervals[i][1]==intervals[i+1][0] for i in range(511)))

    def test_invalid_stream_is_rejected(self):
        for args in ([(-1,1)],[ (0,0) ],[(0,1),(3,1)]):
            with self.assertRaises(ValueError): stream_interval(args,0,1)
        with self.assertRaises(ValueError): stream_interval([(0,1)],0,2)
