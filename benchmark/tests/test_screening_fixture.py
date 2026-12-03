import unittest
import numpy as np
from screening.prepare import build_candidates,HEADER


class ScreeningFixtureTest(unittest.TestCase):
    def test_periodic_neighbor_coverage_and_target_partition(self):
        rng=np.random.default_rng(51)
        for box in [np.array([.7,1.8,4.1]),np.array([3.1,4.2,5.3]),np.array([20.,20.,20.])]:
            xyz=np.asarray(rng.uniform(-1,1,(80,3))*box,np.float32)
            (_,targets,offsets,neighbors,mo),meta=build_candidates(xyz,1.,box)
            self.assertEqual(sorted(targets[targets>=0].tolist()),list(range(80)))
            for p,rows in enumerate(targets):
                ids=neighbors[offsets[p]:offsets[p+1]];valid=ids[ids>=0]
                self.assertEqual(len(valid),len(set(valid.tolist())))
                self.assertEqual(len(ids)%32,0)
                self.assertEqual(mo[p+1]-mo[p],64*(len(ids)//32))
                for i in rows[rows>=0]:
                    delta=xyz.astype(np.float64)-xyz[i];delta-=np.floor(delta/box+.5)*box
                    expected=set(np.flatnonzero(np.sum(delta*delta,axis=1)<1.).tolist())
                    self.assertTrue(expected.issubset(set(valid.tolist())))
            self.assertEqual(meta['total_masks'],int(mo[-1]))

    def test_partial_piece_and_empty_input_schema(self):
        for n in [0,1,65]:
            arrays,meta=build_candidates(np.zeros((n,3),np.float32),1.,[20.,20.,20.])
            self.assertEqual(meta['atoms'],n);self.assertEqual(HEADER.size,56)
            self.assertEqual(arrays[1].shape,((n+63)//64,64))

    def test_nonfinite_coordinates_fail(self):
        with self.assertRaises(ValueError):build_candidates(np.array([[np.nan,0,0]],np.float32),1.,[20.,20.,20.])

if __name__=='__main__':unittest.main()
