"""CPU checks for the generated piece ABI. GPU validation is in run.py."""
from unittest import TestCase
from jit.cupo_piece import Layout, candidates, source


class PieceGraph(TestCase):
    def test_layout(self):
        a = source(Layout(352, 2048), 'fastpo_lib')
        b = source(Layout(416, 2304), 'fastpo_lib_opt', resident=True)
        self.assertIn('meta[64],state', a)
        self.assertIn('meta[68],state', b)
        self.assertIn('meta[58+k]', b)
        self.assertIn('meta[61+k]', b)
        self.assertIn('meta[45+tid/32]', b)
        self.assertNotIn('masks[11]', b)
        self.assertIn('shared+39168/4', b)
        self.assertIn('recordPrefix<2304', b)
        self.assertIn('2303-index', b)
        self.assertIn('2303-recordPrefix', b)
        self.assertEqual(b.count('step=2048;step;'), 2)
        self.assertIn('packHalf(float(z),2048.f)', b)
        self.assertIn('__launch_bounds__(512,2)', b)
        self.assertEqual(Layout(416,2304).shared, 57600)
        self.assertEqual(Layout(352,2048).shared, 48640)

    def test_split(self):
        for width in [352,416]:
            plans = list(candidates(width,(.9,2.92028975),2))
            self.assertEqual(len({name for name,_,_ in plans}), 14)
            for name,layout,code in plans:
                self.assertEqual(layout.width, width)
                self.assertIn('void '+name+'(', code)
                self.assertIn('flags=2;', code)
                self.assertEqual('screened(r2,ir)' in code, '_rat_' in name)
                self.assertNotIn('#include',code)
                self.assertEqual(code.count('__global__'),1)
                self.assertIn('const unsigned* cells,unsigned* force,bool halfSplit,int flags',code)
                self.assertIn('atomicAdd(force+id',code)

    def test_guard(self):
        for bad in [(704,2048), (416,2112)]:
            with self.assertRaises(ValueError):
                Layout(*bad)
        with self.assertRaises(ValueError):
            source(Layout(352,2048),'fastpo_bad',split=(.9,4),flags=0,rational=True)
        self.assertTrue(all('_rat_' not in name for name,_,_ in candidates(352,(.9,4.),0)))
        self.assertNotIn('split.cutoff=',source(Layout(352,2048),'fastpo_lib'))
