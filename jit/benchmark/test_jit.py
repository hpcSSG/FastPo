import itertools
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np

from jit import Water, Plan, generate, identify
from jit.model import MODELS
from jit.runtime import prepare, reference, validate
from bench import lattice


class TestWater(unittest.TestCase):
    def test_identification(self):
        for name,(oh,hh,q,sig,eps) in MODELS.items():
            model = Water.preset(name)
            sites = [(a,sig if i==0 else 1.,eps if i==0 else 0.) for i,a in enumerate(q)]
            distances = [oh,oh,hh]+([.01577] if len(q)==4 else [])
            pairs = list(itertools.combinations(range(len(q)),2))
            def recognize():
                return identify(sites,distances,pairs,model.cutoff,model.alpha)
            self.assertEqual(model,recognize())
            pairs.pop()
            with self.assertRaises(ValueError):
                recognize()
            pairs.append((len(q)-2,len(q)-1))
            sites[1]=(q[1],.1,.01)
            with self.assertRaises(ValueError):
                recognize()

    def test_elimination(self):
        for name in MODELS:
            src = generate(Water.preset(name),8)
            self.assertEqual(src.count("* electro(r2, inv)"),9)
            self.assertEqual(src.count("oxygen(r2, inv)"),1)
            self.assertEqual(src.count("float3 d = delta"),10 if name=="TIP4P/Ice" else 9)
            self.assertNotIn("float3 d = delta",generate(Water.preset(name),8,True))
        with self.assertRaises(ValueError):
            generate(Water.preset("TIP3P"),3)

    def test_periodic_screen(self):
        model,x,L = lattice('TIP3P')
        for box in [L,np.full(3,2.)]:
            subset = x[:47]%box
            # Keep the same geometry in a smaller box.
            d = x[:47]-x[:47,:1]
            d -= L*np.rint(d/L)
            subset = (subset[:,:1]+d)%box
            y,off,nb,box,_,share = prepare(model,subset,box)
            self.assertEqual(share,box[0]>3)
            for i in range(len(y)):
                delta = y[i,:,None,None,:]-y[None,:,:,:]
                delta -= box*np.rint(delta/box)
                contacts = np.any(np.linalg.norm(delta,axis=-1)<model.cutoff,axis=(0,2))
                ids = set(nb[off[i]:off[i+1]])
                self.assertNotIn(i,ids)
                self.assertTrue(set(np.flatnonzero(contacts))-{i} <= ids)

    def test_invalid(self):
        model,x,L = lattice("TIP3P")
        with self.assertRaises(ValueError):
            prepare(model,x,np.eye(3))
        with self.assertRaises(ValueError):
            prepare(model,x,[1.,2.,3.])
        x[0,0,1]=np.nan
        with self.assertRaises(ValueError):
            prepare(model,x,L)
        with self.assertRaises(ValueError):
            validate(np.ones((1,3,3)),np.zeros((1,3,3)),[0])

    def test_net_force(self):
        for name in MODELS:
            model,x,L = lattice(name)
            forces = reference(model,x[:17],L,range(17))
            np.testing.assert_allclose(forces.sum(axis=(0,1)),0,atol=1e-8)

    @unittest.skipUnless(os.getenv('FASTPO_TEST_GPU')=='1','requires CUDA device')
    def test_gpu(self):
        with tempfile.TemporaryDirectory() as cache:
            for name in MODELS:
                m,x,L = lattice(name)
                args = m,x[:131],L
                p = Plan(*args,cache=cache)
                self.assertEqual(len(p.report['candidates']),16,p.report)
                self.assertEqual(p.report['checked'],131)
                saved = p.run().get()
                second = Plan(*args,cache=cache)
                self.assertTrue(second.report['cache_hit'])
                np.testing.assert_array_equal(saved,second.run().get())
            for f in Path(cache).glob("*.json"):
                f.write_text("malformed")
            self.assertFalse(Plan(*args,cache=cache).report['cache_hit'])
            m,x,L = lattice('TIP3P',side=7)
            self.assertEqual(len(Plan(m,x,L,cache=cache).report['candidates']),8)


if __name__ == '__main__':
    unittest.main()
