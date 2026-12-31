import os
import unittest
import numpy as np
from bench import lattice
from jit import AutoPlan, Water
from jit.auto import Pipeline, paths
from jit.half import compose, site_math, site_order, geometry
from jit.runtime import reference, validate

gpu = unittest.skipUnless(os.getenv("FASTPO_TEST_GPU") == "1", "requires SM80+")


class TestAuto(unittest.TestCase):
    def test_specialization(self):
        ice = Water.preset("TIP4P/Ice")
        self.assertEqual(site_order(ice, "charge"), (3, 1, 2))
        self.assertEqual(site_math(ice, "charge").count("Vector v=increment"), 9)
        self.assertNotIn("oxygen(", site_math(ice, "charge"))
        self.assertNotIn("screened(", site_math(ice, "lj"))
        self.assertEqual(site_math(ice, "lj").count("Vector v=increment"), 1)
        for name in ("SPC/E", "TIP3P"):
            m = Water.preset(name)
            self.assertTrue(all(k.startswith("fused") for k, _ in paths(m)))
            with self.assertRaises(ValueError):
                site_order(m, "charge")
        self.assertGreater(np.prod(geometry(ice,[28,27,28],"lj")[2]),10000)

    def test_lj_tile(self):
        model = Water.preset("TIP4P/Ice")
        opts = dict(balanced=True, guarded=True, accumulation="compact")
        cfg = (96,320,128)
        source, size, stride, _ = compose(model,[28,27,21],cfg,part="lj",**opts)
        self.assertIn("maskSlots=960",source)
        self.assertEqual((size,stride),(17424,16))
        with self.assertRaises(ValueError):
            compose(model,[28,27,21],cfg,part="charge",**opts)
        tiles = {stages[1][0] for name,stages in paths(model) if name=="split_hhm"}
        self.assertTrue({cfg,(96,512,256)} <= tiles)

    @gpu
    def test_split_xy(self):
        import cupy as cp
        m, x, L = lattice("TIP4P/Ice",23)
        x = x[np.r_[0:64, 22*23:23*23, -36:0]].astype("f")
        box = np.array([*L,.19,0,0],dtype="f")
        x -= L*np.rint((x-x[:,:1])/L)
        x[:, :, 0] += box[3]*x[:, :1, 1]/box[1]
        shift = np.floor(x[:,:,1]/box[1])
        x[:,:,1] -= shift*box[1]
        x[:,:,0] -= shift*box[3]
        rows = np.arange(len(x))
        for path in ("split","split_fp32","split_hhm"):
            passes = next(opts for name, opts in paths(m) if name == path)
            p = Pipeline(m,cp.asarray(x),box,passes)
            for frame in (x,x + np.float32(.012)):
                p.launch(cp.asarray(frame))
                p.check()
                validate(p.output.get(),reference(m,frame,box[:3],rows,float(box[3])),rows)

    @gpu
    def test_hhm_overflow_replay(self):
        import cupy as cp
        from unittest.mock import patch
        m,x,L = lattice("TIP4P/Ice",23)
        x = x[:2].astype("f")
        L = L.astype("f")
        # Force this worker even if the tiny snapshot would favor fusion.
        split = next(item for item in paths(m) if item[0] == "split_hhm")
        with patch("jit.auto.paths", return_value=[split]):
            plan = AutoPlan(m,x,L,samples=2,iterations=1)
        close = x.copy()
        # A close M-H pair overflows the Q16.16 range while oxygen LJ stays finite.
        close[1] = close[0] + np.array([.081,.076,.018], dtype="f")
        plan._schedule.launch(cp.asarray(close))
        self.assertEqual(int(plan._schedule.stages[0].status.get()[0]),8)
        for frame in (close,x):
            force = plan.run(cp.asarray(frame)).get()
            rows = np.arange(2)
            validate(force,reference(m,frame,L,rows),rows)
        self.assertEqual(plan.report["replays"],1)
        close[1] = close[0]
        with self.assertRaises(FloatingPointError):
            plan.run(cp.asarray(close))

    @gpu
    def test_dispatch(self):
        import cupy as cp
        for name in ("TIP3P","TIP4P/Ice"):
            m,x,L = lattice(name,23)
            x=x[:100].astype("f")
            plan=AutoPlan(m,x,L,samples=8,iterations=2)
            self.assertTrue(plan.report["candidates"])
            new=cp.asarray(x+.001)
            rows=np.arange(len(x))
            validate(plan.run(new).get(),reference(m,new.get(),L.astype("f"),rows),rows)
            new[0,1,0]+=.3
            with self.assertRaisesRegex(ValueError,"guard 1"):
                plan.run(new)


if __name__ == "__main__":
    unittest.main()
