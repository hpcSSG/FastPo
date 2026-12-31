import os
import unittest
import tempfile
import numpy as np
from bench import lattice
from jit import HalfPlan
from jit.half import compose,CONFIGS,geometry
from jit.runtime import reference,validate

gpu = unittest.skipUnless(os.environ.get('FASTPO_TEST_GPU')=='1','requires Ampere or later')


class TestHalf(unittest.TestCase):
    def test_composition(self):
        for name in ['TIP3P','SPC/E','TIP4P/Ice']:
            model,x,L=lattice(name,23)
            src,size,stride,dims=compose(model,L,CONFIGS[0])
            for op in ['mma.sync.aligned','binRow(','publish(','consume(','contacts<false>']:
                self.assertIn(op,src)
            self.assertEqual(src.count('Vector v=increment'),10 if model.sites==4 else 9)
            self.assertEqual(stride,64 if model.sites==4 else 48)
            self.assertLess(size,100000)
            self.assertEqual(dims,geometry(model,L)[2])
            with self.assertRaises(ValueError):
                geometry(model,[3.,3.,3.])

    @gpu
    def test_rigid_and_moving(self):
        import cupy as cp
        for name in ['TIP3P','SPC/E','TIP4P/Ice']:
            m,xyz,L=lattice(name,23)
            # Include a partial warp, wrapped hydrogens and all three seams.
            idx=np.r_[0:60,23*22:23*22+35,len(xyz)-36:len(xyz)]
            x=np.ascontiguousarray(xyz[idx],dtype='f')
            L=L.astype('f')
            with tempfile.TemporaryDirectory() as directory:
                plan=HalfPlan(m,x,L,cache=directory)
                self.assertEqual(len(plan.report['candidates']),len(CONFIGS))
                self.assertEqual(plan.report['checked'],len(x))
                self.assertTrue(HalfPlan(m,x,L,cache=directory).report['cache_hit'])
                with self.assertRaises(ValueError):
                    plan.run(cp.asarray(x))
                moving=HalfPlan(m,x,L,cache=directory,moving=True)
                for step in range(2):
                    x[:,0:]+=np.random.default_rng(step).uniform(-.008,.008,(len(x),1,3))
                    x%=L
                    force=moving.run(cp.asarray(x)).get()
                    rows=np.arange(len(x))
                    validate(force,reference(m,x,L,rows),rows)
                x[0,1,0]+=.5
                with self.assertRaisesRegex(ValueError,'guard 1'):
                    moving.run(cp.asarray(x))

    @gpu
    def test_overflow_replay_and_recovery(self):
        import cupy as cp
        model,x,box=lattice("TIP3P",23)
        box=box.astype('f')
        x=x[:2].astype('f')
        with tempfile.TemporaryDirectory() as cache:
            plan=HalfPlan(model,x,box,moving=True,cache=cache)
            self.assertTrue(plan.guarded)
            close=x.copy()
            close[1]=(close[0]+[.16,0,0])%box
            for frame in (x,close,x):
                got=plan.run(cp.asarray(frame)).get()
                validate(got,reference(model,frame,box,[0,1]),[0,1])
            self.assertEqual(plan.report["replays"],1)
            fp=HalfPlan(model,close,box,moving=True,cache=cache)
            self.assertFalse(fp.guarded)
            validate(fp.run().get(),reference(model,close,box,[0,1]),[0,1])
            bad=cp.asarray(np.repeat(x[:1],2,axis=0))
            with self.assertRaises(FloatingPointError):
                plan.run(bad)

    @gpu
    def test_balanced(self):
        import cupy as cp
        from jit.half import Schedule
        m,x,L=lattice("TIP3P",23)
        L=L.astype("f")
        # Include the empty queue, partial warps, dense groups and seams.
        for n in (1,33,517):
            frame=np.ascontiguousarray(x[:n],dtype="f")
            rows=np.arange(n)
            expected=reference(m,frame,L,rows)
            d=cp.asarray(frame)
            for cfg in CONFIGS:
                s=Schedule(m,d,L,cfg,guarded=True,balanced=True)
                s.launch(d)
                s.check()
                validate(s.output.get(),expected,rows)
        with tempfile.TemporaryDirectory() as cache:
            plan=HalfPlan(m,frame,L,moving=True,cache=cache,balanced=True)
            close=frame.copy()
            close[1]=(close[0]+[.16,0,0])%L
            for f in (close,frame):
                validate(plan.run(cp.asarray(f)).get(),reference(m,f,L,rows),rows)
            self.assertEqual(plan.report['replays'],1)
            with self.assertRaises(FloatingPointError):
                plan.run(cp.asarray(np.concatenate([frame[:1],frame[:1],frame[2:]])))

    def test_ewald_domain(self):
        from dataclasses import replace
        m,_,L=lattice("TIP3P",23)
        src=compose(m,L,CONFIGS[0],ewald="rational")[0]
        self.assertIn("rcp.approx.ftz.f32",src)
        self.assertNotIn("ewald_screen(",src)
        for other in (replace(m,alpha=3.),lattice("TIP4P/Ice",23)[0]):
            with self.assertRaisesRegex(ValueError,"rational Ewald"):
                compose(other,L,CONFIGS[0],ewald="rational")

    @gpu
    def test_ewald_accuracy(self):
        import cupy as cp
        from scipy.special import erfc
        m,x,L=lattice("TIP3P",23)
        src=compose(m,L,CONFIGS[0],ewald="rational")[0]
        src+="""
extern "C" __global__ void probe(const float* u,float* out,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n)out[i]=screened(u[i],rsqrtf(u[i]));
}
"""
        kernel=cp.RawKernel(src,"probe",options=("--std=c++17",))
        u=np.linspace(1e-6,7/m.alpha**2,1000000,dtype="f")
        dst=cp.empty_like(cp.asarray(u))
        kernel(((len(u)+255)//256,),(256,),(cp.asarray(u),dst,np.int32(len(u))))
        r=np.sqrt(u.astype(float))
        t=m.alpha*r
        expected=erfc(t)+2*t/np.sqrt(np.pi)*np.exp(-t*t)
        got=dst.get()*r**3
        self.assertLess(np.max(abs(got-expected)),1e-6)
        self.assertLess(np.max(abs(got/expected-1)),2.5e-4)
        with tempfile.TemporaryDirectory() as cache:
            frame=x[:193].astype("f")
            plan=HalfPlan(m,frame,L,moving=True,ewald="rational",cache=cache)
            rows=np.arange(len(frame))
            validate(plan.run().get(),reference(m,frame,L,rows),rows)
            close=frame.copy()
            close[1]=(close[0]+[.16,0,0])%L
            validate(plan.run(cp.asarray(close)).get(),reference(m,close,L,rows),rows)
            self.assertEqual(plan.report["replays"],1)
            self.assertFalse(HalfPlan(m,frame,L,moving=True,cache=cache).report["cache_hit"])

    def test_shared_lengths(self):
        m,x,L=lattice("TIP3P",23)
        for layout,size in dict(standard=60176,packed=51976,striped=64208,
                                queue_split=60112,combined=56008).items():
            _,shared,stride,_=compose(m,L,CONFIGS[0],guarded=True,balanced=True,
                                      shared_layout=layout)
            self.assertEqual(shared,size)
            self.assertEqual(stride,40 if layout in ("packed","combined") else 48)
        with self.assertRaises(ValueError):
            compose(m,L,CONFIGS[0],shared_layout="combined")

    @gpu
    def test_shared_layouts(self):
        import cupy as cp
        from jit.half import Schedule
        m,x,L=lattice("TIP3P",23)
        L=L.astype("f")
        idx=np.indices((23,)*3).reshape(3,-1).T
        frame=x[np.all((idx<5)|(idx>=21),axis=1)].astype("f")[:-2]
        rows=np.arange(len(frame))
        expected=reference(m,frame,L,rows)
        d=cp.asarray(frame)
        for layout in ("packed","striped","queue_split","combined"):
            for cfg in (CONFIGS[0],CONFIGS[-1]):
                s=Schedule(m,d,L,cfg,guarded=True,balanced=True,
                           accumulation="compact",shared_layout=layout)
                s.launch(d)
                s.check()
                validate(s.output.get(),expected,rows)
        with tempfile.TemporaryDirectory() as cache:
            plan=HalfPlan(m,frame,L,moving=True,shared_layout="combined",cache=cache)
            close=frame.copy()
            close[1]=(close[0]+[.16,0,0])%L
            for f in (close,frame):
                validate(plan.run(cp.asarray(f)).get(),reference(m,f,L,rows),rows)
            self.assertEqual(plan.report["replays"],1)

    @gpu
    def test_layout_search_cache(self):
        m,x,L=lattice("TIP3P",23)
        with tempfile.TemporaryDirectory() as cache:
            args=dict(cache=cache,moving=True,shared_layout="auto")
            first=HalfPlan(m,x[:191],L,**args)
            second=HalfPlan(m,x[:191],L,**args)
            self.assertTrue(second.report["cache_hit"])
            self.assertEqual(first.report["shared_layout"],second.report["shared_layout"])
            self.assertIn("combined",{d["layout"] for d in first.report["candidates"]})
            np.testing.assert_allclose(first.run().get(),second.run().get(),rtol=5e-4,atol=.02)

    @gpu
    def test_compact_accumulation(self):
        import cupy as cp
        model,x,box=lattice("TIP3P",23)
        box=box.astype("f")
        x=x[:193].astype("f")
        rows=np.arange(len(x))
        with tempfile.TemporaryDirectory() as cache:
            for policy in ("legacy","compact","skip_zero"):
                plan=HalfPlan(model,x,box,moving=True,accumulation=policy,cache=cache)
                self.assertFalse(plan.report["cache_hit"])
                self.assertEqual(plan.report["accumulation"],policy)
                close=x.copy()
                close[1]=(close[0]+[.16,0,0])%box
                for frame in (x,close,x):
                    got=plan.run(cp.asarray(frame)).get()
                    validate(got,reference(model,frame,box,rows),rows)
                self.assertEqual(plan.report["replays"],1)
                close[1]=close[0]
                with self.assertRaises(FloatingPointError):
                    plan.run(cp.asarray(close))
            auto=HalfPlan(model,x,box,moving=True,cache=cache)
            self.assertTrue(auto.report["cache_hit"])
            self.assertEqual(auto.report["accumulation"],"compact")

    @gpu
    def test_global64(self):
        import cupy as cp
        model,x,L=lattice("TIP3P",23)
        x=x[:2].astype('f')
        L=L.astype('f')
        with tempfile.TemporaryDirectory() as cache:
            plan=HalfPlan(model,x,L,moving=True,global64=True,cache=cache)
            self.assertTrue(plan.report['global64'])
            self.assertEqual(plan._schedule.buffer.dtype,cp.int64)
            for distance,replays in [(.16,0),(.06,1),(.30,1)]:
                frame=x.copy()
                frame[1]=(frame[0]+[distance,0,0])%L
                got=plan.run(cp.asarray(frame)).get()
                validate(got,reference(model,frame,L,[0,1]),[0,1])
                self.assertEqual(plan.report['replays'],replays)
                if distance!=.06:
                    np.testing.assert_array_equal(got,plan._schedule.buffer.get().astype('f')*2.**-32)
            with self.assertRaises(FloatingPointError):
                plan.run(cp.asarray(np.repeat(x[:1],2,axis=0)))

    @gpu
    def test_ring(self):
        import cupy as cp
        from jit.half import Schedule
        for name in ('TIP3P','SPC/E','TIP4P/Ice'):
            m,xyz,L=lattice(name,23)
            L=L.astype('f')
            # Dense center and three periodic seams, including partial tiles.
            centers=np.indices((23,)*3).reshape(3,-1).T
            x=xyz[np.all((centers<5)|(centers>=21),axis=1)].astype('f')[:-2]
            rows=np.arange(len(x))
            ref=reference(m,x,L,rows)
            device=cp.asarray(x)
            for config in [CONFIGS[0],CONFIGS[-1]]:
                s=Schedule(m,device,L,config,fixed=False,global64=True,warp_ring=True)
                s.launch(device)
                s.check()
                validate(s.output.get(),ref,rows)

    @gpu
    def test_cell_overflow(self):
        import cupy as cp
        from jit.half import Schedule
        m,x,L=lattice('TIP3P',23)
        a=cp.asarray(np.repeat(x[:1],161,axis=0),dtype='f')
        for config in [CONFIGS[0],CONFIGS[-1]]:
            s=Schedule(m,a,L.astype('f'),config)
            s.build(a)
            with self.assertRaisesRegex(ValueError,'guard 2'):
                s.check()
            cells=s.cells.get()
            self.assertTrue(np.all(cells[:,1]-cells[:,0]<=config[0]))


if __name__=='__main__':
    unittest.main()
