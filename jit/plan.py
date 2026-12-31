"""v0.2 GPU neighbor construction, native half-shell kernels and schedule search."""
import hashlib
from itertools import product
import json
import os
from pathlib import Path
from statistics import median
import tempfile
import numpy as np

from .half import CONFIGS, Schedule, compose, geometry
from .runtime import reference, validate


def _time(action, repetitions=30):
    import cupy as cp
    start,end = cp.cuda.Event(),cp.cuda.Event()
    action()
    start.record()
    for _ in range(repetitions):
        action()
    end.record()
    end.synchronize()
    return cp.cuda.get_elapsed_time(start,end)*1000/repetitions


class HalfPlan:
    """Use a frozen validated snapshot, or set moving=True for new GPU frames.

    run() returns a reused CuPy array and checks device status. Time the device
    pipeline separately with measure(). A change in box lengths needs a new plan.
    """
    def __init__(self, model, xyz, box, *, moving=False, guarded=True, retune=False, cache=None, samples=64, global64=False, warp_ring=False, balanced=None, accumulation=None, shared_layout="standard", ewald="legacy"):
        import cupy as cp
        if samples<1:
            raise ValueError("samples must be positive")
        x=np.array(xyz,dtype=np.float32,order='C',copy=True)
        L=np.array(box,dtype=np.float32,copy=True)
        if L.shape!=(3,) or not np.isfinite(L).all() or min(L)<=2*model.cutoff:
            raise ValueError("expected orthorhombic box lengths")
        if x.ndim!=3 or x.shape[1:]!=(model.sites,3) or not 0<len(x)<=2**24 or not np.isfinite(x).all():
            raise ValueError("expected finite water coordinates in O,H,H[,M] order")
        dims=geometry(model,L)[2]
        x%=L
        self.device=cp.cuda.Device().id
        props=cp.cuda.runtime.getDeviceProperties(self.device)
        if props['major']<8:
            raise ValueError("requires SM80 or newer")
        self._x=cp.asarray(x)
        self.moving=moving
        if warp_ring and not global64:
            raise ValueError("warp_ring requires global64=True")
        self.guarded=bool(global64 or (moving and guarded))
        if balanced is None:
            balanced=bool(moving and self.guarded and not global64 and model.sites==3 and model.alpha)
        if accumulation is None:
            accumulation="compact" if balanced and model.sites==3 and model.alpha else "legacy"
        layouts=(("standard","packed","queue_split","combined") if shared_layout=="auto"
                 else (shared_layout,))
        options=dict(fixed=not global64 and (not moving or self.guarded),
                     guarded=self.guarded and not global64,global64=global64,warp_ring=warp_ring,balanced=balanced,ewald=ewald,accumulation=accumulation)
        n=len(x)
        rows=np.arange(n) if n<=max(512,samples) else np.sort(
            np.random.default_rng(2026).choice(n,samples,replace=False))
        expected=reference(model,x,L,rows)
        # A changed model, header, device, box or search space invalidates tuning.
        gpu=props['name'].decode()
        fingerprint=[gpu,props['major'],props['minor'],cp.__version__,
                     cp.cuda.runtime.driverGetVersion(),cp.cuda.nvrtc.getVersion(),
                     n,L.tolist(),CONFIGS,moving,self.guarded,layouts,
                     [compose(model,L,CONFIGS[0],shared_layout=layout,**options)[0]
                      for layout in layouts]]
        digest=hashlib.sha256(json.dumps(fingerprint).encode()).hexdigest()
        directory=Path(cache or Path.home()/'.cache'/'fastpo-jit')
        path=directory/('half-'+digest+'.json')
        self.report=dict(model=model.name,gpu=gpu,waters=n,dims=dims,checked=len(rows),
                         moving=moving,guarded=self.guarded,global64=global64,warp_ring=warp_ring,balanced=balanced,ewald=ewald,accumulation=accumulation,shared_layout=shared_layout,replays=0,cache_hit=False,candidates=[],rejected=[])
        cached=None
        if not retune and path.is_file():
            try:
                value=json.loads(path.read_text())
                cached=next(((c,l) for c,l in product(CONFIGS,layouts)
                             if [list(c),l]==value),None)
            except (OSError,ValueError):
                pass
        # The native fast fixed-point accumulation has finite dynamic range.
        # Check every site against FP32 before allowing reuse on frozen coordinates.
        # Moving plans check each evaluation and can replay it in FP32.
        fp_reference=None
        def verify(config,layout):
            nonlocal fp_reference
            if not moving and fp_reference is None:
                guard=Schedule(model,self._x,L,(160,768,256),fixed=False)
                guard.launch(self._x)
                guard.check()
                fp_reference=guard.output.get()
                validate(fp_reference,expected,rows)
            schedule=Schedule(model,self._x,L,config,shared_layout=layout,**options)
            schedule.launch(self._x)
            schedule.check()
            result=schedule.output.get()
            error=validate(result,expected,rows)
            if not moving and not np.allclose(result,fp_reference,rtol=5e-4,atol=.02):
                raise ValueError("fixed-point verification failed")
            return schedule,error

        def choose(config, layout, schedule, error):
            self._schedule=schedule
            self._fallback=Schedule(model,self._x,L,config,fixed=False,ewald=ewald) if self.guarded else None
            self.report.update(selected=list(config),relative_l2=error,
                               shared_bytes=schedule.shared,shared_layout=layout)

        if cached:
            try:
                choose(*cached,*verify(*cached))
            except ValueError:
                pass
            else:
                self.report['cache_hit']=True
                return
        valid=[]
        for config,layout in product(CONFIGS,layouts):
            if compose(model,L,config,shared_layout=layout,**options)[1]+512>props['sharedMemPerBlockOptin']:
                self.report['rejected'].append([(config,layout),'insufficient shared memory'])
                continue
            try:
                schedule,error=verify(config,layout)
            except ValueError as exc:
                self.report['rejected'].append([(config,layout),str(exc)])
                continue
            times=[_time(lambda:schedule.launch(self._x)) for _ in range(5)]
            schedule.check()
            valid.append(dict(config=list(config),layout=layout,pipeline_us=median(times),relative_l2=error))
        if moving and self.guarded and not valid and any('guard 8:' in reason for _,reason in self.report['rejected']):
            # The initial coordinates themselves require replay. Tune a
            # floating-point plan, never benchmark an invalid integer pass.
            rejected=self.report['rejected']
            self.__init__(model,xyz,box,moving=True,guarded=False,ewald=ewald,
                          retune=retune,cache=cache,samples=samples)
            self.report['initial_fixed_rejections']=rejected
            return
        if not valid:
            raise ValueError(f"no safe half-shell schedule: {self.report['rejected']}")
        valid.sort(key=lambda c:c['pipeline_us'])
        self.report['candidates']=valid
        config=tuple(valid[0]['config'])
        layout=valid[0]['layout']
        choose(config,layout,*verify(config,layout))
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',dir=directory,delete=False) as f:
            json.dump([config,layout],f)
        os.replace(f.name,path)

    def _device(self):
        import cupy as cp
        if cp.cuda.Device().id!=self.device:
            raise RuntimeError("plan belongs to another GPU")

    def run(self, xyz=None):
        import cupy as cp
        self._device()
        if xyz is not None:
            if not self.moving:
                raise ValueError("new coordinates require moving=True")
            if not (isinstance(xyz,cp.ndarray) and xyz.device.id==self.device and
                    xyz.shape==self._x.shape and xyz.dtype==cp.float32 and xyz.flags.c_contiguous):
                raise ValueError("expected contiguous FP32 coordinates on this GPU")
        x=self._x if xyz is None else xyz
        s=self._schedule
        if cp.may_share_memory(x,s.output):
            raise ValueError("input must not alias the force output")
        s.launch(x)
        code=int(s.status.get()[0])
        if code & 7:
            s.check()
        if self.guarded and code==8:
            self.report['replays']+=1
            # The fixed pass may have partially written the output. Never
            # scatter it. Reuse the same bins in a clean FP32 pass instead.
            other=self._fallback
            other.launch(x)
            other.check()
            if not bool(cp.isfinite(other.output).all()):
                raise FloatingPointError("nonfinite FP32 replay")
            cp.copyto(s.output,other.output)
        elif code:
            s.check()
        return s.output

    def measure(self, iterations=100):
        """Median CUDA-event microseconds. Force includes clearing the output."""
        self._device()
        if iterations<1:
            raise ValueError("iterations must be positive")
        s=self._schedule
        actions=dict(build_us=lambda:s.build(self._x),force_us=s.compute,
                     pipeline_us=lambda:s.launch(self._x))
        self.run()
        timings={k:median(_time(action,iterations) for _ in range(5))
                 for k,action in actions.items()}
        s.check()
        return timings
