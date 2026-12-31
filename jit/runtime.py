"""Single-snapshot CUDA plans. All positions and box lengths are in nm."""
import hashlib
import json
import os
from pathlib import Path
import statistics
import tempfile
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import erfc
from .codegen import generate
from .model import K

WIDTHS = (4, 8, 16, 32)
BLOCKS = (128, 256)


def prepare(model, xyz, box):
    x = np.array(xyz, dtype=np.float32, order='C', copy=True)
    L = np.array(box, dtype=np.float32, copy=True)
    if L.shape != (3,) or not np.isfinite(L).all() or min(L) <= 2*model.cutoff:
        raise ValueError("expected three orthorhombic lengths > twice cutoff")
    if x.ndim != 3 or not len(x) or x.shape[1:] != (model.sites,3) or not np.isfinite(x).all():
        raise ValueError("expected finite array [water, site, xyz]")
    x %= L
    # Compute radius on this snapshot, including virtual sites, with periodic wrapping.
    centers = x[:,0].astype(float)
    d = x.astype(float)-centers[:,None]
    d -= L*np.rint(d/L)
    radius = np.linalg.norm(d,axis=-1).max()
    if radius > .13:
        raise ValueError("unexpected water geometry or site order")
    tree = cKDTree(centers % L, boxsize=L)
    screen = model.cutoff+2*radius+8*np.finfo('f').eps*max(L)
    pairs = tree.query_pairs(screen, output_type='ndarray')
    if 2*len(pairs)+32 >= 2**31 or len(x)*32 >= 2**31:
        raise OverflowError("32-bit CSR limit")
    row, col = np.concatenate((pairs, pairs[:,::-1])).T
    offsets = np.zeros(len(x)+1,np.int32)
    offsets[1:] = np.bincount(row,minlength=len(x)).cumsum()
    neighbors = col[np.argsort(row,kind='stable')].astype(np.int32)
    # A contacting site pair has its oxygen separation <= screen. If that
    # ball is inside the half box, all contacts use the same periodic image.
    return x, offsets, neighbors, L, d.astype('f'), bool(2*screen < min(L))


def reference(model, xyz, box, rows, xy=0.):
    """Independent FP64 all-pairs calculation. No CSR or center screening."""
    x, L = xyz.astype(float), box.astype(float)
    q = np.array(model.charges)
    result = np.zeros((len(rows),model.sites,3))
    for k, i in enumerate(rows):
        delta = x[i,:,None,None,:]-x[None,:,:,:]
        if xy:
            delta[...,0] -= xy*np.rint(delta[...,1]/L[1])
        delta -= L*np.rint(delta/L)
        r2 = np.einsum('...i,...i->...',delta,delta)
        r2[:,i,:] = np.inf
        a, b, c = np.where(r2 < model.cutoff**2)
        u = r2[a,b,c]
        if np.any(u == 0):
            raise ValueError("coincident intermolecular sites")
        r = np.sqrt(u)
        if model.alpha:
            t = model.alpha*r
            coul = (erfc(t)+2*t/np.sqrt(np.pi)*np.exp(-t*t))/r**3
        else:
            coeff = [.000243450981,.00462990972,-.0278806514,.114936811,-.375424586,
                     .936807172,-1.74846659,2.39546231,-2.33735950,1.47972958]
            coul = r**-3-np.polyval(coeff,u-.72)
        scale = K*q[a]*q[c]*coul
        oo = (a==0)&(c==0)
        v = (model.sigma/r[oo])**6
        scale[oo] += 24*model.epsilon*v*(2*v-1)/u[oo]
        if not model.alpha:
            z = np.maximum(0,r[oo]-1)
            scale[oo] += z*z/r[oo]*(3*.20675558521772397-4*.58922322243492764*z)
        np.add.at(result[k],a,delta[a,b,c]*scale[:,None])
    return result


def validate(actual, expected, rows):
    if not np.isfinite(actual).all():
        raise ValueError("nonfinite forces")
    diff = actual[rows].astype(float)-expected
    error = np.linalg.norm(diff)/max(1.,np.linalg.norm(expected))
    if not np.isfinite(error) or error > 1e-4 or not np.allclose(
            actual[rows], expected, rtol=5e-4, atol=.02):
        raise ValueError(f"FP64 reference mismatch: relative L2={error:.3g}")
    return float(error)


class Plan:
    """Owns a fixed snapshot and reusable output. Create a new plan for new coordinates."""
    def __init__(self, model, xyz, box, *, cache=None, retune=False, samples=64):
        import cupy as cp
        if samples < 1:
            raise ValueError("samples must be positive")
        self.device = cp.cuda.Device().id
        x, offsets, neighbors, lengths, relative, can_share = prepare(model,xyz,box)
        n = len(x)
        rows = np.arange(n) if n<=max(512,samples) else np.sort(
            np.random.default_rng(2026).choice(n,samples,replace=False))
        expected = reference(model,x,lengths,rows)
        self.output = cp.empty(x.shape,dtype=cp.float32)
        self.args = (np.int32(n),cp.asarray(x),cp.asarray(offsets),cp.asarray(neighbors),
                     cp.asarray(lengths),cp.asarray(relative),self.output)
        props = cp.cuda.runtime.getDeviceProperties(self.device)
        sources = {(w,reuse):generate(model,w,reuse) for w in WIDTHS
                   for reuse in ([False,True] if can_share else [False])}
        key = [list(sources.values()), BLOCKS, props['name'].decode(), props['major'],props['minor'],
               cp.__version__,cp.cuda.runtime.driverGetVersion(),cp.cuda.nvrtc.getVersion(),
               n,len(neighbors)//max(1,n)]
        digest = hashlib.sha256(json.dumps(key).encode()).hexdigest()
        directory = Path(cache or Path.home()/'.cache'/'fastpo-jit')
        path = directory/(digest+'.json')
        self.report = dict(model=model.name,waters=n,checked=len(rows),pairs=len(neighbors)//2,
                           gpu=key[2],cache_hit=False,candidates=[],rejected=[])
        cached = None
        if not retune and path.exists():
            try:
                choice = json.loads(path.read_text())
                if choice in [[w,b,reuse] for w,reuse in sources for b in BLOCKS]:
                    cached = tuple(choice)
            except (OSError, ValueError):
                pass
        kernels = {}
        def select(w,b,reuse):
            if (w,reuse) not in kernels:
                kernels[w,reuse] = cp.RawKernel(sources[w,reuse], 'piece_force', backend='nvrtc',
                                          options=('--std=c++17',))
            self.kernel = kernels[w,reuse]
            self.grid = ((n*w+b-1)//b,)
            self.block = (b,)
        if cached:
            select(*cached)
            try:
                err = validate(self.run().get(),expected,rows)
            except ValueError:
                pass
            else:
                self.report.update(cache_hit=True,selected=list(cached),relative_l2=err)
                return
        valid = []
        for w,reuse in sources:
            for b in BLOCKS:
                select(w,b,reuse)
                try:
                    err = validate(self.run().get(),expected,rows)
                except ValueError as exc:
                    self.report['rejected'].append([w,b,reuse,str(exc)])
                    continue
                valid.append(dict(lanes=w,threads=b,shared_image=reuse,relative_l2=err,times=[]))
        if not valid:
            raise RuntimeError(f"No valid configuration: {self.report['rejected']}")
        rng = np.random.default_rng(42)
        for _ in range(5):
            rng.shuffle(valid)
            for v in valid:
                select(v['lanes'],v['threads'],v['shared_image'])
                v['times'].append(self.measure(20))
        for v in valid:
            v['median_us'] = statistics.median(v.pop('times'))
        valid.sort(key=lambda v:v['median_us'])
        best = valid[0]
        choice = [best['lanes'],best['threads'],best['shared_image']]
        select(*choice)
        self.report.update(candidates=valid,selected=choice,relative_l2=best['relative_l2'])
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',dir=directory,delete=False) as f:
            json.dump(choice,f)
        os.replace(f.name,path)

    def run(self):
        import cupy as cp
        if cp.cuda.Device().id != self.device:
            raise RuntimeError("plan belongs to another CUDA device")
        self.kernel(self.grid,self.block,self.args)
        return self.output

    def measure(self, iterations=100):
        """Mean GPU microseconds per launch, excluding preparation and compilation."""
        import cupy as cp
        if iterations < 1:
            raise ValueError("iterations must be positive")
        start,end = cp.cuda.Event(),cp.cuda.Event()
        self.run()
        start.record()
        for _ in range(iterations):
            self.run()
        end.record()
        end.synchronize()
        return cp.cuda.get_elapsed_time(start,end)*1000/iterations
