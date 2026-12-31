"""Model-aware, guarded short-range water dispatch."""
from statistics import median
import numpy as np
from .half import Schedule, compose
from .plan import _time
from .runtime import reference, validate


def paths(model):
    """Yield (name, passes). Each pass specifies the physical subset and launch."""
    small, large = (96, 512, 256), (160, 768, 512)
    rational = .1 <= model.alpha <= 16 and (model.alpha*model.cutoff)**2 <= 7
    if model.sites == 3:
        for cfg in (small, large):
            for layout in ("queue_split", "combined", "standard"):
                for fn in (("rational", "legacy") if rational else ("legacy",)):
                    yield "fused", [(cfg, dict(part="full", balanced=True,
                        accumulation="compact", shared_layout=layout, ewald=fn))]
        for cfg in (small, large):
            yield "fused_fp32", [(cfg, dict(part="full", fixed=False, balanced=True,
                ewald="rational" if rational else "legacy"))]
        return
    for t in (256, 384, 512):
        yield "fused", [((160, 768, t), dict(part="full"))]
    if model.alpha == 0:
        # Keep a larger tile for dense frames that reject the 128-row grid.
        for cfg, layout in (((128,512,256), "packed"),
                            ((160,768,512), "combined"),
                            ((160,768,512), "queue_split")):
            # Validate the compact LJ tile first. Retain the wider tile for
            # snapshots whose target neighborhoods exceed 320 slots.
            for lj in ((96,320,128), small):
                yield "split_hhm", [
                    (cfg, dict(part="charge", balanced=True,
                        accumulation="hhm", shared_layout=layout)),
                    (lj, dict(part="lj", balanced=True, accumulation="compact"))]
        for t in (256, 384, 512):
            for lj in (small, large):
                yield "split_fp32", [
                    ((160, 768, t), dict(part="charge", fixed=False, balanced=True)),
                    (lj, dict(part="lj", fixed=False, balanced=True))]
            for layout in ("combined", "queue_split"):
                yield "split", [
                    ((160, 768, t), dict(part="charge", balanced=True,
                        accumulation="compact", shared_layout=layout)),
                    (small if t == 256 else large, dict(part="lj", balanced=True,
                        accumulation="compact"))]


class Pipeline:
    def __init__(self, model, x, box, passes, guarded=True):
        import cupy as cp
        self.stages = []
        self.fp32 = False
        limit = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["sharedMemPerBlockOptin"]
        for cfg, opts in passes:
            options = opts if guarded else dict(part=opts["part"])
            fixed = guarded and options.get("fixed", True)
            kwargs = dict(options, guarded=fixed, fixed=fixed)
            if compose(model, box[:3], cfg, **kwargs)[1]+512 > limit:
                raise ValueError("insufficient shared memory")
            self.fp32 |= not fixed
            stage = Schedule(model, x, box[:3], cfg, **kwargs)
            stage.box = cp.asarray(box)
            if self.stages:
                stage.buffer = stage.output = self.output
            else:
                self.output = stage.output
            self.stages.append(stage)

    def launch(self, x):
        for i, stage in enumerate(self.stages):
            stage.build(x)
            stage.compute(clear=i == 0)

    def check(self):
        for stage in self.stages:
            stage.check()


class AutoPlan:
    """Tune once per fixed box and model. run() accepts new GPU coordinates."""
    def __init__(self, model, xyz, box, *, samples=16, iterations=12):
        import cupy as cp
        x = np.ascontiguousarray(xyz, dtype=np.float32)
        L = np.asarray(box, dtype=np.float32)
        if L.shape == (3,):
            L = np.pad(L, (0,3))
        if (L.shape != (6,) or not np.isfinite(L).all() or L[4:].any()
                or min(L[:3]) <= 2*model.cutoff or abs(L[3]) > L[0]/2):
            raise ValueError("expected a diagonal or XY-tilted periodic box")
        if (x.ndim != 3 or x.shape[1:] != (model.sites,3) or not 0 < len(x) <= 2**24
                or not np.isfinite(x).all() or samples < 1 or iterations < 1):
            raise ValueError("invalid water snapshot or tuning options")
        self.device = cp.cuda.Device().id
        if cp.cuda.runtime.getDeviceProperties(self.device)["major"] < 8:
            raise ValueError("requires SM80 or newer")
        self._x = cp.asarray(x)
        self.model, self.box = model, L.copy()
        self._fallback = None
        rows = np.random.default_rng(2026).choice(len(x), min(samples,len(x)), replace=False)
        expected = reference(model, x, L[:3], rows, float(L[3]))
        self.report = dict(model=model.name, candidates=[], rejected=[], replays=0)
        best = float("inf")
        for name, passes in paths(model):
            record = dict(path=name, passes=passes)
            try:
                p = Pipeline(model, self._x, L, passes)
                p.launch(self._x)
                p.check()
                error = validate(p.output.get(), expected, rows)
                times = [_time(lambda: p.launch(self._x), iterations) for _ in range(3)]
                p.check()
            except ValueError as exc:
                self.report["rejected"].append(dict(record, reason=str(exc)))
                continue
            score = median(times)
            record.update(pipeline_us=score, relative_l2=error)
            self.report["candidates"].append(record)
            if score < best:
                best = score
                self._schedule = p
                self.report["selected"] = record
        if not self.report["candidates"]:
            raise ValueError(f"No verified schedule: {self.report['rejected']}")

    def run(self, xyz=None):
        import cupy as cp
        x = self._x if xyz is None else xyz
        p = self._schedule
        if (cp.cuda.Device().id != self.device or not isinstance(x, cp.ndarray)
                or x.device.id != self.device or x.dtype != cp.float32
                or x.shape != self._x.shape or not x.flags.c_contiguous
                or cp.may_share_memory(x,p.output)):
            raise ValueError("expected distinct contiguous FP32 input on the plan device")
        p.launch(x)
        codes = [int(s.status.get()[0]) for s in p.stages]
        if any(code & ~8 for code in codes):
            p.check()
        if p.fp32 and not bool(cp.isfinite(p.output).all()):
            raise FloatingPointError("nonfinite FP32 forces")
        if any(codes):
            if self._fallback is None:
                self._fallback = Pipeline(self.model, self._x, self.box,
                    self.report["selected"]["passes"], guarded=False)
            fp = self._fallback
            fp.launch(x)
            fp.check()
            if not bool(cp.isfinite(fp.output).all()):
                raise FloatingPointError("nonfinite FP32 replay")
            cp.copyto(p.output, fp.output)
            self.report["replays"] += 1
        return p.output
