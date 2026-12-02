"""Original ctypes client for installed cuPotential's built-in Ewald direct stage.

No vendor implementation is embedded. CUDA-visible device selection belongs to
the caller. Coordinates/parameters remain resident; force() refreshes the cell
list by default and returns a new original-order float64 (N, 3) host array.
"""
import ctypes as C
import glob
import hashlib
import math
import os
import sys
from pathlib import Path

import numpy as np

P = C.c_void_p
I = C.c_int
U = C.c_uint32
Q = C.c_uint64
F = C.c_float
D = C.c_double
K = 138.93545764438198


class Standard(C.Structure):
    _fields_ = [('plan', P), ('combining', I), ('switching', I),
                ('switch_distance', D), ('dispersion', P)]


class Custom(C.Structure):
    _fields_ = [('modules', P), ('count', U), ('particle_bytes', U),
                ('alignment', U), ('globals', P), ('globals_bytes', Q)]


class Model(C.Union):
    _fields_ = [('standard', Standard), ('custom', Custom)]


class Pair(C.Structure):
    _fields_ = [('size', U), ('version', U), ('kind', I), ('model', Model)]


class Weights(C.Structure):
    _fields_ = [('plan', P), ('weights', P), ('stride', Q), ('count', Q)]


class Direct(C.Structure):
    _fields_ = [('size', U), ('version', U), ('pair', Pair), ('cell', P),
                ('nex', I), ('indices', P), ('reciprocal', I),
                ('coulomb', Weights), ('dispersion', Weights)]


class PhysicalPair(C.Structure):
    _fields_ = [('atoms', I*2), ('coulomb', D), ('sigma', D), ('epsilon', D),
                ('pbc', I), ('group', I)]


class Batch(C.Structure):
    _fields_ = [('kind', I), ('count', I), ('terms', P)]


class CupoDirect:
    def __init__(self, particles, exceptions, constants):
        self.allocations = []
        self.plan, self.cell, self.direct, self.tuples = P(), P(), P(), P()
        self.n = len(particles)
        if np.asarray(particles).shape != (self.n, 6):
            raise ValueError('Expected N by 6 particles')
        cutoff, alpha, lx, ly, lz = map(float, constants)
        policy_alpha = math.sqrt(-math.log(2*5e-4))/cutoff
        if not np.isclose(alpha, policy_alpha, rtol=1e-7, atol=0):
            raise ValueError('Installed Ewald factory fixes alpha to the 5e-4 policy')
        prefix = Path(sys.prefix)
        candidates = glob.glob(str(prefix/'lib/python*/site-packages/nv_openmm_plugin/lib/libcupo.so*'))
        libpath = os.environ.get('CUPO_LIBRARY', candidates[0] if candidates else '')
        if not libpath:
            raise RuntimeError('cuPotential library not found; set CUPO_LIBRARY')
        self.library_path = libpath
        self.lib = C.CDLL(libpath)
        self.rt = C.CDLL(os.environ.get('CUDART_LIBRARY', str(prefix/'lib/libcudart.so.13')))
        self.lib.cupo_last_error.restype = C.c_char_p
        self.rt.cudaGetErrorString.argtypes = [I]
        self.rt.cudaGetErrorString.restype = C.c_char_p
        for name, args in {
            'cudaMalloc': [C.POINTER(P), C.c_size_t], 'cudaFree': [P],
            'cudaMemcpy': [P, P, C.c_size_t, I],
            'cudaMemsetAsync': [P, I, C.c_size_t, P],
            'cudaDeviceSynchronize': [], 'cudaProfilerStart': [], 'cudaProfilerStop': [],
        }.items():
            fn = getattr(self.rt, name); fn.argtypes = args; fn.restype = I
        signatures = {
            'cupo_splitting_plan_create_ewald': [D,D,C.POINTER(P)],
            'cupo_splitting_plan_destroy': [P],
            'cupo_cell_list_create': [F,F,I,P,C.POINTER(Pair),P,Q,C.POINTER(P)],
            'cupo_cell_list_execute': [P,P,P,I,P,Q,P],
            'cupo_cell_list_destroy': [P],
            'cupo_dspace_workspace_size': [C.POINTER(Direct),C.POINTER(Q)],
            'cupo_dspace_create': [C.POINTER(Direct),P,Q,C.POINTER(P)],
            'cupo_dspace_destroy': [P],
            'cupo_dspace_prepare': [P,I,I,P],
            'cupo_dspace_execute': [P,P,I,I,P],
            'cupo_dspace_finish': [P,P,P,I,F,P],
            'cupo_tuples_create': [I,I,C.POINTER(Batch),I,C.POINTER(P)],
            'cupo_tuples_execute': [P,P,P,P,I,P,U,P],
            'cupo_tuples_destroy': [P],
        }
        for name, args in signatures.items():
            fn = getattr(self.lib, name); fn.argtypes = args; fn.restype = I
        try:
            self._call('cupo_splitting_plan_create_ewald', cutoff, K, C.byref(self.plan))
            pair = Pair(); pair.size = C.sizeof(Pair); pair.version = 6
            pair.model.standard.plan = self.plan
            self.host_box = np.array([lx,ly,lz,0,0,0], dtype=np.float32)
            self.box = self._upload(self.host_box)
            self.xyz = self._upload(np.ascontiguousarray(particles[:,:3], dtype=np.float32))
            self.params = self._upload(np.ascontiguousarray(particles[:,3:6], dtype=np.float32))
            xyz4 = np.zeros((self.n,4), dtype=np.float32)
            xyz4[:,:3] = particles[:,:3]
            self.xyz4 = self._upload(xyz4)
            indices = np.column_stack((exceptions['i'], exceptions['j'])).astype(np.int32)
            self.indices = self._upload(indices)
            self._call('cupo_cell_list_create', cutoff, 1., self.n,
                       P(self.host_box.ctypes.data), C.byref(pair), None, 0, C.byref(self.cell))
            desc = Direct(); desc.size = C.sizeof(Direct); desc.version = 9
            desc.pair = pair; desc.cell = self.cell; desc.nex = len(exceptions)
            desc.indices = self.indices; desc.reciprocal = 1
            needed = Q()
            self._call('cupo_dspace_workspace_size', C.byref(desc), C.byref(needed))
            arena = self._alloc(needed.value)
            self._call('cupo_dspace_create', C.byref(desc), arena, needed.value, C.byref(self.direct))
            active = [e for e in exceptions if e['q'] != 0 or (e['s'] != 0 and e['e'] != 0)]
            terms = (PhysicalPair*len(active))()
            for term,e in zip(terms,active):
                term.atoms[:] = (int(e['i']),int(e['j']))
                term.coulomb = K*float(e['q']); term.sigma = float(e['s']); term.epsilon = float(e['e'])
            batch = Batch(3, len(active), C.cast(terms,P))
            self._call('cupo_tuples_create', self.n, 1, C.byref(batch), 0, C.byref(self.tuples))
            self.output = self._alloc(self.n*3*8)
            self.host_fixed = np.empty((3,self.n), dtype=np.int64)
            self.physical_exception_count = len(active)
            self.metadata = {
                'backend':'cuPotential standalone standard Ewald direct C API, independent direct-only tuning',
                'library_path':self.library_path,
                'library_sha256':hashlib.sha256(Path(self.library_path).read_bytes()).hexdigest(),
                'pair_abi':6,'direct_abi':9,'box_safety_factor':1.0,
                'cutoff_nm':cutoff,'alpha_policy':policy_alpha,'fixture_alpha_float32':alpha,
                'physical_exception_count':len(active),'physical_exceptions_periodic':False,
                'reciprocal_exclusion_correction':True,
                'output':'host float64 Nx3 in original atom order; device intermediate fixed64 SoA'}
            self._refresh()
            self._cuda(self.rt.cudaDeviceSynchronize())
        except BaseException:
            self.close()
            raise

    def _cuda(self, status):
        if status:
            raise RuntimeError(self.rt.cudaGetErrorString(status).decode())

    def _call(self, name, *args):
        status = getattr(self.lib, name)(*args)
        if status:
            message = self.lib.cupo_last_error()
            raise RuntimeError(f'{name}: {status}: {message.decode() if message else "unknown error"}')

    def _alloc(self, size):
        ptr = P()
        self._cuda(self.rt.cudaMalloc(C.byref(ptr), max(int(size),1)))
        self.allocations.append(ptr)
        return ptr

    def _upload(self, array):
        array = np.ascontiguousarray(array)
        ptr = self._alloc(array.nbytes)
        if array.nbytes:
            self._cuda(self.rt.cudaMemcpy(ptr, P(array.ctypes.data), array.nbytes, 1))
        return ptr

    def _refresh(self):
        self._call('cupo_cell_list_execute', self.cell, self.box, self.xyz, 3, self.params, 12, None)

    def execute_force(self, refresh=True):
        """Enqueue complete direct force pipeline; leaves fixed64 output on GPU."""
        if refresh:
            self._refresh()
        self._call('cupo_dspace_prepare', self.direct, 0, 1, None)
        self._cuda(self.rt.cudaMemsetAsync(self.output, 0, self.n*3*8, None))
        self._call('cupo_dspace_execute', self.direct, self.box, 0, 1, None)
        self._call('cupo_dspace_finish', self.direct, None, self.output, self.n, 1., None)
        self._call('cupo_tuples_execute', self.tuples, self.xyz4, None, self.output, self.n, None, 1, None)

    def force(self, refresh=True):
        """Refresh, clear, evaluate, transfer, convert; returns contiguous float64 N by 3."""
        self.execute_force(refresh=refresh)
        self._cuda(self.rt.cudaMemcpy(P(self.host_fixed.ctypes.data), self.output, self.host_fixed.nbytes, 2))
        return np.ascontiguousarray(self.host_fixed.T, dtype=np.float64)* (2.**-32)

    def close(self):
        if not hasattr(self, 'rt'):
            return
        self.rt.cudaDeviceSynchronize()
        for attr,name in [('tuples','cupo_tuples_destroy'),('direct','cupo_dspace_destroy'),
                          ('cell','cupo_cell_list_destroy'),('plan','cupo_splitting_plan_destroy')]:
            handle = getattr(self,attr,P())
            if handle:
                getattr(self.lib,name)(handle)
                setattr(self,attr,P())
        for ptr in reversed(self.allocations):
            self.rt.cudaFree(ptr)
        self.allocations.clear()


if __name__ == '__main__':
    import json
    from .fixture import read_fixture
    particles, exceptions, reference, constants = read_fixture(sys.argv[1])
    runner = CupoDirect(particles, exceptions, constants)
    for _ in range(3):
        result = runner.force()
    delta = result-reference
    print(json.dumps(dict(n=runner.n, shape=list(result.shape), dtype=str(result.dtype),
        nrmse=float(np.linalg.norm(delta)/np.linalg.norm(reference)),
        max_abs=float(np.max(np.abs(delta))),
        max_scaled=float(np.max(np.abs(delta)/np.maximum(1,np.abs(reference)))),
        nonfinite=int(np.count_nonzero(~np.isfinite(result))),
        physical_exception_count=runner.physical_exception_count,
        abi_sizes=dict(pair=C.sizeof(Pair),direct=C.sizeof(Direct),physical_pair=C.sizeof(PhysicalPair)))))
    runner.close()
