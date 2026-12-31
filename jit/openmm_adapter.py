"""Direct-space replacement on one mixed-precision OpenMM 8.4 CUDA device."""
import ctypes as C
from pathlib import Path
import numpy as np
from .model import openmm_waters,K
from .half import compose,geometry
from .codegen import literal


def install(system, topology, library, config=(160,768,512)):
    """Install on a fresh System before creating its Context. Returns a counters function."""
    import openmm as mm
    from openmm import unit
    if any(type(f).__name__=='Force' for f in system.getForces()):
        raise ValueError("install only once on a fresh system")
    nb, = [f for f in system.getForces() if isinstance(f,mm.NonbondedForce)]
    if not nb.getIncludeDirectSpace():
        raise ValueError("missing native direct force")
    m,water=openmm_waters(topology,system)
    if m.sites!=3 or not m.alpha:
        raise ValueError("requires three-site PME water")
    n=system.getNumParticles()
    solute=np.setdiff1d(np.arange(n),water.ravel())
    ns=len(solute)
    if not 0<ns<=65535 or len(water)>1600000 or n!=topology.getNumAtoms():
        raise ValueError("unsupported system size")
    order=np.empty(n,dtype=np.int32)
    order[np.r_[water.ravel(),solute]]=np.arange(n)
    def md(x):
        return x.value_in_unit_system(unit.md_unit_system) if unit.is_quantity(x) else x
    params=np.array([list(map(md,nb.getParticleParameters(i))) for i in range(n)])
    if not np.isfinite(params).all() or np.any(params[:,1:]<0):
        raise ValueError("invalid force-field parameters")
    # Physical exceptions and the negative reciprocal erf correction replace
    # the native exception contribution. PME mesh and self terms stay native.
    bonds=mm.CustomBondForce(f"{K}*(qq-product*erf({m.alpha}*r))/r+4*eps*((sig/r)^12-(sig/r)^6)")
    for key in ['qq','product','sig','eps']:
        bonds.addPerBondParameter(key)
    bonds.setUsesPeriodicBoundaryConditions(nb.getExceptionsUsePeriodicBoundaryConditions())
    bonds.setForceGroup(nb.getForceGroup())
    masks=np.zeros((ns,(ns+31)//32),dtype=np.uint32)
    for i in range(nb.getNumExceptions()):
        a,b,q,s,e=map(md,nb.getExceptionParameters(i))
        ai,bi=int(order[a])-3*len(water),int(order[b])-3*len(water)
        if (ai<0)!=(bi<0):
            raise ValueError("water-solute exceptions unsupported")
        if ai>=0:
            masks[ai,bi//32]|=np.uint32(1<<(bi%32))
            masks[bi,ai//32]|=np.uint32(1<<(ai%32))
        bonds.addBond(a,b,[q,params[a,0]*params[b,0],s,e])
    box=np.array([md(v) for v in system.getDefaultPeriodicBoxVectors()])
    if np.any(box!=np.diag(np.diag(box))):
        raise ValueError("requires orthorhombic NPT")
    L=np.diag(box)
    bound,width,_=geometry(m,L)
    src,shared,_,_=compose(m,L,config,True,True)
    replay=compose(m,L,config,False)[0]
    constants=dict(KE=K,ALPHA=m.alpha,RC2=m.cutoff**2,WMASK2=(m.cutoff+bound+.08)**2,
                   SMASK2=(m.cutoff+.08)**2,
                   QO=m.charges[0],QH=m.charges[1],SIG=m.sigma,EPS=m.epsilon)
    src+=''.join(f"\nconstexpr float {key}={literal(val)};" for key,val in constants.items())
    src+='\n'+Path(__file__).with_name('mixed.cuh').read_text()
    lib=C.CDLL(str(Path(library).resolve()))
    P=C.c_void_p
    lib.fastpo_add.argtypes=[P,P]+[C.c_int]*5+[C.c_double,C.c_char_p,C.c_char_p,P,P,P]
    lib.fastpo_add.restype=P
    lib.fastpo_counts.argtypes=[P,P]
    lib.fastpo_counts.restype=None
    sp=np.ascontiguousarray(params[solute],dtype=np.float32)
    # System owns the added force. Never serialize or copy it via SWIG.
    ptr=lib.fastpo_add(int(system.this),int(nb.this),len(water),ns,config[0],config[2],
                       shared,width,src.encode(),replay.encode(),order.ctypes.data,
                       sp.ctypes.data,masks.ctypes.data)
    if not ptr:
        raise RuntimeError("failed to register FastPo force")
    nb.setIncludeDirectSpace(False)
    system.addForce(bonds)
    def counters():
        out=(C.c_longlong*3)()
        lib.fastpo_counts(ptr,out)
        return dict(force_calls=out[0],energy_calls=out[1],replays=out[2],waters=len(water),
                    solute_atoms=ns,system_atoms=system.getNumParticles())
    return counters
