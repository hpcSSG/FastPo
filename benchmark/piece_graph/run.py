"""Compare native, static and NVRTC nodes in one cuPO PME graph per case."""
import ctypes as C
driver=C.CDLL("libcuda.so.1",mode=C.RTLD_GLOBAL)
import json
import os
import sys
import statistics
import csv
import time
import random
from collections import Counter
from jit.cupo_piece import candidates, compile_jit, Layout, fingerprint
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import openmm as mm
from openmm import app, unit
from nptbench.scenarios import read_input, SCENARIOS
from nptbench.backends import create_context

if not __debug__:
    raise RuntimeError("benchmark requires active validation assertions")
if len(sys.argv) < 2 or sys.argv[1] not in SCENARIOS or sys.argv[2:] not in ([], ['--prepare']):
    raise SystemExit("usage: run.py {1aki,dhfr,bace,apoa1} [--prepare]")
case = sys.argv[1]
pdb,digest=read_input(os.environ['DATA'],case)
meta=json.loads((Path(os.environ['DATA'])/case/'provenance.json').read_text())
assert meta['sha256']==digest
system=app.ForceField('amber14-all.xml','amber14/tip3p.xml').createSystem(
    pdb.topology,nonbondedMethod=app.PME,nonbondedCutoff=.9*unit.nanometer,
    ewaldErrorTolerance=5e-4,constraints=app.HBonds,rigidWater=True,hydrogenMass=1.5*unit.amu)
for f in system.getForces():
    f.setForceGroup(0 if isinstance(f,mm.NonbondedForce) else 1)
reference=Path(os.environ['REFERENCE'])/(case+'.npz')
if sys.argv[2:] == ['--prepare']:
    # Use unmodified OpenMM for the constrained coordinates and force reference.
    integrator=mm.VerletIntegrator(.002)
    integrator.setConstraintTolerance(1e-5)
    native=mm.Context(system,integrator,mm.Platform.getPlatformByName('CUDA'),
                      {'Precision':'mixed','DeviceIndex':'0'})
    native.setPositions(pdb.positions)
    native.applyConstraints(1e-5)
    x=native.getState(getPositions=True).getPositions(asNumpy=True)._value
    native.setPositions(x)
    state=native.getState(getForces=True,getEnergy=True,groups=1)
    forces=state.getForces(asNumpy=True)._value
    energy=state.getPotentialEnergy()._value
    assert np.isfinite(forces).all() and np.isfinite(energy)
    reference.parent.mkdir(parents=True,exist_ok=True)
    with reference.open('xb') as stream:
        np.savez(stream,x=x,f=forces,e=energy,sha=digest)
    print('Saved OpenMM reference',reference)
    sys.exit(0)
args=SimpleNamespace(backend='cupotential',mode='npt',com_frequency=1,timestep_fs=2,pme=True)
ctx,integ=create_context(system,args)
ref=np.load(reference)
assert str(ref['sha'])==digest
x=ref['x']
ctx.setPositions(x)
def get(e):
    st=ctx.getState(getForces=True,getEnergy=e,groups=1)
    return st.getForces(asNumpy=True)._value,st.getPotentialEnergy()._value if e else None
force,energy=get(True)
only,_=get(False)
assert np.isfinite(force).all() and np.isfinite(energy)
p=C.CDLL('./timer.so').measure
p.restype=C.c_double
p.argtypes=[C.c_void_p,C.c_int,C.c_int,C.POINTER(C.c_double),C.c_void_p]

h=C.CDLL(os.environ['LD_PRELOAD'])
h.pg_name.restype=C.c_char_p
h.pg_replays.restype=C.c_longlong
en=C.c_double()
buf=np.empty(force.shape,dtype='d')
def execute(mode,n,verify=True):
    before=h.pg_replays()
    t=p(int(ctx.this),mode,n,C.byref(en),buf.ctypes.data)
    after=h.pg_replays()
    assert t>0,(mode,n,t)
    if verify:
        assert after-before==n and before>=0,(before,after,n)
    err=float(np.linalg.norm(buf-force)/np.linalg.norm(force))
    delta=abs(en.value-energy) if mode else 0
    assert err < 1e-4 and delta < max(.1,1e-5*abs(energy)),(err,delta)
    return t,err,delta

h.pg_arm()
print('warmup',execute(0,80,False),h.pg_replays())
print('split',execute(2,12,False))
split=(C.c_float*2)()
meta=(C.c_int*7)()
assert h.pg_info(split,meta)==0
print('graph',h.pg_name(),list(meta),list(split))
assert h.pg_select(-1)==0
print('control',execute(0,100),execute(2,100))
name=h.pg_name().decode()
if 'ca_piece_416_force' in name:
    width=416
elif 'ca_piece_n352_tc16_force' in name or 'ca_piece_352_force' in name:
    width=352
else:
    raise RuntimeError('Unsupported native kernel '+name)
assert not (meta[4]&1)
root=Path(os.getenv('OUT','results'))
root.mkdir(exist_ok=True)
out=dict(case=case,sha=digest,n=len(x),split=list(split),meta=list(meta),native=name,
         widths=width,checks={},tune={},wall={},pieces={},compiled={},
         gpu=os.environ['CUDA_VISIBLE_DEVICES'],openmm=mm.__version__)
out['control_rel']=float(np.linalg.norm(force-only)/np.linalg.norm(force))
out['native_ref_rel']=float(np.linalg.norm(force-ref['f'])/np.linalg.norm(ref['f']))
assert out['control_rel']<1e-4 and out['native_ref_rel']<1e-4
out['direct_fe_native']=execute(1,30,False)[0]

ids={'cupo':-1}
def select(tag):
    assert h.pg_select(ids[tag])==0

def register(tag,symbol,module,layout):
    idx=h.pg_load(str(module).encode(),symbol.encode(),layout.shared)
    assert idx>=0
    ids[tag]=idx
    select(tag)
    counts=(C.c_ulonglong*32)()
    assert h.pg_debug(idx,1,None)==0
    _,err,_=execute(0,1)
    assert h.pg_debug(idx,0,counts)==0
    assert counts[0]==meta[0] and not counts[1] and not counts[11]
    assert counts[4]>=counts[5]>0
    if tag!='lib':
        assert list(counts)[3:7]==out['checks']['lib']['counts'][3:7]
    samples=[execute(0,5),execute(2,5)]
    assert h.pg_debug(idx,0,counts2:=(C.c_ulonglong*32)())==0
    assert not counts2[1] and not counts2[11]
    out['checks'][tag]=dict(name=symbol,shared=layout.shared,queue=layout.records,counts=list(counts),
                           relative=max(err,*(r[1] for r in samples)),
                           max_abs_force=float(np.max(np.abs(buf-force))),delta_energy=samples[1][2])
    print('valid',tag,'error',out['checks'][tag]['relative'],'fallback',counts[2],'max records',counts[9])

for tag in ['lib','lib_opt']:
    sym='fastpo_'+tag
    layout=Layout(width,2304 if tag=='lib_opt' and width==416 else 2048)
    register(tag,sym,Path('modules')/(sym+'_'+str(width)+'.cubin'),layout)

nvrtc=Path(os.environ['CUDA_HOME'])/'lib64/libnvrtc.so'
pool=[]
for sym,layout,code in candidates(width,tuple(split),meta[4]):
    path=Path('modules')/(case+'_'+sym+'.cubin')
    start=time.perf_counter()
    compile_jit(code,path,nvrtc)
    out['compiled'][sym]=dict(seconds=time.perf_counter()-start,source_sha256=fingerprint(code))
    register(sym,sym,path,layout)
    pool.append(sym)

# Balanced short tuning passes and a separate held-out comparison. No tuning
# or node updates occur between the two timer reads in measure().
rng=random.Random(2027)
for repeat in range(5):
    rng.shuffle(pool)
    for tag in pool:
        select(tag)
        execute(0,16)
        out['tune'].setdefault(tag,[]).append(execute(0,100)[0])
best=min(pool,key=lambda t:statistics.median(out['tune'][t]))
print('tune',[(k,round(statistics.median(v),3)) for k,v in out['tune'].items()])
out['winner']=best
ids['jit']=ids[best]
order=['cupo','lib','lib_opt','jit']
out['order']=[]
for rnd in range(12):
    a=order[rnd%4:]+order[:rnd%4]
    if (rnd//4)%2:
        a=a[::-1]
    out['order'].append(a)
    for tag in a:
        select(tag)
        for mode in ([0,2] if rnd%2==0 else [2,0]):
            key=tag+('_F' if mode==0 else '_split')
            execute(mode,20)
            t,err,de=execute(mode,200)
            out['wall'].setdefault(key,[]).append(t)
            out.setdefault('errors',{}).setdefault(key,[]).append([err,de])
select('cupo')
out['restored']=execute(0,30)
assert out['restored'][1]<=1e-7
out['replays']=h.pg_replays()
print('wall',case,best,{k:round(statistics.median(v),3) for k,v in out['wall'].items()})
dest=root/(case+'.json')
dest.write_text(json.dumps(out,indent=2))

trace=C.CDLL('./trace.so')
trace.InitializeInjection()
trace.stamp.restype=C.c_uint64
windows=[]
for rnd in range(3):
    for tag in (order if rnd%2==0 else order[::-1]):
        select(tag)
        execute(0,30)
        a=trace.stamp()
        execute(0,100)
        windows.append((tag,a,trace.stamp()))
select('cupo')
trace.flushTrace()
raw=root/(case+'_events.csv')
os.replace('events.csv',raw)
rows=list(csv.DictReader(raw.open()))
out['windows']=windows
out['stats']={}
for tag,a,b in windows:
    ks=[r for r in rows if r['kind']=='kernel' and a<=int(r['start_ns'])<int(r['end_ns'])<=b]
    target='piece_list_force' if tag=='cupo' else out['checks'][best if tag=='jit' else tag]['name']
    hits=[r for r in ks if target in r['name']]
    assert len(hits)==100,(tag,target,len(hits))
    others=Counter((r['graph'],r['node'],r['name']) for r in ks if target not in r['name'])
    if not out['stats']:
        reference_nodes=others
        reference_target={(r['graph'],r['node']) for r in hits}
        print('CUPTI graph/target IDs',reference_target)
    assert others==reference_nodes,(tag,others-reference_nodes,reference_nodes-others)
    assert {(r['graph'],r['node']) for r in hits}==reference_target
    assert any('matrix_rowsort' in r['name'] for r in ks)
    assert any('charge2grid' in r['name'] for r in ks)
    assert any('force_interpolate' in r['name'] for r in ks)
    assert any('exclusion_cancel' in r['name'] for r in ks)
    value=sum(int(r['end_ns'])-int(r['start_ns']) for r in hits)/100000
    out['pieces'].setdefault(tag,[]).append(value)
    out['stats'][tag]=dict(total_kernels=len(ks),target_count=len(hits),other_nodes=len(others))
out['target_ids']=list(reference_target)
out['other_nodes']=[[*k,v] for k,v in reference_nodes.items()]
out['checked_replays']=h.pg_replays()
dest.write_text(json.dumps(out,indent=2))
print('PASS',case,'piece_us',out['pieces'],'replays',out['checked_replays'])
