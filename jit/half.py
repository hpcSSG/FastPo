"""NVRTC composition of the native water half-shell and model-specific site math."""
from pathlib import Path
import math
import numpy as np
from .model import K
from .codegen import literal, radial_functions

ROOT = Path(__file__).resolve().parent
NATIVE = ROOT/'piece_force'
# Each geometry has two or three worker widths. Entries and shared bytes follow
# from static mask bounds, not a measured percentile of a training snapshot.
CONFIGS = tuple((cap,total,t) for cap,total in [(96,512),(160,768)]
                for t in (256,384,512))


def site_math(model, part="full"):
    charges = tuple(model.charges[i] for i in site_order(model, part))
    groups = []
    for k,qk in enumerate(charges):
        body = []
        for i,qi in enumerate(charges):
            terms = []
            if qi*qk:
                terms.append(f"{literal(K*qi*qk)}*screened(r2,inv)")
            if i == k == 0 and part != "charge":
                terms.append("oxygen(r2,inv)")
            if not terms:
                continue
            body.append(f"""
        {{
            float3 p=site(a,{i});
            float x=p.x-r.x,y=p.y-r.y,z=p.z-r.z;
            float r2=fmaf(x,x,fmaf(y,y,z*z));
            {{
                float inv=rsqrtf(r2);
#if FASTPO_BALANCED
                // Compute uniformly and zero out-of-cutoff lanes before conversion.
                float scale={'+'.join(terms)};
                asm volatile("{{.reg .pred p; setp.lt.f32 p,%1,%2; selp.f32 %0,%0,0f00000000,p;}}"
                             : "+f"(scale) : "f"(r2),"f"({literal(model.cutoff**2)}));
#else
                float scale=r2<{literal(model.cutoff**2)} ? ({'+'.join(terms)}) : 0.f;
#endif
#if HHM_REGISTERS
                // Keep both sides in registers until a complete site sum is ready.
                acc.f[{i}].x=fmaf(scale,x,acc.f[{i}].x);
                acc.f[{i}].y=fmaf(scale,y,acc.f[{i}].y);
                acc.f[{i}].z=fmaf(scale,z,acc.f[{i}].z);
                neg.x=fmaf(-scale,x,neg.x);
                neg.y=fmaf(-scale,y,neg.y);
                neg.z=fmaf(-scale,z,neg.z);
#else
#if COMPACT_GUARD
                // Reuse the scaled components for both conversion and range checking.
                // Positive IEEE magnitudes sort as unsigned integers, including NaN/Inf.
                scale*=65536.f;
                float sx=scale*x,sy=scale*y,sz=scale*z;
                Vector v=make_uint3(__float2int_rn(sx),__float2int_rn(sy),__float2int_rn(sz));
                bad=max(bad,max(__float_as_uint(fabsf(sx)),
                                max(__float_as_uint(fabsf(sy)),__float_as_uint(fabsf(sz)))));
#else
                Vector v=increment(scale,x,y,z);
#endif
#if GUARDED
                // Reject out-of-range conversion, nonfinite values and INT_MIN
                // (its negation cannot be represented). Check before both sums.
#if !COMPACT_GUARD
#if FASTPO_BALANCED
                // Unsigned ordering of absolute FP32 bits also rejects NaN and Inf.
                constexpr unsigned limit=0x47000000u; // 2^31 / 2^16
                bad |= (__float_as_uint(fabsf(scale*x))>=limit) |
                       (__float_as_uint(fabsf(scale*y))>=limit) |
                       (__float_as_uint(fabsf(scale*z))>=limit);
#else
                float limit=2147483648.f/65536.f;
                bad |= !(fabsf(scale*x)<limit && fabsf(scale*y)<limit && fabsf(scale*z)<limit);
#endif
#endif
                bits |= overflowBits(acc.f[{i}],v) |
                        overflowBits(neg,make_uint3(0u-v.x,0u-v.y,0u-v.z));
#endif
                acc.f[{i}].x+=v.x;acc.f[{i}].y+=v.y;acc.f[{i}].z+=v.z;
                neg.x-=v.x;neg.y-=v.y;neg.z-=v.z;
#endif
            }}
        }}""")
        groups.append(f"""
    {{
        float3 r=site(b,{k});
        LocalVector neg{{}};
        {''.join(body)}
#if FASTPO_WARP_RING
        reaction.f[{k}].x+=neg.x;
        reaction.f[{k}].y+=neg.y;
        reaction.f[{k}].z+=neg.z;
#else
#if COMPACT_GUARD
#if SKIP_ZERO
        if(neg.x|neg.y|neg.z)
#endif
            bits|=add(s,sourceSlot(j),{k},neg);
#else
        add(s,sourceSlot(j),{k},neg);
#endif
#endif
    }}""")
    return 'unsigned bits=0,bad=0;\n'+''.join(groups)+'''
#if GUARDED
#if COMPACT_GUARD
    // 0x4f000000 is 2^31. Reject both endpoints before accepting the result.
    if(bad>=0x4f000000u || (bits>>31))atomicOr(&s.overflow,8u);
#else
    if(bad || (bits>>31))atomicOr(&s.overflow,8u);
#endif
#endif
'''


def site_order(model, part):
    if part == "full":
        return tuple(range(model.sites))
    if model.name != "TIP4P/Ice" or model.alpha or part not in ("charge", "lj"):
        raise ValueError("split paths require TIP4P/Ice Prolate")
    return (3, 1, 2) if part == "charge" else (0,)


def geometry(model, lengths, part="full"):
    site_order(model, part)
    bound = .101 if model.name == 'SPC/E' else .097
    if model.name == "TIP4P/Ice":
        bound = {"full": .098, "charge": .09, "lj": 0.}[part]
    radius = model.cutoff+2*bound+1e-5
    dims = tuple(int(float(v)/radius) for v in lengths)
    if min(dims)<3 or dims[0]<4 or math.prod(dims)>32000:
        raise ValueError("half-shell requires 4x3x3 or more cells, at most 32000")
    return bound, radius, dims


def rational_screen(alpha):
    """Approximate (1 - screening factor)/u**1.5 on u=(alpha*r)**2 in [0,7].

    Fit in benchmark/fit_ewald.py. The denominator has positive coefficients.
    Fold alpha into FP32 literals once and emit independent Horner chains in r2.
    """
    numerator=(0.11705482599691512, -0.002204223818852177, 0.002443989569123989,
               4.6294220012880745e-05, 3.1763651640727153e-06)
    denominator=(0.15560570741444002, 0.09043328265884398, 0.024164598062802377,
                 0.003827100203551717, 0.00037718311009737437, 2.1274022155548978e-05)
    def horner(coefficients,scale):
        terms=[literal(scale*c*alpha**(2*i)) for i,c in enumerate(coefficients)]
        result=terms.pop()
        for term in reversed(terms):
            result=f"fmaf({result},r2,{term})"
        return result
    return f"""
__device__ __forceinline__ float screened(float r2,float inv){{
    float p={horner(numerator,-alpha**3)};
    float q={horner(denominator,1.)};
    float rc;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(rc) : "f"(q));
    return fmaf(p,rc,inv*inv*inv);
}}
"""


def compose(model, lengths, config, fixed=True, guarded=False, global64=False, warp_ring=False, balanced=False, accumulation="legacy", shared_layout="standard", ewald="legacy", part="full"):
    order = site_order(model, part)
    if ewald not in ("legacy","rational"):
        raise ValueError("unknown Ewald force approximation")
    if ewald=="rational" and not (0.1<=model.alpha<=16 and (model.alpha*model.cutoff)**2<=7):
        raise ValueError("rational Ewald requires 0.1 <= alpha <= 16 and (alpha*cutoff)^2 <= 7")
    if shared_layout not in ("standard","packed","striped","queue_split","combined"):
        raise ValueError("unknown shared layout")
    if shared_layout!="standard" and (len(order)!=3 or not balanced or not guarded):
        raise ValueError("optimized layouts require guarded balanced three-site water")
    if accumulation=="hhm" and part!="charge":
        raise ValueError("HHM register accumulation requires the Ice charge pass")
    if accumulation not in ("legacy","compact","skip_zero","hhm"):
        raise ValueError("unknown accumulation policy")
    if accumulation!="legacy" and not (balanced and guarded):
        raise ValueError("compact accumulation requires the balanced guarded worker")
    if balanced and ((fixed and not guarded) or warp_ring or global64):
        raise ValueError("balanced worker requires guarded INT32 or FP32")
    if warp_ring and fixed:
        raise ValueError("warp ring requires FP32 local accumulation")
    if global64 and fixed:
        raise ValueError("global64 requires FP32 local accumulation")
    if guarded and not fixed:
        raise ValueError("integer guards require fixed-point accumulation")
    # The smaller HHM tile fits four packed CTAs per SM on H100 by shared memory.
    # Single-site LJ uses less staging space and a narrower worker.
    lj_tile = part=="lj" and config==(96,320,128)
    if config not in CONFIGS and not lj_tile and not (part=="charge" and config==(128,512,256)):
        raise ValueError("unknown water schedule")
    cap,total,threads = config
    bound,radius,dims = geometry(model,lengths,part)
    entries = 1 << ((cap//32*total)-1).bit_length()
    stride = 16*math.ceil((16+12*(len(order)-1))/16)
    packed=shared_layout in ("packed","combined")
    split=shared_layout in ("striped","queue_split","combined")
    # One record per target per 32-source group. Only the search span
    # needs power-of-two rounding. The packed row has 10 FP32 fields.
    slots=total*(cap//32) if lj_tile or packed or shared_layout=="queue_split" else entries
    if packed:
        stride=40
    extra=cap+16 if split else 0
    size=total*stride+12*len(order)*(total+extra)+8*(cap+slots)
    if guarded:
        size+=8 if packed else 16
    if warp_ring:
        size+=16*math.ceil((cap//32)/4)
    constants = f"""
#define OXYGEN_ONLY {int(part=="lj")}
#define PACK_ROWS {int(packed)}
#define SPLIT_FORCES {int(split)}
constexpr int maskSlots={slots},extraSlots={extra};
#define HHM_REGISTERS {int(accumulation=="hhm")}
#define COMPACT_GUARD {int(accumulation!="legacy")}
#define SKIP_ZERO {int(accumulation=="skip_zero")}
#define FASTPO_BALANCED {int(balanced)}
#define FASTPO_WARP_RING {int(warp_ring)}
#define GLOBAL64 {int(global64)}
#define FIXED {int(fixed)}
#define GUARDED {int(guarded)}
constexpr int inputSites={model.sites};
__device__ __forceinline__ int siteIndex(int k){{return {"(k==0?3:k)" if part=="charge" else "k"};}}
constexpr int sites={len(order)},cap={cap},total={total},threads={threads};
constexpr int entries={entries},scratchBytes={size};
constexpr float bound={literal(bound)},radius={literal(radius)};
"""
    def inline(path):
        return path.read_text().replace('#pragma once','')
    template = inline(ROOT/'half.cuh').replace('#include "ring.cuh"',inline(ROOT/'ring.cuh') if warp_ring else '')
    for name in ['water_tile.cuh','water_worker.cuh']:
        template = template.replace(f'#include "{name}"',inline(NATIVE/'tip4p'/name))
    screen = "#define screened electro\n"
    if ewald=="rational":
        screen = rational_screen(model.alpha)
    elif model.alpha:
        screen = inline(NATIVE/'ewald_screen.cuh')+f"""
__device__ __forceinline__ float screened(float r2,float inv){{
    constexpr float alpha={literal(model.alpha)};
    return inv*inv*inv*ewald_screen(alpha*(r2*inv),alpha,r2);
}}
"""
    source = (inline(NATIVE/'hmma.cuh')+constants+radial_functions(model)+screen
              +template.replace('// @pair_math',site_math(model,part)))
    return source, size, stride, dims


class Schedule:
    """All buffers are owned by the plan. No per-frame host neighbor data."""
    def __init__(self, model, x, lengths, config, fixed=True, guarded=False, global64=False, warp_ring=False, balanced=False, accumulation="legacy", shared_layout="standard", ewald="legacy", part="full"):
        import cupy as cp
        source,size,stride,dims = compose(model,lengths,config,fixed,guarded,global64,warp_ring,balanced,accumulation,shared_layout,ewald,part)
        module = cp.RawModule(code=source,backend='nvrtc',options=('--std=c++17',))
        self.reset,self.bin,self.force = [module.get_function(name)
                                        for name in ('reset_cells','bin_water','water_force')]
        self.force.max_dynamic_shared_size_bytes = size
        self.shared = size
        self.config = config
        self.n = np.int32(len(x))
        self.count = np.int32(math.prod(dims))
        self.dims = tuple(map(np.int32,dims))
        self.box = cp.asarray(np.pad(lengths,(0,3)))
        self.cells = cp.empty((int(self.count),2),dtype='uint32')
        self.rows = cp.empty((int(self.count)*config[0],stride),dtype='uint8')
        self.status = cp.empty(1,dtype='uint32')
        self.output = cp.empty_like(x)
        self.buffer = cp.empty_like(x,dtype=cp.int64) if global64 else self.output
        self.decode = module.get_function('decode64') if global64 else None

    def build(self, x):
        self.reset(((int(self.count)+255)//256,),(256,),(self.count,self.cells,self.status))
        self.bin(((int(self.n)+255)//256,),(256,),
                 (self.n,x,self.box,*self.dims,self.rows,self.cells,self.status))

    def compute(self, clear=True):
        if clear:
            self.buffer.fill(0)
        self.force((3*int(self.count),),(self.config[2],),
                   (*self.dims,self.box,self.rows,self.cells,self.buffer,self.status),
                   shared_mem=self.shared)
        if self.decode is not None:
            count=self.output.size
            self.decode(((count+255)//256,),(256,),(np.int32(count),self.buffer,self.output))

    def check(self):
        code = int(self.status.get()[0])
        if code:
            raise ValueError(f"GPU water guard {code}: 1=geometry, 2=cell, 4=tile, 8=force overflow")

    def launch(self,x):
        self.build(x)
        self.compute()
