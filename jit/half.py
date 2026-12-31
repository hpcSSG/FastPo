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


def site_math(model):
    groups = []
    for k,qk in enumerate(model.charges):
        body = []
        for i,qi in enumerate(model.charges):
            terms = []
            if qi*qk:
                terms.append(f"{literal(K*qi*qk)}*screened(r2,inv)")
            if i == k == 0:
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
                Vector v=increment(scale,x,y,z);
#if GUARDED
                // Reject out-of-range conversion, nonfinite values and INT_MIN
                // (its negation cannot be represented). Check before both sums.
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
                bits |= overflowBits(acc.f[{i}],v) |
                        overflowBits(neg,make_uint3(0u-v.x,0u-v.y,0u-v.z));
#endif
                acc.f[{i}].x+=v.x;acc.f[{i}].y+=v.y;acc.f[{i}].z+=v.z;
                neg.x-=v.x;neg.y-=v.y;neg.z-=v.z;
            }}
        }}""")
        groups.append(f"""
    {{
        float3 r=site(b,{k});
        Vector neg{{}};
        {''.join(body)}
#if FASTPO_WARP_RING
        reaction.f[{k}].x+=neg.x;
        reaction.f[{k}].y+=neg.y;
        reaction.f[{k}].z+=neg.z;
#else
        add(s,j,{k},neg);
#endif
    }}""")
    return 'unsigned bits=0,bad=0;\n'+''.join(groups)+'''
#if GUARDED
    if(bad || (bits>>31))atomicOr(&s.overflow,8u);
#endif
'''


def geometry(model, lengths):
    bound = .101 if model.name == 'SPC/E' else .097
    radius = model.cutoff+2*bound+1e-5
    dims = tuple(int(float(v)/radius) for v in lengths)
    if min(dims)<3 or dims[0]<4 or math.prod(dims)>10000:
        raise ValueError("half-shell requires 4x3x3 or more cells, at most 10000")
    return bound, radius, dims


def compose(model, lengths, config, fixed=True, guarded=False, global64=False, warp_ring=False, balanced=False):
    if balanced and (not guarded or warp_ring):
        raise ValueError("balanced worker requires guarded INT32")
    if warp_ring and fixed:
        raise ValueError("warp ring requires FP32 local accumulation")
    if global64 and fixed:
        raise ValueError("global64 requires FP32 local accumulation")
    if guarded and not fixed:
        raise ValueError("integer guards require fixed-point accumulation")
    if config not in CONFIGS:
        raise ValueError("unknown water schedule")
    cap,total,threads = config
    bound,radius,dims = geometry(model,lengths)
    entries = 1 << ((cap//32*total)-1).bit_length()
    stride = 16*math.ceil((16+12*(model.sites-1))/16)
    size = total*(stride+12*model.sites)+8*(cap+entries)+(16 if guarded else 0)
    if warp_ring:
        size+=16*math.ceil((cap//32)/4)
    constants = f"""
#define FASTPO_BALANCED {int(balanced)}
#define FASTPO_WARP_RING {int(warp_ring)}
#define GLOBAL64 {int(global64)}
#define FIXED {int(fixed)}
#define GUARDED {int(guarded)}
constexpr int sites={model.sites},cap={cap},total={total},threads={threads};
constexpr int entries={entries},scratchBytes={size};
constexpr float bound={literal(bound)},radius={literal(radius)};
"""
    def inline(path):
        return path.read_text().replace('#pragma once','')
    template = inline(ROOT/'half.cuh').replace('#include "ring.cuh"',inline(ROOT/'ring.cuh') if warp_ring else '')
    for name in ['water_tile.cuh','water_worker.cuh']:
        template = template.replace(f'#include "{name}"',inline(NATIVE/'tip4p'/name))
    screen = "#define screened electro\n"
    if model.alpha:
        screen = inline(NATIVE/'ewald_screen.cuh')+f"""
__device__ __forceinline__ float screened(float r2,float inv){{
    constexpr float alpha={literal(model.alpha)};
    return inv*inv*inv*ewald_screen(alpha*(r2*inv),alpha,r2);
}}
"""
    source = (inline(NATIVE/'hmma.cuh')+constants+radial_functions(model)+screen
              +template.replace('// @pair_math',site_math(model)))
    return source, size, stride, dims


class Schedule:
    """All buffers are owned by the plan. No per-frame host neighbor data."""
    def __init__(self, model, x, lengths, config, fixed=True, guarded=False, global64=False, warp_ring=False, balanced=False):
        import cupy as cp
        source,size,stride,dims = compose(model,lengths,config,fixed,guarded,global64,warp_ring,balanced)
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

    def compute(self):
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
