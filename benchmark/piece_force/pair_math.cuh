#pragma once
#include <cuda_runtime.h>
#include <stdint.h>

// Independent equations for the native CaEwald force accumulator. Positions
// must already include the piece-image translation. w is native charge;
// source.x and source.y are the native multiplicative LJ and additive size
// parameters, respectively. No physical-unit conversion belongs here.
namespace piece_force {
struct PairDelta { int x, y, z; bool active; };

// Returns the increment to the first atom's native global Force buffer;
// the second atom receives its exact integer negative. Native Force is a
// 32-bit SoA at 2^21 units, distinct from finish()'s external fixed64 output.
template<bool HasLJ=true>
__device__ __forceinline__ PairDelta native_pair_delta(
    float4 a, float2 sa, float4 b, float2 sb, float cutoff2, float alpha) {
    float x=b.x-a.x, y=b.y-a.y, z=b.z-a.z;
    float r2=fmaf(x,x,fmaf(y,y,z*z));
    if (!(r2<cutoff2)) return {0,0,0,false};
    float ir=rsqrtf(r2), ir2=ir*ir;
    float ar=alpha*(r2*ir);
    float lj=0.f;
    if constexpr(HasLJ) {
        float size=sa.y+sb.y, e=sa.x*sb.x;
        float s2=ir2*(size*size), s6=s2*(s2*s2);
        if (e==0.0f) s6=0.0f;
        lj=fmaf(12.0f,s6,-6.0f)*(e*s6);
    }
    float t=__fdividef(1.0f,fmaf(0.32759109139442444f,ar,1.0f));
    float p=fmaf(t,1.0614054203033447f,-1.453152060508728f);
    p=fmaf(p,t,1.421413779258728f);
    p=fmaf(p,t,-0.2844967246055603f);
    p=fmaf(p,t,0.2548295855522156f)*t;
    float exponent=((alpha*alpha)*r2)*-1.4426950216293335f,exponential;
    asm("ex2.approx.ftz.f32 %0,%1;":"=f"(exponential):"f"(exponent));
    float screened=exponential*fmaf(ar,1.128379225730896f,p);
    float radial=ir2*fmaf((a.w*b.w)*ir,screened,lj);
    float fixed=radial*2097152.0f;
    return {__float2int_rn(x*fixed),__float2int_rn(y*fixed),
            __float2int_rn(z*fixed),true};
}
// Use unsigned arithmetic for modulo-2^32 native reductions (signed overflow
// is undefined in C++). This also preserves exact Newton-pair cancellation.
__device__ __forceinline__ void native_atomic_add(
    unsigned* force, int stride, unsigned atom, PairDelta f, bool negate=false) {
    unsigned fx=static_cast<unsigned>(f.x), fy=static_cast<unsigned>(f.y),
             fz=static_cast<unsigned>(f.z);
    if (negate) { fx=0u-fx; fy=0u-fy; fz=0u-fz; }
    atomicAdd(force+atom,fx);
    atomicAdd(force+stride+atom,fy);
    atomicAdd(force+2*stride+atom,fz);
}
} // namespace piece_force
