// Specialization constants and the shared HMMA helper precede this file.
namespace ice {
__device__ inline int wrap(int i,int n){return i<0?i+n:(i>=n?i-n:i);}
}
#if PACK_ROWS
struct __align__(8) Row { struct { float x,y,z,w; } m; float3 offset[sites-1]; };
static_assert(sizeof(Row)==40);
#else
#if OXYGEN_ONLY
struct Row { float4 m; };
#else
struct Row { float4 m; float3 offset[sites-1]; };
#endif
#endif
// Only source reactions can use the second stripe. The 16-word gap
// maps odd lanes to opposite banks even when they hit the same source.
__device__ __forceinline__ int sourceSlot(int j){
#if SPLIT_FORCES
    return j+((threadIdx.x&1)?total+16:0);
#else
    return j;
#endif
}
#if FIXED
using Scalar=unsigned;
using Vector=uint3;
__device__ inline Vector increment(float scale,float x,float y,float z){
    scale*=65536.f;
    return make_uint3(__float2int_rn(scale*x),__float2int_rn(scale*y),__float2int_rn(scale*z));
}
__device__ inline float decode(unsigned u){return int(u)*0x1p-16f;}
#else
using Scalar=float;
using Vector=float3;
__device__ inline Vector increment(float scale,float x,float y,float z){
    return make_float3(scale*x,scale*y,scale*z);
}
__device__ inline float decode(float u){return u;}
#endif
struct Scratch {
    Row xyz[total];
    Scalar force[sites][3][total+extraSlots];
    unsigned feature[2*cap];
    uint2 masks[maskSlots];
#if FASTPO_WARP_RING
    unsigned counts[cap/32];
#endif
#if GUARDED
    unsigned overflow;
#endif
};
static_assert(sizeof(Scratch)==scratchBytes);
static_assert(threads>=cap && threads%32==0 && cap%32==0);
static_assert(total<=1024 && total*cap<(1<<18) && cap<=512);
static_assert(maskSlots>=total*(cap/32) && entries>=maskSlots && !(entries&(entries-1)) && entries<=4096);

#include "water_tile.cuh"

extern "C" __global__ void reset_cells(int count,unsigned* cells,unsigned* status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i==0)*status=0;
    if(i<count)reinterpret_cast<uint2*>(cells)[i]=make_uint2(i*cap,i*cap);
}
extern "C" __global__ void bin_water(int n,const float3* x,const float* box,
                                      int nx,int ny,int nz,Row* rows,unsigned* cells,unsigned* status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const float3* p=x+inputSites*i;
    float3 m=p[siteIndex(0)];
    if(!isfinite(m.x)||!isfinite(m.y)||!isfinite(m.z)){atomicOr(status,1u);return;}
    Row r;
#if !OXYGEN_ONLY
    #pragma unroll
    for(int k=1;k<sites;k++){
        float3 d=make_float3(p[siteIndex(k)].x-m.x,p[siteIndex(k)].y-m.y,p[siteIndex(k)].z-m.z);
        d.x-=box[3]*nearbyintf(d.y/box[1]);
        d.x-=box[0]*nearbyintf(d.x/box[0]);
        d.y-=box[1]*nearbyintf(d.y/box[1]);
        d.z-=box[2]*nearbyintf(d.z/box[2]);
        if(!(d.x*d.x+d.y*d.y+d.z*d.z<=bound*bound)){atomicOr(status,1u);return;}
        r.offset[k-1]=d;
    }
#endif
    unsigned index=binRow(r,m,i,box,make_int3(nx,ny,nz),cells);
    if(index==~0u){atomicOr(status,2u);return;}
    rows[index]=r;
}

// Check signed overflow without signed integer UB. The final residue alone
// cannot distinguish an in-range sum from a wrapped one.
#if GUARDED
__device__ __forceinline__ unsigned overflowBit(unsigned a,unsigned b){
    return (a^(a+b)) & (b^(a+b));
}
__device__ __forceinline__ unsigned overflowBits(uint3 a,uint3 b){
    return overflowBit(a.x,b.x)|overflowBit(a.y,b.y)|overflowBit(a.z,b.z);
}
#endif
#if HHM_REGISTERS
using LocalVector=float3;
#else
using LocalVector=Vector;
#endif
// Keep the returned old values for signed overflow detection. Combine
// the high bits before reporting so each group needs only one check.
__device__ inline unsigned add(Scratch& s,int i,int k,LocalVector local){
#if HHM_REGISTERS
    // Only the shared-memory boundary is fixed point. Reject either endpoint,
    // infinities and NaNs before conversion. A failed pass is replayed in FP32.
    unsigned magnitude=max(__float_as_uint(fabsf(local.x)),
        max(__float_as_uint(fabsf(local.y)),__float_as_uint(fabsf(local.z))));
    if(magnitude>=0x47000000u)return 0x80000000u;
    Vector f=increment(1.f,local.x,local.y,local.z);
#else
    Vector f=local;
#endif
#if GUARDED
    uint3 prev=make_uint3(atomicAdd(&s.force[k][0][i],f.x),
                          atomicAdd(&s.force[k][1][i],f.y),
                          atomicAdd(&s.force[k][2][i],f.z));
#if COMPACT_GUARD
    return overflowBits(prev,f);
#else
    if(overflowBits(prev,f)>>31) atomicOr(&s.overflow,8u);
#endif
#else
    atomicAdd(&s.force[k][0][i],f.x);
    atomicAdd(&s.force[k][1][i],f.y);
    atomicAdd(&s.force[k][2][i],f.z);
#endif
#if !COMPACT_GUARD
    return 0;
#endif
}
struct Force {
    LocalVector f[sites];
    __device__ inline void flush(Scratch& s,int i) const {
        unsigned bits=0;
        #pragma unroll
        for(int k=0;k<sites;k++)bits|=add(s,i,k,f[k]);
#if COMPACT_GUARD
        if(bits>>31)atomicOr(&s.overflow,8u);
#endif
    }
};
__device__ __forceinline__ float3 site(const Row& r,int i){
#if OXYGEN_ONLY
    return {r.m.x,r.m.y,r.m.z};
#else
    float3 d=i?r.offset[i-1]:float3{};
    return {r.m.x+d.x,r.m.y+d.y,r.m.z+d.z};
#endif
}

// Pair physics is generated in O,H,H[,M] order. The worker flushes
// the target accumulator only when the target changes.
template<bool same>
__device__ __forceinline__ void contacts(Force& acc,const Row& a,const Row& b,
#if FASTPO_WARP_RING
    Force& reaction){
#else
    Scratch& s,int j){
#endif
    static_assert(!same);
    // @pair_math
}
#if FASTPO_WARP_RING
#include "ring.cuh"
#else
#include "water_worker.cuh"
#endif

#if GLOBAL64
using Output=unsigned long long;
__device__ inline void accumulate64(Output* dest,float value,unsigned* status){
    // Reject NaNs and out-of-range partial forces before conversion.
    if(!(fabsf(value)<0x1p31f)){atomicOr(status,8u);return;}
    Output delta=static_cast<Output>(__float2ll_rn(value*0x1p32f));
    Output old=atomicAdd(dest,delta);
    Output sum=old+delta;
    if(((old^sum)&(delta^sum))>>63)atomicOr(status,8u);
}
extern "C" __global__ void decode64(int count,const long long* src,float* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count)dst[i]=__ll2float_rn(src[i])*0x1p-32f;
}
#else
using Output=float3;
#endif

extern "C" __global__ __launch_bounds__(threads)
void water_force(int nx,int ny,int nz,const float* box,const Row* rows,
                 const unsigned* cells,Output* out,unsigned* status){
    extern __shared__ __align__(16) unsigned char storage[];
    Scratch& s=*reinterpret_cast<Scratch*>(storage);
    __shared__ Layout l;
    int t=threadIdx.x;
#if GUARDED
    if(!t)s.overflow=0;
#endif
#if FASTPO_WARP_RING
    if(t<cap/32)s.counts[t]=0;
#endif
    if(!t)layout(l,make_int3(nx,ny,nz),box,cells);
    __syncthreads();
    stage(l,s,rows);
#if SPLIT_FORCES
    if(t<l.nsrc){
        #pragma unroll
        for(int k=0;k<sites;k++)
            s.force[k][0][total+16+t]=s.force[k][1][total+16+t]=s.force[k][2][total+16+t]=0;
    }
#endif
    __syncthreads();
    if(l.nsrc+l.kept>total){
        if(!t)atomicOr(status,4u);
        return;
    }
    for(int i=t;(i&~31)<l.center+int(l.kept);i+=threads)
        publish(l,s,i+l.nsrc-l.center);
    __syncthreads();
#if FASTPO_WARP_RING
    consumeRing(s,l.nsrc);
#else
    consume(s,l.packed);
#endif
    __syncthreads();
#if GUARDED
    if(!t && s.overflow)atomicOr(status,8u);
#endif
    for(int i=t;i<l.nsrc+int(l.kept);i+=threads){
        int idx=inputSites*int(s.xyz[i].m.w);
        #pragma unroll
        for(int k=0;k<sites;k++){
#if SPLIT_FORCES
            uint3 v=make_uint3(s.force[k][0][i],s.force[k][1][i],s.force[k][2][i]);
            if(i<l.nsrc){
                int r=total+16+i;
                uint3 b=make_uint3(s.force[k][0][r],s.force[k][1][r],s.force[k][2][r]);
                // Both partial sums may fit while the combined force does not.
                // The block overflow check has already run, so report to status.
                if(overflowBits(v,b)>>31)atomicOr(status,8u);
                v.x+=b.x; v.y+=b.y; v.z+=b.z;
            }
            float x=decode(v.x),y=decode(v.y),z=decode(v.z);
#else
            float x=decode(s.force[k][0][i]),y=decode(s.force[k][1][i]),z=decode(s.force[k][2][i]);
#endif
            if(x!=0 || y!=0 || z!=0){
#if GLOBAL64
                Output* dst=out+3*(idx+siteIndex(k));
                accumulate64(dst,x,status);
                accumulate64(dst+1,y,status);
                accumulate64(dst+2,z,status);
#else
                atomicAdd(&out[idx+siteIndex(k)].x,x);
                atomicAdd(&out[idx+siteIndex(k)].y,y);
                atomicAdd(&out[idx+siteIndex(k)].z,z);
#endif
            }
        }
    }
}
