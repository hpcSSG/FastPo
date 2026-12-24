#pragma once
#include <hip/hip_runtime.h>

// HIP implementation of the TIP4P/Ice half-shell. All work queues use
// 32-bit words as storage. No wave-size or lane-synchronization assumptions.
namespace piece_force::tip4p::detail {

enum Kind { water, oxygen, atom };
// Avoid float4 alignment padding in arrays of water records.
struct Marker { float x,y,z,w; };
struct Water {
    Marker m;      // local M position and original water ID
    float3 u, v;   // H offsets in global bins, absolute H coordinates after staging
};
static_assert(sizeof(Water)==40, "expected a packed HIP water record");
template<Kind K> struct Plan {
    using Row = float4;
    static constexpr int cap = K == oxygen ? 112 : 352;
    static constexpr int sites = 1;
};
template<> struct Plan<water> {
    using Row = Water;
    static constexpr int cap = 160;
    static constexpr int sites = 3;
};

template<Kind K> struct Tile : Plan<K> {
    static constexpr int cap = Plan<K>::cap;
    // One block covers the six possible neighbors of a whole Z layer.
    // The optional atom-wise reference still visits one neighbor per block.
    static constexpr int neighbors = K == atom ? 1 : 6;
    static constexpr int blocks = 3 * (6 / neighbors);
    static constexpr int chunks = (cap + 31) / 32;
    static constexpr int slots = K == water ? 320 : K == oxygen ? 232 : 704;
    static constexpr int entries = K == atom ? 4096 : K == water ? 1024 : 512;
    static_assert(slots <= 1024 && chunks <= 16 && entries < (1<<14));
    // Always fit the full source cell, including the self triangle, and at
    // least one external target. The packed pair counter uses 18 bits.
    static_assert(cap * chunks <= entries && slots > cap && neighbors * cap * cap < (1<<18));
    static_assert((entries & (entries-1)) == 0, "prefix search needs a power of two");
    static constexpr float width = K == water ? 1.38f : 1.2f;
    typename Plan<K>::Row xyz[slots];
    unsigned force[Plan<K>::sites][3][slots];
    uint2 queue[entries];
};
struct Layout {
    int start[7], end[7], layer, first;
    float dx, dy, dz, shift;
    bool self;
    unsigned packed;
};
static_assert(sizeof(Tile<water>)+sizeof(Layout)+16 <= 32768);
static_assert(sizeof(Tile<oxygen>)+sizeof(Layout)+16 <= 16384);
constexpr int threads = 256;

__device__ inline float3 relative(float3 p, float3 m, const float* box) {
    float y=p.y-m.y;
    float by=nearbyintf(y/box[1]);
    float x=fmaf(-by,box[3],p.x-m.x);
    y=fmaf(-by,box[1],y);
    float z=p.z-m.z;
    x=fmaf(-nearbyintf(x/box[0]),box[0],x);
    z=fmaf(-nearbyintf(z/box[2]),box[2],z);
    if (fmaf(x,x,fmaf(y,y,z*z))>.09f*.09f) __builtin_trap();
    return {x,y,z};
}
__device__ inline int axis(float& a, float L, int dim) {
    float t=fmaf(-floorf(a/L),L,a), dx=L/dim;
    int c=int(t/dx);
    c=c<0 ? 0 : c>=dim ? dim-1 : c;
    a=fmaf(-float(c),dx,t);
    return c;
}

template<Kind K>
__global__ void bin(int n, const float3* pos, const float* box, int3 dims,
                    typename Plan<K>::Row* out, unsigned* count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float3 p=pos[K==water ? 3*i+2 : i];
    typename Plan<K>::Row row;
    if constexpr (K==water) {
        row.u=relative(pos[3*i],p,box);
        row.v=relative(pos[3*i+1],p,box);
    }
    p.x=fmaf(-floorf(p.y/box[1]),box[3],p.x);
    int x=axis(p.x,box[0],dims.x), y=axis(p.y,box[1],dims.y), z=axis(p.z,box[2],dims.z);
    int cell=(z*dims.y+y)*dims.x+x;
    float4 r=make_float4(p.x,p.y,p.z,float(i));
    if constexpr (K==water) row.m={r.x,r.y,r.z,r.w};
    else row=r;
    unsigned slot=atomicAdd(count+cell,1u);
    if (slot>=Plan<K>::cap) { __builtin_trap(); return; }
    out[cell*Plan<K>::cap+slot]=row;
}

__device__ inline int wrap(int i, int n) { return i<0 ? i+n : i>=n ? i-n : i; }

// For each Z layer visit the left cell and the preceding Y row. The
// Y seam may need four X columns. The lower layer also visits the center,
// the middle layer handles triangular within-cell and exclusion work.
template<Kind K>
__device__ inline void layout(Layout& l, int3 d, const float* box, const unsigned* count) {
    constexpr int neighbors=Tile<K>::neighbors;
    int xy=d.x*d.y, n=xy*d.z;
    int cell=blockIdx.x%n, b=blockIdx.x/n;
    int ix=cell%d.x, iy=cell/d.x%d.y, iz=cell/xy;
    l.layer=b/(6/neighbors)-1;
    l.first=(b%(6/neighbors))*neighbors;
    l.self=l.first==0 && l.layer==0;
    l.dx=box[0]/d.x; l.dy=box[1]/d.y; l.dz=box[2]/d.z;
    int offset=iy==0 ? int(floorf(box[3]/l.dx)) : 0;
    l.shift=iy==0 ? fmaf(-float(offset),l.dx,box[3]) : 0.f;
    l.packed=0;
    int src=wrap(cell+l.layer*xy,n);
    l.start[0]=src*Plan<K>::cap;
    l.end[0]=count[src];
    #pragma unroll
    for (int j=1; j<=neighbors; ++j) {
        int k=l.first+j-1;
        int target=k==0 ? cell : k==1 ? (iz*d.y+iy)*d.x+wrap(ix-1,d.x)
                 : (iz*d.y+wrap(iy-1,d.y))*d.x+wrap(ix+offset+k-3,d.x);
        bool skip=(k==0 && l.layer>=0) || (k==5 && iy!=0);
        l.start[j]=target*Plan<K>::cap;
        l.end[j]=l.end[j-1]+(skip ? 0 : int(count[target]));
    }
}
__device__ inline Marker& center(Water& row) { return row.m; }
__device__ inline float4& center(float4& row) { return row; }

template<Kind K>
__device__ inline void stage(Tile<K>& s, const Layout& l, const typename Plan<K>::Row* rows, int pos, int delta) {
    // Source indices stay fixed. Only target rows advance between batches.
    int i=pos+(pos<l.end[0] ? 0 : delta);
    int j=0;
    #pragma unroll
    for (int t=0; t<Tile<K>::neighbors; ++t) j+=(i>=l.end[t]);
    auto row=rows[l.start[j]+i-(j ? l.end[j-1] : 0)];
    auto& p=center(row);
    if (!j) p.z=fmaf(float(l.layer),l.dz,p.z);
    else {
        int k=l.first+j-1;
        if (k==1) p.x-=l.dx;
        if (k>=2) { p.x=fmaf(float(k-3),l.dx,p.x)-l.shift; p.y-=l.dy; }
    }
    if constexpr (K==water) {
        // Reuse the same image-corrected coordinates across all contacts.
        row.u={p.x+row.u.x,p.y+row.u.y,p.z+row.u.z};
        row.v={p.x+row.v.x,p.y+row.v.y,p.z+row.v.z};
    }
    s.xyz[pos]=row;
    #pragma unroll
    for (int k=0; k<Plan<K>::sites; ++k)
        s.force[k][0][pos]=s.force[k][1][pos]=s.force[k][2][pos]=0;
}

// Each target reserves its entire mask sequence with one LDS atomic.
// Prefix counts (18 bits) partition actual contacts evenly among workers.
template<Kind K>
__device__ inline void publish(Tile<K>& s, Layout& l, int a) {
    constexpr int chunks=Tile<K>::chunks;
    constexpr float cutoff=Tile<K>::width;
    auto p=center(s.xyz[a]);
    float ax=fmaxf(0.f,fmaxf(-p.x,p.x-l.dx));
    float ay=fmaxf(0.f,fmaxf(-p.y,p.y-l.dy));
    float az=l.layer==0 ? 0.f : fmaxf(0.f,l.layer<0 ? p.z : l.dz-p.z);
    if (fmaf(ax,ax,fmaf(ay,ay,az*az))>cutoff*cutoff+1.e-5f) return;
    unsigned masks[chunks], n=0;
    #pragma unroll
    for (int j=0; j<chunks; ++j) {
        unsigned mask=0;
        int live=min(32,l.end[0]-32*j);
        if (live>0) {
            // Pad the last chunk with a valid read, then remove those bits
            // and the lower triangle once per word instead of per pair.
            #pragma unroll 8
            for (int i=0; i<32; ++i) {
                int b=32*j+i;
                auto r=center(s.xyz[b<l.end[0] ? b : 0]);
                float x=p.x-r.x, y=p.y-r.y, z=p.z-r.z;
                float r2=fmaf(x,x,fmaf(y,y,z*z));
                mask|=unsigned(r2<cutoff*cutoff+1.e-5f)<<i;
            }
            mask &= ~0u>>(32-live);
            if (a<l.end[0]) {
                int skip=a-32*j;
                if (skip>=31) mask=0;
                else if (skip>=0) mask &= ~0u<<(skip+1);
            }
        }
        masks[j]=mask;
        if (mask) n+=(1u<<18)+__popc(mask);
    }
    if (!n) return;
    unsigned start=atomicAdd(&l.packed,n), index=start>>18, pairs=start&262143;
    #pragma unroll
    for (int j=0; j<chunks; ++j) if (masks[j]) {
        s.queue[index++]=make_uint2((pairs<<14)|(j<<10)|a,masks[j]);
        pairs+=__popc(masks[j]);
    }
}

__device__ __forceinline__ float correction(float r2) {
    float t=r2-.72f;
    float p=.000243450981f;
    p=fmaf(p,t,.00462990972f);p=fmaf(p,t,-.0278806514f);
    p=fmaf(p,t,.114936811f);p=fmaf(p,t,-.375424586f);
    p=fmaf(p,t,.936807172f);p=fmaf(p,t,-1.74846659f);
    p=fmaf(p,t,2.39546231f);p=fmaf(p,t,-2.33735950f);
    return fmaf(p,t,1.47972958f);
}

template<Kind K> struct Force {
    uint3 f[Plan<K>::sites];
    __device__ __forceinline__ void flush(Tile<K>& s, int i) const {
        #pragma unroll
        for (int k=0; k<Plan<K>::sites; ++k) {
            atomicAdd(s.force[k][0]+i,f[k].x);
            atomicAdd(s.force[k][1]+i,f[k].y);
            atomicAdd(s.force[k][2]+i,f[k].z);
        }
    }
};
__device__ __forceinline__ float3 site(const Water& r, int k) {
    return k==0 ? r.u : k==1 ? r.v : float3{r.m.x,r.m.y,r.m.z};
}
__device__ __forceinline__ float3 site(const float4& r, int) { return {r.x,r.y,r.z}; }

// An accepted center pair still has nine independent site cutoffs. Within
// a molecule only the three unordered reciprocal cancellations are needed.
template<Kind K, bool same=false>
__device__ __forceinline__ void contacts(Force<K>& acc, const typename Plan<K>::Row& a,
                                         const typename Plan<K>::Row& b, Tile<K>& s, int j) {
    #pragma unroll
    for (int k=0; k<Plan<K>::sites; ++k) {
        float3 r=site(b,k);
        uint3 neg{};
        #pragma unroll
        for (int i=0; i<Plan<K>::sites; ++i) {
            if (same && i>=k) continue;
            float3 p=site(a,i);
            float x=p.x-r.x, y=p.y-r.y, z=p.z-r.z;
            float r2=fmaf(x,x,fmaf(y,y,z*z));
            float ir=rsqrtf(r2), i2=ir*ir, radial;
            if constexpr (K==oxygen) {
                float i6=i2*i2*i2, u=fmaxf(0.f,r2*ir-1.f);
                radial=fmaf(i6*i2,fmaf(12.f*3.5896738234890435e-06f,i6,-6.f*.0035590260803366387f),
                            (u*u*ir)*fmaf(-4.f*.58922322243492764f,u,3.f*.20675558521772397f));
            } else {
                int si=i, sj=k;
                bool excluded=same;
                if constexpr (K==atom) {
                    si=int(a.w)%3; sj=int(b.w)%3;
                    excluded=int(a.w)/3==int(b.w)/3;
                }
                float qi=si==2 ? -1.1794f : .5897f, qj=sj==2 ? -1.1794f : .5897f;
                radial=(138.93545764498f*(qi*qj))*((excluded ? 0.f : ir*i2)-correction(r2));
            }
            float fixed=r2<1.2f*1.2f ? radial*65536.f : 0.f;
            unsigned fx=unsigned(__float2int_rn(x*fixed));
            unsigned fy=unsigned(__float2int_rn(y*fixed));
            unsigned fz=unsigned(__float2int_rn(z*fixed));
            acc.f[i].x+=fx; acc.f[i].y+=fy; acc.f[i].z+=fz;
            neg.x-=fx; neg.y-=fy; neg.z-=fz;
        }
        if constexpr (same) {
            acc.f[k].x+=neg.x; acc.f[k].y+=neg.y; acc.f[k].z+=neg.z;
        } else {
            atomicAdd(s.force[k][0]+j,neg.x);
            atomicAdd(s.force[k][1]+j,neg.y);
            atomicAdd(s.force[k][2]+j,neg.z);
        }
    }
}

template<Kind K>
__device__ inline void consume(Tile<K>& s, unsigned packed) {
    unsigned pairs=packed&262143, records=packed>>18;
    unsigned begin=pairs*threadIdx.x/threads, end=pairs*(threadIdx.x+1)/threads;
    if (begin==end) return;
    unsigned index=0;
    #pragma unroll
    for (unsigned step=Tile<K>::entries/2; step; step>>=1) {
        unsigned next=index+step;
        if (next<records && (s.queue[next].x>>14)<=begin) index=next;
    }
    uint2 record=s.queue[index];
    unsigned mask=record.y, skip=begin-(record.x>>14);
    while (skip) { mask&=mask-1; --skip; }
    int a=record.x&1023;
    auto p=s.xyz[a];
    Force<K> acc{};
    #pragma unroll 1
    for (unsigned i=begin; i<end; ++i) {
        if (!mask) {
            record=s.queue[++index];
            mask=record.y;
            int next=record.x&1023;
            if (next!=a) {
                acc.flush(s,a); a=next; p=s.xyz[a]; acc=Force<K>{};
            }
        }
        int j=((record.x>>10)&15)*32+__ffs(mask)-1;
        mask&=mask-1;
        contacts<K>(acc,p,s.xyz[j],s,j);
    }
    acc.flush(s,a);
}

template<Kind K>
__global__ __launch_bounds__(threads)
void fastpo_piece_force(int n, int3 dims, const float* box, const typename Plan<K>::Row* rows,
                         const unsigned* count, unsigned* force) {
    static_assert(sizeof(Tile<K>)+sizeof(Layout)+16<=65536, "LDS tile exceeds 64 KiB");
    extern __shared__ __align__(16) unsigned char storage[];
    auto& s=*reinterpret_cast<Tile<K>*>(storage);
    __shared__ Layout l;
    int t=threadIdx.x;
    if (!t) layout<K>(l,dims,box,count);
    __syncthreads();
    int limit=l.end[Tile<K>::neighbors], src=l.end[0];
    int offset=l.self ? 0 : src;
    if (!src || limit==offset) return;
    // At most ceil(src/32) queue records per target. Only the first
    // batch of the self block includes intramolecular corrections.
    const int width=Tile<K>::entries / ((src+31)/32);
    for (;;) {
        int start=offset==0 ? 0 : src;
        int slots=min(Tile<K>::slots,min(start+width,start+limit-offset));

        for (int i=t; i<slots; i+=threads) stage<K>(s,l,rows,i,offset-start);
        __syncthreads();
        for (int a=start+t; a<slots; a+=threads) publish<K>(s,l,a);
        __syncthreads();
        consume<K>(s,l.packed);
        __syncthreads();
        for (int i=t; i<slots; i+=threads) {
            int idx=Plan<K>::sites*int(center(s.xyz[i]).w);
            Force<K> self{};
            if constexpr (K==water) {
                if (start==0 && i<l.end[0]) contacts<K,true>(self,s.xyz[i],s.xyz[i],s,i);
            }
            #pragma unroll
            for (int k=0; k<Plan<K>::sites; ++k) {
                unsigned x=s.force[k][0][i]+self.f[k].x;
                unsigned y=s.force[k][1][i]+self.f[k].y;
                unsigned z=s.force[k][2][i]+self.f[k].z;
                if (x|y|z) {
                    atomicAdd(force+idx+k,x);
                    atomicAdd(force+n+idx+k,y);
                    atomicAdd(force+2*n+idx+k,z);
                }
            }
        }
        offset+=slots-start;
        if (offset==limit) break;
        __syncthreads();
        if (!t) l.packed=0;
        __syncthreads();
    }
}

__global__ void add(int n, const int* src, unsigned long long* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) {
        int v=src[i];
        if (v>2000000000 || v< -2000000000) __builtin_trap();
        atomicAdd(dst+i,static_cast<unsigned long long>(static_cast<long long>(v)*65536ll));
    }
}
} // namespace piece_force::tip4p::detail
